/**************************************************************************
 * Perpendicular Laplacian inversion on a list of cells (shiftedmap), one
 * sparse solve for each Fourier mode in z
 *
 **************************************************************************
 * Copyright 2026 BOUT++ contributors
 *
 * Contact: Ben Dudson, dudson2@llnl.gov
 *
 * This file is part of BOUT++.
 *
 * BOUT++ is free software: you can redistribute it and/or modify
 * it under the terms of the GNU Lesser General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * BOUT++ is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public License
 * along with BOUT++.  If not, see <http://www.gnu.org/licenses/>.
 *
 **************************************************************************/

#include "bout/build_defines.hxx"

#if BOUT_HAS_PETSC

#include "laplace_shiftedmap.hxx"

#include <bout/bout_types.hxx>
#include <bout/boutcomm.hxx>
#include <bout/boutexception.hxx>
#include <bout/constants.hxx>
#include <bout/coordinates.hxx>
#include <bout/dcomplex.hxx>
#include <bout/fft.hxx>
#include <bout/field2d.hxx>
#include <bout/field3d.hxx>
#include <bout/mesh.hxx>
#include <bout/options.hxx>
#include <bout/petsclib.hxx>

#include <mpi.h>
#include <petscksp.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

namespace {
constexpr std::array<const char*, 4> sides{"inner", "outer", "forward", "backward"};
constexpr int padding = 4; ///< xmap_boundary of a cell that only fills the array
} // namespace

LaplaceShiftedMap::LaplaceShiftedMap(Options* opt, const CELL_LOC loc, Mesh* mesh_in,
                                     Solver* UNUSED(solver))
    : Laplacian(opt, loc, mesh_in), A(0.0, localmesh), C(1.0, localmesh),
      D(1.0, localmesh), lib(opt) {
  if (not localmesh->sourceHasVar("xmap_inner_coef")) {
    throw BoutException("LaplaceShiftedMap needs a list of cells with a coefficient for "
                        "each face (xmap_inner_coef and so on in the grid file)");
  }
  Options& options = (opt == nullptr) ? Options::root()["laplace"] : *opt;
  // The grid file gives the coefficients in its unit of length
  const BoutReal length_unit =
      options["length_unit"]
          .doc("Unit of length of the model in the unit of the face coefficients of "
               "the grid file. The coefficients are divided by it")
          .withDefault(1.0);

  const Coordinates* coords = localmesh->getCoordinates(location);
  nz = localmesh->LocalNz;
  nmodes = nz / 2 + 1;
  zlength = getUniform(coords->zlength());

  MPI_Comm comm = BoutComm::get();
  int rank = 0;
  int nproc = 1;
  MPI_Comm_rank(comm, &rank);
  MPI_Comm_size(comm, &nproc);
  root = (rank == 0);

  // The global number of each cell of this processor, gathered once: the
  // order of all later transfers
  const int ny_global = localmesh->GlobalNyNoBoundaries;
  ncells = localmesh->GlobalNx * ny_global;
  std::vector<int> local;
  for (int x = localmesh->xstart; x <= localmesh->xend; ++x) {
    for (int y = localmesh->ystart; y <= localmesh->yend; ++y) {
      local.push_back((localmesh->getGlobalXIndex(x) * ny_global)
                      + localmesh->getGlobalYIndexNoBoundaries(y));
    }
  }
  int nlocal = static_cast<int>(local.size());
  counts.assign(nproc, 0);
  displacements.assign(nproc, 0);
  MPI_Gather(&nlocal, 1, MPI_INT, counts.data(), 1, MPI_INT, 0, comm);
  if (root) {
    for (int p = 1; p < nproc; ++p) {
      displacements[p] = displacements[p - 1] + counts[p - 1];
    }
    cell_of.resize(displacements[nproc - 1] + counts[nproc - 1]);
    if (static_cast<int>(cell_of.size()) != ncells) {
      throw BoutException("LaplaceShiftedMap: {} cells gathered, {} expected",
                          cell_of.size(), ncells);
    }
  }
  MPI_Gatherv(local.data(), nlocal, MPI_INT, cell_of.data(), counts.data(),
              displacements.data(), MPI_INT, 0, comm);

  const auto read = [&](const std::string& name, bool required) {
    Field2D f{0.0, localmesh};
    if (localmesh->get(f, name, 0.0, false) != 0 and required) {
      throw BoutException("LaplaceShiftedMap: {} is not in the grid file", name);
    }
    return gather(f);
  };
  // Neighbour (x, y) as stored in the grid file -> global cell number
  const auto cells = [&](const std::string& prefix) {
    const auto x = read(prefix + "_x", true);
    const auto y = read(prefix + "_y", true);
    std::vector<int> result(x.size(), -1);
    for (std::size_t i = 0; i < x.size(); ++i) {
      const int gx = static_cast<int>(std::lround(x[i]));
      if (gx >= 0 and gx < localmesh->GlobalNx) {
        result[i] = (gx * ny_global) + static_cast<int>(std::lround(y[i]));
      }
    }
    return result;
  };
  for (std::size_t s = 0; s < 4; ++s) {
    const std::string side = sides[s];
    neighbour[s] = cells((s < 2 ? "xmap_" : "pmap_") + side);
    whole[s] = read("xmap_" + side + "_coef", true);
    // Across flux surfaces the whole gradient is the radial one
    radial[s] = (s < 2) ? whole[s] : read("xmap_" + side + "_radial_coef", false);
    angle[s] = (s < 2) ? std::vector<BoutReal>(whole[s].size(), 0.0)
                       : read("pmap_" + side + "_dzeta", true);
    for (auto& value : whole[s]) {
      value /= length_unit;
    }
    for (auto& value : radial[s]) {
      value /= length_unit;
    }
  }
  volume = gather(DC(coords->J()) * DC(coords->dx()) * DC(coords->dy()));
  g33 = gather(DC(coords->g33()));
  const auto boundary = read("xmap_boundary", false);
  if (root) {
    kind.resize(ncells);
    row_of.assign(ncells, -1);
    for (int u = 0; u < ncells; ++u) {
      kind[u] = static_cast<int>(std::lround(boundary[u]));
      if (kind[u] == 0) {
        row_of[u] = static_cast<int>(domain.size());
        domain.push_back(u);
      }
    }
    const auto size = static_cast<PetscInt>(2 * domain.size());
    BOUT_DO_PETSC(VecCreateSeq(PETSC_COMM_SELF, size, &rhs));
    BOUT_DO_PETSC(VecDuplicate(rhs, &solution));
  }
}

LaplaceShiftedMap::~LaplaceShiftedMap() {
  for (auto& solver : solvers) {
    KSPDestroy(&solver);
  }
  for (auto& matrix : matrices) {
    MatDestroy(&matrix);
  }
  if (rhs != nullptr) {
    VecDestroy(&rhs);
    VecDestroy(&solution);
  }
}

std::vector<BoutReal> LaplaceShiftedMap::gather(const Field2D& f) const {
  std::vector<BoutReal> local;
  for (int x = localmesh->xstart; x <= localmesh->xend; ++x) {
    for (int y = localmesh->ystart; y <= localmesh->yend; ++y) {
      local.push_back(f(x, y));
    }
  }
  std::vector<BoutReal> gathered(root ? ncells : 0);
  MPI_Gatherv(local.data(), static_cast<int>(local.size()), MPI_DOUBLE, gathered.data(),
              counts.data(), displacements.data(), MPI_DOUBLE, 0, BoutComm::get());
  std::vector<BoutReal> result(gathered.size());
  for (std::size_t i = 0; i < gathered.size(); ++i) {
    result[cell_of[i]] = gathered[i];
  }
  return result;
}

std::vector<BoutReal> LaplaceShiftedMap::gather(const Field3D& f) const {
  std::vector<BoutReal> local;
  for (int x = localmesh->xstart; x <= localmesh->xend; ++x) {
    for (int y = localmesh->ystart; y <= localmesh->yend; ++y) {
      for (int z = 0; z < nz; ++z) {
        local.push_back(f(x, y, z));
      }
    }
  }
  std::vector<int> counts_z(counts.size());
  std::vector<int> displacements_z(counts.size());
  for (std::size_t p = 0; p < counts.size(); ++p) {
    counts_z[p] = counts[p] * nz;
    displacements_z[p] = displacements[p] * nz;
  }
  std::vector<BoutReal> gathered(root ? static_cast<std::size_t>(ncells) * nz : 0);
  MPI_Gatherv(local.data(), static_cast<int>(local.size()), MPI_DOUBLE, gathered.data(),
              counts_z.data(), displacements_z.data(), MPI_DOUBLE, 0, BoutComm::get());
  std::vector<BoutReal> result(gathered.size());
  for (std::size_t i = 0; i < cell_of.size(); ++i) {
    for (int z = 0; z < nz; ++z) {
      result[(static_cast<std::size_t>(cell_of[i]) * nz) + z] = gathered[(i * nz) + z];
    }
  }
  return result;
}

Field3D LaplaceShiftedMap::scatter(const std::vector<BoutReal>& values,
                                   const Field3D& like) const {
  std::vector<int> counts_z(counts.size());
  std::vector<int> displacements_z(counts.size());
  for (std::size_t p = 0; p < counts.size(); ++p) {
    counts_z[p] = counts[p] * nz;
    displacements_z[p] = displacements[p] * nz;
  }
  std::vector<BoutReal> ordered(root ? static_cast<std::size_t>(ncells) * nz : 0);
  for (std::size_t i = 0; i < cell_of.size(); ++i) {
    for (int z = 0; z < nz; ++z) {
      ordered[(i * nz) + z] = values[(static_cast<std::size_t>(cell_of[i]) * nz) + z];
    }
  }
  const int nlocal = (localmesh->xend - localmesh->xstart + 1)
                     * (localmesh->yend - localmesh->ystart + 1) * nz;
  std::vector<BoutReal> local(nlocal);
  MPI_Scatterv(ordered.data(), counts_z.data(), displacements_z.data(), MPI_DOUBLE,
               local.data(), nlocal, MPI_DOUBLE, 0, BoutComm::get());
  Field3D result{zeroFrom(like)};
  std::size_t i = 0;
  for (int x = localmesh->xstart; x <= localmesh->xend; ++x) {
    for (int y = localmesh->ystart; y <= localmesh->yend; ++y) {
      for (int z = 0; z < nz; ++z) {
        result(x, y, z) = local[i++];
      }
    }
  }
  return result;
}

bool LaplaceShiftedMap::noGradient(int kind_of_cell, int mode) const {
  const int flags =
      (kind_of_cell == 3) ? getOuterBoundaryFlags() : getInnerBoundaryFlags();
  return (flags & (mode == 0 ? INVERT_DC_GRAD : INVERT_AC_GRAD)) != 0;
}

bool LaplaceShiftedMap::keepsValue(int kind_of_cell) const {
  const int flags =
      (kind_of_cell == 3) ? getOuterBoundaryFlags() : getInnerBoundaryFlags();
  return (flags & INVERT_SET) != 0;
}

void LaplaceShiftedMap::factorise() {
  for (auto& solver : solvers) {
    KSPDestroy(&solver);
  }
  for (auto& matrix : matrices) {
    MatDestroy(&matrix);
  }
  solvers.assign(nmodes, nullptr);
  matrices.assign(nmodes, nullptr);
  const auto size = static_cast<PetscInt>(2 * domain.size());

  for (int mode = 0; mode < nmodes; ++mode) {
    const BoutReal kwave = mode * TWOPI / zlength;
    Mat& matrix = matrices[mode];
    // Real and imaginary part of each cell: up to five complex entries a row
    BOUT_DO_PETSC(MatCreateSeqAIJ(PETSC_COMM_SELF, size, size, 10, nullptr, &matrix));
    const auto add = [&](int row, int column, dcomplex value) {
      const std::array<PetscInt, 2> rows{2 * row, (2 * row) + 1};
      const std::array<PetscInt, 2> columns{2 * column, (2 * column) + 1};
      const std::array<PetscScalar, 4> block{value.real(), -value.imag(), value.imag(),
                                             value.real()};
      BOUT_DO_PETSC(MatSetValues(matrix, 2, rows.data(), 2, columns.data(), block.data(),
                                 ADD_VALUES));
    };
    for (std::size_t row = 0; row < domain.size(); ++row) {
      const int u = domain[row];
      if (Cg[u] == 0.0 or volume[u] == 0.0) {
        throw BoutException("LaplaceShiftedMap: coefficient C or the volume of cell {} "
                            "is zero",
                            u);
      }
      dcomplex diagonal = Ag[u];
      if (mode > 0) {
        // Across the field within the flux surface
        diagonal -= Dg[u] * SQ(kwave) * g33[u];
      }
      for (std::size_t s = 0; s < 4; ++s) {
        const int v = neighbour[s][u];
        const BoutReal coefficient = (mode == 0) ? whole[s][u] : radial[s][u];
        if (v < 0 or coefficient == 0.0 or kind[v] == padding) {
          continue;
        }
        const bool cell = (kind[v] == 0);
        const BoutReal c_face = cell ? 0.5 * (Cg[u] + Cg[v]) : Cg[u];
        const BoutReal weight = Dg[u] * coefficient * c_face / (Cg[u] * volume[u]);
        if (cell) {
          // The neighbour along the field is at another toroidal angle
          const BoutReal phase = (mode > 0) ? kwave * angle[s][u] : 0.0;
          add(static_cast<int>(row), row_of[v],
              weight * dcomplex(std::cos(phase), std::sin(phase)));
          diagonal -= weight;
        } else if (noGradient(kind[v], mode)) {
          continue;
        } else {
          // The boundary cell keeps its value, or it mirrors the cell so
          // that the solution is zero on the face
          diagonal -= keepsValue(kind[v]) ? weight : 2.0 * weight;
        }
      }
      add(static_cast<int>(row), static_cast<int>(row), diagonal);
    }
    BOUT_DO_PETSC(MatAssemblyBegin(matrix, MAT_FINAL_ASSEMBLY));
    BOUT_DO_PETSC(MatAssemblyEnd(matrix, MAT_FINAL_ASSEMBLY));

    KSP& solver = solvers[mode];
    BOUT_DO_PETSC(KSPCreate(PETSC_COMM_SELF, &solver));
    BOUT_DO_PETSC(KSPSetOperators(solver, matrix, matrix));
    BOUT_DO_PETSC(KSPSetType(solver, KSPPREONLY));
    PC preconditioner = nullptr;
    BOUT_DO_PETSC(KSPGetPC(solver, &preconditioner));
    BOUT_DO_PETSC(PCSetType(preconditioner, PCLU));
    BOUT_DO_PETSC(KSPSetUp(solver));
  }
}

Field3D LaplaceShiftedMap::solve(const Field3D& b, const Field3D& x0) {
  ASSERT1(localmesh == b.getMesh() and localmesh == x0.getMesh());
  ASSERT1(b.getLocation() == location);

  if (changed) {
    Ag = gather(A);
    Cg = gather(C);
    Dg = gather(D);
    if (root) {
      factorise();
    }
    changed = false;
  }
  const auto b_all = gather(b);
  const auto x0_all = gather(x0);
  std::vector<BoutReal> x_all(b_all.size(), 0.0);

  if (root) {
    // Fourier modes [cell * nmodes + mode]
    const auto modesOf = [&](const std::vector<BoutReal>& values) {
      std::vector<dcomplex> modes(static_cast<std::size_t>(ncells) * nmodes);
      for (int u = 0; u < ncells; ++u) {
        rfft(&values[static_cast<std::size_t>(u) * nz], nz,
             &modes[static_cast<std::size_t>(u) * nmodes]);
      }
      return modes;
    };
    const auto b_modes = modesOf(b_all);
    const auto x0_modes = modesOf(x0_all);
    std::vector<dcomplex> x_modes(b_modes.size(), 0.0);

    for (int mode = 0; mode < nmodes; ++mode) {
      PetscScalar* values = nullptr;
      BOUT_DO_PETSC(VecGetArray(rhs, &values));
      for (std::size_t row = 0; row < domain.size(); ++row) {
        const int u = domain[row];
        dcomplex value = b_modes[(static_cast<std::size_t>(u) * nmodes) + mode];
        for (std::size_t s = 0; s < 4; ++s) {
          // A boundary cell that keeps its value is known
          const int v = neighbour[s][u];
          const BoutReal coefficient = (mode == 0) ? whole[s][u] : radial[s][u];
          if (v < 0 or coefficient == 0.0 or kind[v] == 0 or kind[v] == padding
              or noGradient(kind[v], mode) or not keepsValue(kind[v])) {
            continue;
          }
          value -= Dg[u] * coefficient / volume[u]
                   * x0_modes[(static_cast<std::size_t>(v) * nmodes) + mode];
        }
        values[2 * row] = value.real();
        values[(2 * row) + 1] = value.imag();
      }
      BOUT_DO_PETSC(VecRestoreArray(rhs, &values));
      BOUT_DO_PETSC(KSPSolve(solvers[mode], rhs, solution));
      KSPConvergedReason reason = KSP_CONVERGED_ITERATING;
      BOUT_DO_PETSC(KSPGetConvergedReason(solvers[mode], &reason));
      if (reason <= 0) {
        throw BoutException("LaplaceShiftedMap: the solve for mode {} failed ({}). "
                            "Without a boundary that holds the solution and with A = 0 "
                            "the mode without variation in z is not determined",
                            mode, KSPConvergedReasons[reason]);
      }
      const PetscScalar* solved = nullptr;
      BOUT_DO_PETSC(VecGetArrayRead(solution, &solved));
      for (std::size_t row = 0; row < domain.size(); ++row) {
        x_modes[(static_cast<std::size_t>(domain[row]) * nmodes) + mode] =
            dcomplex(solved[2 * row], solved[(2 * row) + 1]);
      }
      BOUT_DO_PETSC(VecRestoreArrayRead(solution, &solved));
    }
    // Boundary cells, from the cell they bound
    for (int v = 0; v < ncells; ++v) {
      if (kind[v] == 0 or kind[v] == padding) {
        continue;
      }
      const int u = (neighbour[1][v] >= 0) ? neighbour[1][v] : neighbour[0][v];
      if (u < 0) {
        continue;
      }
      for (int mode = 0; mode < nmodes; ++mode) {
        const auto at = [&](int cell) {
          return (static_cast<std::size_t>(cell) * nmodes) + mode;
        };
        if (noGradient(kind[v], mode)) {
          x_modes[at(v)] = x_modes[at(u)];
        } else if (keepsValue(kind[v])) {
          x_modes[at(v)] = x0_modes[at(v)];
        } else {
          x_modes[at(v)] = -x_modes[at(u)];
        }
      }
    }
    for (int u = 0; u < ncells; ++u) {
      irfft(&x_modes[static_cast<std::size_t>(u) * nmodes], nz,
            &x_all[static_cast<std::size_t>(u) * nz]);
    }
  }
  return scatter(x_all, b);
}

#endif // BOUT_HAS_PETSC
