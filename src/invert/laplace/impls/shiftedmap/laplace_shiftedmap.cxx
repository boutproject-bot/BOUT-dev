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
#include <bout/sys/timer.hxx>

#include <mpi.h>
#include <petscksp.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

namespace {
/// The factor by which a shift by \p angle in z multiplies Fourier mode
/// \p mode of \p nz points (wave number \p kwave). The parallel slices drop
/// the imaginary part of the Nyquist mode of an even nz after the shift, so
/// that mode is multiplied by the cosine alone
dcomplex shiftFactor(int mode, int nz, BoutReal kwave, BoutReal angle) {
  const BoutReal phase = kwave * angle;
  if (mode == 0) {
    return 1.0;
  }
  if (2 * mode == nz) {
    return std::cos(phase);
  }
  return {std::cos(phase), std::sin(phase)};
}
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
  MPI_Comm_rank(comm, &rank);
  MPI_Comm_size(comm, &nproc);

  // The global number of each cell of this processor, gathered once: the
  // order of all later transfers
  const int ny_global = localmesh->GlobalNyNoBoundaries;
  ncells = localmesh->GlobalNx * ny_global;
  for (int x = localmesh->xstart; x <= localmesh->xend; ++x) {
    for (int y = localmesh->ystart; y <= localmesh->yend; ++y) {
      own_cells.push_back((localmesh->getGlobalXIndex(x) * ny_global)
                          + localmesh->getGlobalYIndexNoBoundaries(y));
    }
  }
  int nlocal = static_cast<int>(own_cells.size());
  counts.assign(nproc, 0);
  displacements.assign(nproc, 0);
  MPI_Allgather(&nlocal, 1, MPI_INT, counts.data(), 1, MPI_INT, comm);
  for (int p = 1; p < nproc; ++p) {
    displacements[p] = displacements[p - 1] + counts[p - 1];
  }
  cell_of.resize(displacements[nproc - 1] + counts[nproc - 1]);
  if (static_cast<int>(cell_of.size()) != ncells) {
    throw BoutException("LaplaceShiftedMap: {} cells gathered, {} expected",
                        cell_of.size(), ncells);
  }
  MPI_Allgatherv(own_cells.data(), nlocal, MPI_INT, cell_of.data(), counts.data(),
                 displacements.data(), MPI_INT, comm);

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
    // Stencils of the correction for skewed faces
    skew[s].resize(ncells);
    for (int k = 0;; ++k) {
      const std::string prefix = "xmap_" + side + "_skew_" + std::to_string(k);
      if (not localmesh->sourceHasVar(prefix + "_w")) {
        break;
      }
      const auto at = cells(prefix);
      const auto w = read(prefix + "_w", true);
      const auto wr = (s < 2) ? w : read(prefix + "_wr", true);
      const auto turn = read(prefix + "_dzeta", false);
      for (std::size_t u = 0; u < at.size(); ++u) {
        if (at[u] >= 0 and (w[u] != 0.0 or wr[u] != 0.0)) {
          skew[s][u].push_back({at[u], w[u] / length_unit, wr[u] / length_unit, turn[u]});
        }
      }
    }
  }
  volume = gather(DC(coords->J()) * DC(coords->dx()) * DC(coords->dy()));
  g33 = gather(DC(coords->g33()));
  const auto boundary = read("xmap_boundary", false);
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
  std::vector<BoutReal> gathered(ncells);
  MPI_Allgatherv(local.data(), static_cast<int>(local.size()), MPI_DOUBLE,
                 gathered.data(), counts.data(), displacements.data(), MPI_DOUBLE,
                 BoutComm::get());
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
  std::vector<BoutReal> gathered(static_cast<std::size_t>(ncells) * nz);
  MPI_Allgatherv(local.data(), static_cast<int>(local.size()), MPI_DOUBLE,
                 gathered.data(), counts_z.data(), displacements_z.data(), MPI_DOUBLE,
                 BoutComm::get());
  std::vector<BoutReal> result(gathered.size());
  for (std::size_t i = 0; i < cell_of.size(); ++i) {
    for (int z = 0; z < nz; ++z) {
      result[(static_cast<std::size_t>(cell_of[i]) * nz) + z] = gathered[(i * nz) + z];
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
  // Real and imaginary part of each cell: the cell, its four neighbours and
  // the stencils of its skewed faces
  std::vector<PetscInt> nonzeros(size);
  for (std::size_t row = 0; row < domain.size(); ++row) {
    std::size_t entries = 5;
    for (const auto& side : skew) {
      entries += side[domain[row]].size();
    }
    nonzeros[2 * row] = nonzeros[(2 * row) + 1] = static_cast<PetscInt>(2 * entries);
  }

  for (int mode = 0; mode < nmodes; ++mode) {
    if (not mine(mode)) {
      continue;
    }
    const BoutReal kwave = mode * TWOPI / zlength;
    Mat& matrix = matrices[mode];
    BOUT_DO_PETSC(
        MatCreateSeqAIJ(PETSC_COMM_SELF, size, size, 0, nonzeros.data(), &matrix));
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
          add(static_cast<int>(row), row_of[v],
              weight * shiftFactor(mode, nz, kwave, angle[s][u]));
          diagonal -= weight;
        } else if (not noGradient(kind[v], mode)) {
          // The boundary cell mirrors the cell through the value on the face:
          // zero, or with INVERT_SET the value given in x0 (see solve).
          // Without a gradient it has the cell's value
          diagonal -= 2.0 * weight;
        }
        // Correction for skewed faces: the cells around the face, for the
        // modes that vary in z at the toroidal angle the field line reaches.
        // A boundary cell has the value it is given below, from the cell it
        // bounds and the value on its face (see solve)
        const BoutReal factor = Dg[u] * c_face / (Cg[u] * volume[u]);
        for (const auto& entry : skew[s][u]) {
          const BoutReal w = (mode == 0 or s < 2) ? entry.whole : entry.radial;
          const dcomplex value = factor * w * shiftFactor(mode, nz, kwave, entry.angle);
          if (kind[entry.cell] == 0) {
            add(static_cast<int>(row), row_of[entry.cell], value);
            continue;
          }
          const int bounded = boundedCell(entry.cell);
          if (bounded < 0 or row_of[bounded] < 0) {
            throw BoutException("LaplaceShiftedMap: the stencil of a skewed face of "
                                "cell {} reaches a cell outside the domain",
                                u);
          }
          add(static_cast<int>(row), row_of[bounded],
              noGradient(kind[entry.cell], mode) ? value : -value);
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
  Timer timer("invert");

  if (changed) {
    Ag = gather(A);
    Cg = gather(C);
    Dg = gather(D);
    factorise();
    changed = false;
  }
  const auto b_all = gather(b);
  const auto x0_all = gather(x0);

  // Fourier modes [cell * nmodes + mode]
  const auto at = [&](int cell, int mode) {
    return (static_cast<std::size_t>(cell) * nmodes) + mode;
  };
  const auto modesOf = [&](const std::vector<BoutReal>& values) {
    std::vector<dcomplex> modes(static_cast<std::size_t>(ncells) * nmodes);
    for (int u = 0; u < ncells; ++u) {
      rfft(&values[static_cast<std::size_t>(u) * nz], nz, &modes[at(u, 0)]);
    }
    return modes;
  };
  const auto b_modes = modesOf(b_all);
  const auto x0_modes = modesOf(x0_all);
  // The modes of this processor; the others stay zero until all are summed
  std::vector<dcomplex> x_own(b_modes.size(), 0.0);

  for (int mode = 0; mode < nmodes; ++mode) {
    if (not mine(mode)) {
      continue;
    }
    const BoutReal kwave = mode * TWOPI / zlength;
    PetscScalar* values = nullptr;
    BOUT_DO_PETSC(VecGetArray(rhs, &values));
    for (std::size_t row = 0; row < domain.size(); ++row) {
      const int u = domain[row];
      dcomplex value = b_modes[at(u, mode)];
      for (std::size_t s = 0; s < 4; ++s) {
        const int v = neighbour[s][u];
        const BoutReal coefficient = (mode == 0) ? whole[s][u] : radial[s][u];
        if (v < 0 or coefficient == 0.0 or kind[v] == padding) {
          continue;
        }
        // With INVERT_SET x0 holds the value on the boundary face, through
        // which the boundary cell mirrors the cell: 2 x0 is known, beside
        // the face and in the stencils of skewed faces
        if (kind[v] != 0 and not noGradient(kind[v], mode) and keepsValue(kind[v])) {
          value -= 2.0 * Dg[u] * coefficient / volume[u] * x0_modes[at(v, mode)];
        }
        const BoutReal c_face = (kind[v] == 0) ? 0.5 * (Cg[u] + Cg[v]) : Cg[u];
        const BoutReal factor = Dg[u] * c_face / (Cg[u] * volume[u]);
        for (const auto& entry : skew[s][u]) {
          const int c = entry.cell;
          if (kind[c] == 0 or noGradient(kind[c], mode) or not keepsValue(kind[c])) {
            continue;
          }
          const BoutReal w = (mode == 0 or s < 2) ? entry.whole : entry.radial;
          value -= 2.0 * factor * w * shiftFactor(mode, nz, kwave, entry.angle)
                   * x0_modes[at(c, mode)];
        }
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
      x_own[at(domain[row], mode)] = dcomplex(solved[2 * row], solved[(2 * row) + 1]);
    }
    BOUT_DO_PETSC(VecRestoreArrayRead(solution, &solved));
    // Boundary cells, from the cell they bound
    for (int v = 0; v < ncells; ++v) {
      if (kind[v] == 0 or kind[v] == padding) {
        continue;
      }
      const int u = boundedCell(v);
      if (u < 0) {
        continue;
      }
      if (noGradient(kind[v], mode)) {
        x_own[at(v, mode)] = x_own[at(u, mode)];
      } else if (keepsValue(kind[v])) {
        x_own[at(v, mode)] = 2.0 * x0_modes[at(v, mode)] - x_own[at(u, mode)];
      } else {
        x_own[at(v, mode)] = -x_own[at(u, mode)];
      }
    }
  }
  // dcomplex is two doubles
  std::vector<dcomplex> x_modes(x_own.size());
  MPI_Allreduce(x_own.data(), x_modes.data(), static_cast<int>(2 * x_own.size()),
                MPI_DOUBLE, MPI_SUM, BoutComm::get());

  Field3D result{zeroFrom(b)};
  std::size_t cell = 0;
  for (int x = localmesh->xstart; x <= localmesh->xend; ++x) {
    for (int y = localmesh->ystart; y <= localmesh->yend; ++y) {
      irfft(&x_modes[at(own_cells[cell++], 0)], nz, &result(x, y, 0));
    }
  }
  return result;
}

#endif // BOUT_HAS_PETSC
