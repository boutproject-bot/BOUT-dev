#include "bout/build_defines.hxx"

#if BOUT_HAS_PETSC

#include "bout/petsc_preconditioner.hxx"

#include "bout/assert.hxx"
#include "bout/boutcomm.hxx"
#include "bout/boutexception.hxx"
#include "bout/field3d.hxx"
#include "bout/fv_ops.hxx"
#include "bout/globals.hxx"
#include "bout/mesh.hxx"
#include "bout/options.hxx"
#include "bout/output.hxx"
#include "bout/petsc_interface.hxx"
#include "bout/petsc_jacobian.hxx"
#include "bout/petsc_operators.hxx"
#include "bout/utils.hxx"

#include <algorithm>
#include <array>
#include <cmath>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <fmt/format.h>

namespace {
class ColoringStencil {
private:
  static bool isInSquare(int i, int j, int n_square) {
    return std::abs(i) <= n_square && std::abs(j) <= n_square;
  }
  static bool isInCross(int i, int j, int n_cross) {
    if (i == 0) {
      return std::abs(j) <= n_cross;
    }
    if (j == 0) {
      return std::abs(i) <= n_cross;
    }
    return false;
  }
  static bool isInTaxi(int i, int j, int n_taxi) {
    return std::abs(i) + std::abs(j) <= n_taxi;
  }

public:
  static auto getOffsets(int n_square, int n_taxi, int n_cross) {
    ASSERT2(n_square >= 0 && n_cross >= 0 && n_taxi >= 0
            && n_square + n_cross + n_taxi > 0);
    auto inside = [&](int i, int j) {
      return isInSquare(i, j, n_square) || isInTaxi(i, j, n_taxi)
             || isInCross(i, j, n_cross);
    };
    std::vector<std::pair<int, int>> xy_offsets;
    auto loop_bound = std::max({n_square, n_taxi, n_cross});
    for (int i = -loop_bound; i <= loop_bound; ++i) {
      for (int j = -loop_bound; j <= loop_bound; ++j) {
        if (inside(i, j)) {
          xy_offsets.emplace_back(i, j);
        }
      }
    }
    return xy_offsets;
  }
};

/// largest magnitude in that row, as ones. A fraction of zero or less returns
/// the operator unchanged. Used to keep only the strongest couplings in the
/// Jacobian pattern: the interpolation and gradient stencils of unstructured
/// meshes have many small weights.
PetscCellOperator largestEntries(PetscCellOperator op, BoutReal fraction) {
  if (fraction <= 0.0) {
    return op;
  }
  Mat in = op.raw();
  PetscInt row_start = 0;
  PetscInt row_end = 0;
  PetscInt column_start = 0;
  PetscInt column_end = 0;
  PetscInt local_rows = 0;
  PetscInt local_columns = 0;
  PetscInt global_rows = 0;
  PetscInt global_columns = 0;
  BOUT_DO_PETSC(MatGetOwnershipRange(in, &row_start, &row_end));
  BOUT_DO_PETSC(MatGetOwnershipRangeColumn(in, &column_start, &column_end));
  BOUT_DO_PETSC(MatGetLocalSize(in, &local_rows, &local_columns));
  BOUT_DO_PETSC(MatGetSize(in, &global_rows, &global_columns));

  std::vector<std::vector<PetscInt>> kept(static_cast<std::size_t>(local_rows));
  std::vector<PetscInt> d_nnz(static_cast<std::size_t>(local_rows), 0);
  std::vector<PetscInt> o_nnz(static_cast<std::size_t>(local_rows), 0);
  for (PetscInt row = row_start; row < row_end; ++row) {
    PetscInt ncols = 0;
    const PetscInt* cols = nullptr;
    const PetscScalar* values = nullptr;
    BOUT_DO_PETSC(MatGetRow(in, row, &ncols, &cols, &values));
    BoutReal largest = 0.0;
    for (PetscInt k = 0; k < ncols; ++k) {
      largest = std::max(largest, std::abs(PetscRealPart(values[k])));
    }
    const auto local = static_cast<std::size_t>(row - row_start);
    for (PetscInt k = 0; k < ncols; ++k) {
      if (largest > 0.0 and std::abs(PetscRealPart(values[k])) >= fraction * largest) {
        kept[local].push_back(cols[k]);
        if (cols[k] >= column_start and cols[k] < column_end) {
          ++d_nnz[local];
        } else {
          ++o_nnz[local];
        }
      }
    }
    BOUT_DO_PETSC(MatRestoreRow(in, row, &ncols, &cols, &values));
  }

  bout::petsc::UniqueMat out{new Mat{nullptr}};
  BOUT_DO_PETSC(MatCreate(BoutComm::get(), out.get()));
  BOUT_DO_PETSC(MatSetType(*out, MATMPIAIJ));
  BOUT_DO_PETSC(
      MatSetSizes(*out, local_rows, local_columns, global_rows, global_columns));
  BOUT_DO_PETSC(MatMPIAIJSetPreallocation(*out, 0, d_nnz.data(), 0, o_nnz.data()));
  for (PetscInt row = row_start; row < row_end; ++row) {
    const auto& cols = kept[static_cast<std::size_t>(row - row_start)];
    const std::vector<PetscScalar> ones(cols.size(), 1.0);
    BOUT_DO_PETSC(MatSetValues(*out, 1, &row, static_cast<PetscInt>(cols.size()),
                               cols.data(), ones.data(), INSERT_VALUES));
  }
  BOUT_DO_PETSC(MatAssemblyBegin(*out, MAT_FINAL_ASSEMBLY));
  BOUT_DO_PETSC(MatAssemblyEnd(*out, MAT_FINAL_ASSEMBLY));
  return {op.getOutMapping(), op.getInMapping(), std::move(out)};
}

/// Cells coupled by the operators stored for an unstructured mesh, C <- C:
/// each cell with the interpolation stencils at the ends of its forward and
/// backward legs, over `parallel_hops` steps along the magnetic field in either
/// direction, and the cells coupled by the K2 parallel divergence and by the
/// perpendicular operator, if the grid has them. With a `weight_fraction` > 0
/// only the entries of an operator that are at least that fraction of the
/// largest in their row: [0] the interpolation along the field, [1] the K2
/// divergence, [2] the perpendicular operator.
PetscCellOperator unstructuredCoupling(Mesh* mesh, int parallel_hops,
                                       const std::array<BoutReal, 3>& weight_fraction) {
  const auto ops = PetscOperators::Cache::get(mesh);
  const auto forward = ops->forward();
  const auto backward = ops->backward();
  const auto inject_forward = ops->injectForward();
  const auto inject_backward = ops->injectBackward();

  // Identity on the cell space, which includes the parallel boundary cells
  Field3D ones{1.0, mesh};
  ones.splitParallelSlices();
  ones.yup() = 1.0;
  ones.ydown() = 1.0;

  const auto legs =
      largestEntries(inject_forward.transpose() * forward, weight_fraction[0])
      + largestEntries(inject_backward.transpose() * backward, weight_fraction[0]);
  const auto step = ops->diagonal(ones) + legs + legs.transpose();
  PetscCellOperator coupling = ops->diagonal(ones);
  for (int hop = 0; hop < parallel_hops; ++hop) {
    coupling = coupling * step;
  }

  const auto parallel = PetscOperators::Cache::getParallel(mesh);
  if (parallel->hasK2()) {
    // The flux of a leg goes to the cells that its flux tube overlaps, and
    // depends on the cells of the leg's gradient
    const auto k2 =
        largestEntries(*parallel->Div_minus_k2 * (forward + inject_forward),
                       weight_fraction[1])
        + largestEntries(*parallel->Div_plus_k2 * (backward + inject_backward),
                         weight_fraction[1]);
    coupling = coupling + k2 + k2.transpose();
  }

  if (mesh->sourceHasVar("dagp_us_div_rows")) {
    const auto perpendicular =
        std::dynamic_pointer_cast<FV::Div_a_Grad_perp_FCI_unstructured>(
            FV::Div_a_Grad_perp_FCI::create(mesh, 1.0));
    ASSERT0(perpendicular != nullptr);
    const auto perpendicular_coupling =
        largestEntries(perpendicular->coupling(), weight_fraction[2]);
    coupling = coupling + perpendicular_coupling + perpendicular_coupling.transpose();
  }
  return coupling;
}

/// The cells coupled by unstructuredCoupling(), restricted to the cells that
/// the solver evolves and numbered as the solver numbers them. \p index is
/// the solver's local number of the first variable of each cell, or negative
/// where the solver has no unknown. Besides the evolving cells these are the
/// wall nodes inside the x range, which the solver holds constant.
Mat solverCellCoupling(Mesh* mesh, const Field3D& index, int n3d, PetscInt nlocal,
                       int parallel_hops, const std::array<BoutReal, 3>& weight_fraction,
                       MPI_Comm comm) {
  const auto mapping = PetscOperators::Cache::get(mesh)->cellMapping();
  const PetscInt ncells = nlocal / n3d;

  // One column for each cell of the solver, one row for each cell of the
  // operators: the cells along x, then the virtual cells beyond the targets
  const bout::petsc::UniqueMat select{new Mat{nullptr}};
  // The same matrix type as the operators, also on one processor
  BOUT_DO_PETSC(MatCreate(comm, select.get()));
  BOUT_DO_PETSC(MatSetSizes(*select, mapping->localSize(), ncells, PETSC_DETERMINE,
                            PETSC_DETERMINE));
  BOUT_DO_PETSC(MatSetType(*select, MATMPIAIJ));
  BOUT_DO_PETSC(MatMPIAIJSetPreallocation(*select, 1, nullptr, 0, nullptr));
  PetscInt column_start = 0;
  BOUT_DO_PETSC(MatGetOwnershipRangeColumn(*select, &column_start, nullptr));
  PetscInt found = 0;
  mapping->mapLocalField([&](PetscInt row, const Ind3D& i) {
    if (index[i] < 0) {
      return;
    }
    const PetscInt column = column_start + (static_cast<PetscInt>(index[i]) / n3d);
    BOUT_DO_PETSC(
        MatSetValue(*select, mapping->rowStart() + row, column, 1.0, INSERT_VALUES));
    ++found;
  });
  if (found != ncells) {
    throw BoutException("Jacobian pattern: the operators in the grid file have {:d} "
                        "of the {:d} local cells of the solver",
                        found, ncells);
  }
  BOUT_DO_PETSC(MatAssemblyBegin(*select, MAT_FINAL_ASSEMBLY));
  BOUT_DO_PETSC(MatAssemblyEnd(*select, MAT_FINAL_ASSEMBLY));

  Mat coupling = nullptr;
  BOUT_DO_PETSC(MatPtAP(unstructuredCoupling(mesh, parallel_hops, weight_fraction).raw(),
                        *select,
                        MAT_INITIAL_MATRIX, PETSC_DEFAULT, &coupling));
  return coupling;
}

/// Jacobian pattern on an unstructured mesh: every variable of a cell coupled
/// to every variable of the cells in unstructuredCoupling()
PetscErrorCode createUnstructuredPattern(Mat& jacobian, Mesh* mesh, const Field3D& index,
                                         Options& options, PetscInt nlocal, int n2d,
                                         int n3d, MPI_Comm comm) {
  if (n2d != 0) {
    throw BoutException("Jacobian colouring on unstructured meshes supports only "
                        "Field3D variables, but there are {:d} Field2D variables",
                        n2d);
  }
  if (n3d < 1) {
    throw BoutException("Jacobian colouring on unstructured meshes needs at least one "
                        "Field3D variable");
  }
  const int parallel_hops =
      options["stencil:parallel_hops"]
          .doc("Unstructured meshes: steps along the magnetic field over which the "
               "Jacobian pattern couples cells")
          .withDefault<int>(2);
  if (parallel_hops < 1) {
    throw BoutException("solver:stencil:parallel_hops must be at least 1, not {:d}",
                        parallel_hops);
  }

  const BoutReal default_fraction =
      options["stencil:weight_fraction"]
          .doc("Unstructured meshes: keep only the entries of each stored operator "
               "that are at least this fraction of the largest in their row "
               "(0: all entries)")
          .withDefault<BoutReal>(0.0);
  // The same for one kind of operator
  const std::array<BoutReal, 3> weight_fraction{
      options["stencil:weight_fraction_parallel"]
          .doc("weight_fraction for the interpolation along the magnetic field")
          .withDefault<BoutReal>(default_fraction),
      options["stencil:weight_fraction_k2"]
          .doc("weight_fraction for the K2 parallel divergence (conduction, viscosity)")
          .withDefault<BoutReal>(default_fraction),
      options["stencil:weight_fraction_perpendicular"]
          .doc("weight_fraction for the perpendicular operator")
          .withDefault<BoutReal>(default_fraction)};
  for (const auto fraction : weight_fraction) {
    if (fraction < 0.0 or fraction > 1.0) {
      throw BoutException("solver:stencil:weight_fraction* must be in [0, 1], not {:e}",
                          fraction);
    }
  }

  output_progress.write("Setting Jacobian pattern from the unstructured operators\n");
  const bout::petsc::UniqueMat coupling{new Mat{nullptr}};
  *coupling =
      solverCellCoupling(mesh, index, n3d, nlocal, parallel_hops, weight_fraction, comm);

  PetscInt row_start = 0;
  PetscInt row_end = 0;
  PetscCall(MatGetOwnershipRange(*coupling, &row_start, &row_end));
  if ((row_end - row_start) * n3d != nlocal) {
    throw BoutException("Jacobian pattern: {:d} local cells with {:d} variables, but "
                        "{:d} local unknowns",
                        row_end - row_start, n3d, nlocal);
  }
  PetscInt column_start = 0;
  PetscInt column_end = 0;
  PetscCall(MatGetOwnershipRangeColumn(*coupling, &column_start, &column_end));

  // Each coupled cell gives n3d columns in each of the n3d rows of a cell
  std::vector<PetscInt> d_nnz;
  std::vector<PetscInt> o_nnz;
  d_nnz.reserve(nlocal);
  o_nnz.reserve(nlocal);
  for (PetscInt row = row_start; row < row_end; ++row) {
    PetscInt ncols = 0;
    const PetscInt* cols = nullptr;
    PetscCall(MatGetRow(*coupling, row, &ncols, &cols, nullptr));
    const auto local =
        static_cast<PetscInt>(std::count_if(cols, cols + ncols, [&](PetscInt col) {
          return col >= column_start and col < column_end;
        }));
    // Before MatRestoreRow, which sets ncols to zero
    const PetscInt other = ncols - local;
    PetscCall(MatRestoreRow(*coupling, row, &ncols, &cols, nullptr));
    for (int i = 0; i < n3d; ++i) {
      d_nnz.push_back(local * n3d);
      o_nnz.push_back(other * n3d);
    }
  }

  PetscCall(MatCreate(comm, &jacobian));
  PetscCall(MatSetOption(jacobian, MAT_KEEP_NONZERO_PATTERN, PETSC_TRUE));
  PetscCall(MatSetSizes(jacobian, nlocal, nlocal, PETSC_DETERMINE, PETSC_DETERMINE));
  PetscCall(MatSetFromOptions(jacobian));
  PetscCall(MatMPIAIJSetPreallocation(jacobian, 0, d_nnz.data(), 0, o_nnz.data()));
  PetscCall(MatSeqAIJSetPreallocation(jacobian, 0, d_nnz.data()));
  PetscCall(MatSetUp(jacobian));
  addOperatorSparsity(jacobian, *coupling);
  PetscCall(MatAssemblyBegin(jacobian, MAT_FINAL_ASSEMBLY));
  PetscCall(MatAssemblyEnd(jacobian, MAT_FINAL_ASSEMBLY));
  MatInfo info;
  PetscCall(MatGetInfo(jacobian, MAT_GLOBAL_SUM, &info));
  PetscInt rows = 0;
  PetscCall(MatGetSize(jacobian, &rows, nullptr));
  output_info.write("Jacobian pattern: {:d} rows, {:d} nonzeros ({:.1f} per row)\n", rows,
                    static_cast<long>(info.nz_used), info.nz_used / rows);
  PetscFunctionReturn(PETSC_SUCCESS);
}
} // namespace

void PetscPreconditioner::reset() {
  if (fdcoloring != nullptr) {
    MatFDColoringDestroy(&fdcoloring);
    fdcoloring = nullptr;
  }
  if (Jfd != nullptr) {
    MatDestroy(&Jfd);
    Jfd = nullptr;
  }
}

PetscErrorCode PetscPreconditioner::saveMatrix(Mat matrix, const std::string& filename,
                                               bout::PetscMatrixExportFormat format) {
  if (matrix == nullptr) {
    throw BoutException("Cannot save Jacobian matrix: matrix has not been created yet");
  }

  PetscViewer viewer{nullptr};
  if (format == bout::PetscMatrixExportFormat::binary) {
    PetscCall(PetscViewerBinaryOpen(BoutComm::get(), filename.c_str(), FILE_MODE_WRITE,
                                    &viewer));
  } else {
    PetscCall(PetscViewerASCIIOpen(BoutComm::get(), filename.c_str(), &viewer));
  }

  PetscCall(MatView(matrix, viewer));
  PetscCall(PetscViewerDestroy(&viewer));

  PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode PetscPreconditioner::createJacobianPattern(Field3D& index,
                                                          Options& options,
                                                          PetscInt nlocal, int n2d,
                                                          int n3d, MPI_Comm comm) {
  reset();

  // Use global mesh for now
  Mesh* mesh = bout::globals::mesh;

  if (mesh->isUnstructured()) {
    // The stencils below are in (x, y, z) index space. On unstructured meshes
    // the nodes along x are Morton-ordered triangle-mesh nodes, so use the
    // cells that the stored operators couple instead
    return createUnstructuredPattern(Jfd, mesh, index, options, nlocal, n2d, n3d, comm);
  }

  //////////////////////////////////////////////////
  // Pre-allocate PETSc storage

  output_progress.write("Setting Jacobian matrix sizes\n");

  // Set size of Matrix on each processor to nlocal x nlocal
  PetscCall(MatCreate(comm, &Jfd));
  PetscCall(MatSetOption(Jfd, MAT_KEEP_NONZERO_PATTERN, PETSC_TRUE));
  PetscCall(MatSetSizes(Jfd, nlocal, nlocal, PETSC_DETERMINE, PETSC_DETERMINE));
  PetscCall(MatSetFromOptions(Jfd));

  // Determine which row/columns of the matrix are locally owned
  int Istart = 0;
  int Iend = 0;
  PetscCall(MatGetOwnershipRange(Jfd, &Istart, &Iend));

  // Convert local into global indices
  // Note: Not in the boundary cells, to keep -1 values
  for (const auto& i : mesh->getRegion3D("RGN_NOBNDRY")) {
    index[i] += Istart;
  }
  // Now communicate to fill guard cells
  mesh->communicate(index);

  // Non-zero elements on this processor
  std::vector<PetscInt> d_nnz;
  std::vector<PetscInt> o_nnz;

  auto n_square =
      options["stencil:square"].doc("Extent of stencil (square)").withDefault<int>(0);
  auto n_cross =
      options["stencil:cross"].doc("Extent of stencil (cross)").withDefault<int>(0);
  // Default n_taxi=2 if nothing else is set
  auto n_taxi = options["stencil:taxi"]
                    .doc("Extent of stencil (taxi-cab norm)")
                    .withDefault<int>((n_square == 0 && n_cross == 0) ? 2 : 0);

  const auto xy_offsets = ColoringStencil::getOffsets(n_square, n_taxi, n_cross);
  {
    // Count the *unique* non-zeros for preallocation
    std::vector<std::set<int>> d_nnz_map2d(nlocal);
    std::vector<std::set<int>> o_nnz_map2d(nlocal);
    std::vector<std::set<int>> d_nnz_map3d(nlocal);
    std::vector<std::set<int>> o_nnz_map3d(nlocal);

    for (int x = mesh->xstart; x <= mesh->xend; x++) {
      for (int y = mesh->ystart; y <= mesh->yend; y++) {
        const int ind0 = ROUND(index(x, y, 0)) - Istart;

        // 2D fields
        for (int i = 0; i < n2d; i++) {
          const PetscInt row = ind0 + i;
          for (const auto& [x_off, y_off] : xy_offsets) {
            const int xi = x + x_off;
            const int yi = y + y_off;
            if ((xi < 0) || (yi < 0) || (xi >= mesh->LocalNx) || (yi >= mesh->LocalNy)) {
              continue;
            }

            const int ind2 = ROUND(index(xi, yi, 0));
            if (ind2 < 0) {
              continue; // A boundary point
            }

            for (int j = 0; j < n2d; j++) {
              const PetscInt col = ind2 + j;
              if (col >= Istart && col < Iend) {
                d_nnz_map2d[row].insert(col);
              } else {
                o_nnz_map2d[row].insert(col);
              }
            }
          }
        }

        // 3D fields
        for (int z = mesh->zstart; z <= mesh->zend; z++) {
          const int ind = ROUND(index(x, y, z)) - Istart;

          for (int i = 0; i < n3d; i++) {
            PetscInt row = ind + i;
            if (z == 0) {
              row += n2d;
            }

            // Depends on 2D fields
            for (int j = 0; j < n2d; j++) {
              const PetscInt col = ind0 + j;
              if (col >= Istart && col < Iend) {
                d_nnz_map2d[row].insert(col);
              } else {
                o_nnz_map2d[row].insert(col);
              }
            }

            for (const auto& [x_off, y_off] : xy_offsets) {
              const int xi = x + x_off;
              const int yi = y + y_off;

              if ((xi < 0) || (yi < 0) || (xi >= mesh->LocalNx)
                  || (yi >= mesh->LocalNy)) {
                continue;
              }

              int ind2 = ROUND(index(xi, yi, 0));
              if (ind2 < 0) {
                continue; // Boundary point
              }

              if (z == 0) {
                ind2 += n2d;
              }

              for (int j = 0; j < n3d; j++) {
                const PetscInt col = ind2 + j;
                if (col >= Istart && col < Iend) {
                  d_nnz_map3d[row].insert(col);
                } else {
                  o_nnz_map3d[row].insert(col);
                }
              }
            }
          }
        }
      }
    }

    d_nnz.reserve(nlocal);
    o_nnz.reserve(nlocal);
    for (int i = 0; i < nlocal; ++i) {
      // Assume all elements in the z direction are potentially coupled
      d_nnz.emplace_back((d_nnz_map3d[i].size() * mesh->LocalNz) + d_nnz_map2d[i].size());
      o_nnz.emplace_back((o_nnz_map3d[i].size() * mesh->LocalNz) + o_nnz_map2d[i].size());
    }
  }

  output_progress.write("Pre-allocating Jacobian\n");
  PetscCall(MatMPIAIJSetPreallocation(Jfd, 0, d_nnz.data(), 0, o_nnz.data()));
  PetscCall(MatSeqAIJSetPreallocation(Jfd, 0, d_nnz.data()));
  PetscCall(MatSetUp(Jfd));
  PetscCall(MatSetOption(Jfd, MAT_NEW_NONZERO_ALLOCATION_ERR, PETSC_TRUE));

  //////////////////////////////////////////////////
  // Mark non-zero entries

  output_progress.write("Marking non-zero Jacobian entries\n");
  const PetscScalar val = 1.0;
  for (int x = mesh->xstart; x <= mesh->xend; x++) {
    for (int y = mesh->ystart; y <= mesh->yend; y++) {
      const int ind0 = ROUND(index(x, y, 0));

      // 2D fields
      for (int i = 0; i < n2d; i++) {
        const PetscInt row = ind0 + i;

        for (const auto& [x_off, y_off] : xy_offsets) {
          const int xi = x + x_off;
          const int yi = y + y_off;
          if ((xi < 0) || (yi < 0) || (xi >= mesh->LocalNx) || (yi >= mesh->LocalNy)) {
            continue;
          }

          const int ind2 = ROUND(index(xi, yi, 0));
          if (ind2 < 0) {
            continue; // A boundary point
          }

          for (int j = 0; j < n2d; j++) {
            const PetscInt col = ind2 + j;
            PetscCall(MatSetValues(Jfd, 1, &row, 1, &col, &val, INSERT_VALUES));
          }
        }
      }

      // 3D fields
      for (int z = mesh->zstart; z <= mesh->zend; z++) {
        const int ind = ROUND(index(x, y, z));

        for (int i = 0; i < n3d; i++) {
          PetscInt row = ind + i;
          if (z == 0) {
            row += n2d;
          }

          // Depends on 2D fields
          for (int j = 0; j < n2d; j++) {
            const PetscInt col = ind0 + j;
            PetscCall(MatSetValues(Jfd, 1, &row, 1, &col, &val, INSERT_VALUES));
          }

          for (const auto& [x_off, y_off] : xy_offsets) {
            const int xi = x + x_off;
            const int yi = y + y_off;

            if ((xi < 0) || (yi < 0) || (xi >= mesh->LocalNx) || (yi >= mesh->LocalNy)) {
              continue;
            }

            for (int zi = mesh->zstart; zi <= mesh->zend; ++zi) {
              int ind2 = ROUND(index(xi, yi, zi));
              if (ind2 < 0) {
                continue; // Boundary point
              }

              if (z == 0) {
                ind2 += n2d;
              }

              for (int j = 0; j < n3d; j++) {
                const PetscInt col = ind2 + j;
                PetscCall(MatSetValues(Jfd, 1, &row, 1, &col, &val, INSERT_VALUES));
              }
            }
          }
        }
      }
    }
  }

  output_progress.write("Assembling Jacobian matrix\n");
  PetscCall(MatAssemblyBegin(Jfd, MAT_FINAL_ASSEMBLY));
  PetscCall(MatAssemblyEnd(Jfd, MAT_FINAL_ASSEMBLY));

  {
    PetscBool symmetric = PETSC_FALSE;
    PetscCall(MatIsSymmetric(Jfd, 1e-5, &symmetric));
    if (!static_cast<bool>(symmetric)) {
      output_warn.write("Jacobian pattern is not symmetric\n");
    }
  }

  if (options["force_symmetric_coloring"]
          .doc("Modifies coloring matrix to force it to be symmetric")
          .withDefault<bool>(false)) {
    Mat Jfd_T{nullptr};
    PetscCall(MatCreateTranspose(Jfd, &Jfd_T));
    PetscCall(MatAXPY(Jfd, 1, Jfd_T, DIFFERENT_NONZERO_PATTERN));
    PetscCall(MatDestroy(&Jfd_T));
  }

  PetscFunctionReturn(PETSC_SUCCESS);
}

#endif // BOUT_HAS_PETSC
