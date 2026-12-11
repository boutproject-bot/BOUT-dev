#include "bout/build_defines.hxx"

#if BOUT_HAS_PETSC

#include "bout/assert.hxx"
#include "bout/bout_types.hxx"
#include "bout/boutcomm.hxx"
#include "bout/boutexception.hxx"
#include "bout/coordinates.hxx"
#include "bout/field2d.hxx"
#include "bout/field3d.hxx"
#include "bout/output.hxx"
#include "bout/output_bout_types.hxx"
#include "bout/petsc_interface.hxx"
#include "bout/petsc_operators.hxx"
#include "bout/petsclib.hxx"
#include "bout/region.hxx"
#include "bout/utils.hxx"

#include <fmt/format.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

PetscIndexMapping::~PetscIndexMapping() {
  if (mat_stored_to_petsc != nullptr) {
    BOUT_DO_PETSC(MatDestroy(&mat_stored_to_petsc));
  }
  if (mat_petsc_to_stored != nullptr) {
    BOUT_DO_PETSC(MatDestroy(&mat_petsc_to_stored));
  }
}

namespace bout::petsc {
namespace {
/// A 1D array of the grid source. Ranges of it are read when the source tells
/// the size of the array without reading it. Otherwise (e.g. GridFromOptions: an
/// empty shape means unknown) the array is read in full.
template <typename T>
class SourceArray {
public:
  SourceArray(Mesh* mesh, std::string name) : mesh(mesh), name(std::move(name)) {
    const std::vector<int> shape = mesh->sourceVarShape(this->name);
    if (shape.size() == 1) {
      array_size = shape[0];
    } else {
      ranged = false;
      if (mesh->get(full, this->name) != 0) {
        throw BoutException("Grid array '{}' not found", this->name);
      }
      array_size = full.size();
    }
  }

  int size() const { return array_size; }

  /// Values [offset, offset + len), which must be inside the array
  std::vector<T> read(int offset, int len) const {
    if (not ranged) {
      return std::vector<T>(full.begin() + offset, full.begin() + offset + len);
    }
    std::vector<T> result;
    if (mesh->get(result, name, len, offset) != 0) {
      throw BoutException("Grid array '{}' not found", name);
    }
    return result;
  }

private:
  Mesh* mesh;
  std::string name;
  bool ranged{true};
  int array_size{0};
  Array<T> full; ///< Only if not ranged
};

/// Append the runs of the file entries [start, end) of a CSR matrix to @p local
void appendRun(const SourceArray<int>& columns, const SourceArray<BoutReal>& weights,
               int start, int end, LocalCSR& local) {
  if (end > start) {
    const auto run_columns = columns.read(start, end - start);
    local.cols.insert(local.cols.end(), run_columns.begin(), run_columns.end());
    const auto run_weights = weights.read(start, end - start);
    local.weights.insert(local.weights.end(), run_weights.begin(), run_weights.end());
  }
}
} // namespace

LocalCSR readLocalCSR(Mesh* mesh, const CSRSpec& spec,
                      const std::vector<int>& local_rows) {
  const SourceArray<int> rows_array(mesh, spec.name + "_rows");
  const SourceArray<int> columns(mesh, spec.name + "_columns");
  const SourceArray<BoutReal> weights(mesh, spec.name + "_weights");

  // Structure, on the whole rows array: the same on every rank
  if (rows_array.size() != spec.n_rows + 1) {
    throw BoutException("{}_rows has {} entries, expected {} + 1 = {}", spec.name,
                        rows_array.size(), spec.n_rows_name, spec.n_rows + 1);
  }
  const std::vector<int> rows = rows_array.read(0, spec.n_rows + 1);
  bool consistent = columns.size() == weights.size() and rows[0] == 0
                    and rows[spec.n_rows] == columns.size();
  for (int row = 0; consistent and row < spec.n_rows; ++row) {
    consistent = rows[row] <= rows[row + 1];
  }
  if (not consistent) {
    throw BoutException("{}_rows/columns/weights are not a consistent CSR matrix",
                        spec.name);
  }

  // The entries of the owned rows. Rows that are next to each other in the file
  // are read together. The number of entries is known from rows
  LocalCSR local;
  std::size_t n_owned{0};
  for (const int stored_row : local_rows) {
    if (stored_row >= 0 and stored_row < spec.n_rows) {
      n_owned += rows[stored_row + 1] - rows[stored_row];
    }
  }
  // Reading can fail on one rank only (I/O error, out of memory). That must not
  // leave the other ranks waiting in the collective below: the failure is
  // reported through it
  std::array<int, 2> bad{0, 0}; // 1: column outside the range (and which), 2: read failed
  try {
    local.cols.reserve(n_owned);
    local.weights.reserve(n_owned);
    int run_start{0};
    int run_end{0};
    for (const int stored_row : local_rows) {
      if (stored_row >= 0 and stored_row < spec.n_rows) {
        const int start = rows[stored_row];
        const int end = rows[stored_row + 1];
        if (start != run_end) {
          appendRun(columns, weights, run_start, run_end, local);
          run_start = start;
        }
        run_end = end;
      }
      local.ptr.push_back(static_cast<int>(local.cols.size()) + (run_end - run_start));
    }
    appendRun(columns, weights, run_start, run_end, local);

    // Columns, on the owned entries
    for (const int column : local.cols) {
      if (column < 0 or column >= spec.n_cols) {
        bad = {1, column};
        break;
      }
    }
  } catch (const std::exception& e) {
    output_error.write("Rank {}: reading {} failed: {}\n", BoutComm::rank(), spec.name,
                       e.what());
    bad = {2, 0};
  }

  // No rank throws before all have taken part in the collective, so that all
  // fail together
  std::vector<int> found(2 * BoutComm::size());
  MPI_Allgather(bad.data(), 2, MPI_INT, found.data(), 2, MPI_INT, BoutComm::get());
  for (int rank = 0; rank < BoutComm::size(); ++rank) {
    if (found[2 * rank] == 1) {
      throw BoutException(
          "{}_columns: {} {} outside [0, {} = {}) (first found on rank {})", spec.name,
          spec.column_kind, found[(2 * rank) + 1], spec.n_cols_name, spec.n_cols, rank);
    }
    if (found[2 * rank] == 2) {
      throw BoutException("{}: reading the rows of the ranks failed (first on rank {}, "
                          "see its log)",
                          spec.name, rank);
    }
  }
  return local;
}

template <typename T>
std::vector<T> readGridArray(Mesh* mesh, const std::string& name) {
  const SourceArray<T> array(mesh, name);
  return array.read(0, array.size());
}

template std::vector<int> readGridArray<int>(Mesh*, const std::string&);

std::vector<BoutReal> readLocalValues(Mesh* mesh, const std::string& name,
                                      const std::vector<int>& indices) {
  const SourceArray<BoutReal> array(mesh, name);
  std::vector<BoutReal> result;
  result.reserve(indices.size());
  // Values next to each other in the array are read together
  std::size_t first = 0;
  while (first < indices.size()) {
    std::size_t last = first + 1;
    while (last < indices.size() and indices[last] == indices[last - 1] + 1) {
      ++last;
    }
    const int start = std::max(indices[first], 0);
    const int end = std::min(indices[last - 1] + 1, array.size());
    const auto values =
        start < end ? array.read(start, end - start) : std::vector<BoutReal>{};
    for (std::size_t i = first; i < last; ++i) {
      const int offset = indices[i] - start;
      result.push_back(indices[i] >= start and indices[i] < end ? values[offset] : 0.0);
    }
    first = last;
  }
  return result;
}
} // namespace bout::petsc

PetscInt PetscIndexMapping::storedToPetsc(int stored_index) const {
  auto it = local_stored_to_petsc.find(stored_index);
  if (it == local_stored_to_petsc.end()) {
    throw BoutException("Stored index {} is not owned locally", stored_index);
  }
  return it->second;
}

void PetscIndexMapping::buildPermutation(PetscInt nlocal, PetscInt nglobal,
                                         const std::vector<int>& stored_indices) {
  // A negative size is PETSC_DECIDE/PETSC_DETERMINE to MatSetSizes, which would
  // silently take the sum of the local sizes. nglobal comes from the grid file,
  // which every rank reads, so all ranks throw here, before any collective call
  if (unstructured and nglobal < 0) {
    throw BoutException("The size of an index space is negative ({}); the grid file is "
                        "inconsistent",
                        nglobal);
  }
  global_size = nglobal;
  local_stored_indices = stored_indices;

  // Renumbering matrix.
  // Maps PETSc row (or column) indices to the global indices stored in
  // the mesh.  This is needed because the PETSc indices depend on the
  // number of processors.
  BOUT_DO_PETSC(MatCreate(BoutComm::get(), &mat_stored_to_petsc));
  BOUT_DO_PETSC(MatSetSizes(mat_stored_to_petsc, nlocal, nlocal, nglobal, nglobal));
  BOUT_DO_PETSC(MatSetType(mat_stored_to_petsc, MATMPIAIJ));

  // Each row will have one non-zero entry, which could be in
  // either the "diagonal" or "off-diagonal" block.
  BOUT_DO_PETSC(MatMPIAIJSetPreallocation(mat_stored_to_petsc, 1, nullptr, 1, nullptr));

  // Get the range of global rows owned by this processor
  BOUT_DO_PETSC(MatGetOwnershipRange(mat_stored_to_petsc, &row_start, &row_end));
  ASSERT1(row_end - row_start == nlocal);

  const PetscScalar one = 1.0;
  for (PetscInt i = 0; i < nlocal; ++i) {
    const PetscInt petsc_row = row_start + i;
    const PetscInt stored_col = stored_indices[i];
    ASSERT1(stored_col >= 0);
    local_stored_to_petsc[static_cast<int>(stored_col)] = petsc_row;
    BOUT_DO_PETSC(MatSetValues(mat_stored_to_petsc, 1, &petsc_row, 1, &stored_col, &one,
                               INSERT_VALUES));
  }
  BOUT_DO_PETSC(MatAssemblyBegin(mat_stored_to_petsc, MAT_FINAL_ASSEMBLY));
  BOUT_DO_PETSC(MatAssemblyEnd(mat_stored_to_petsc, MAT_FINAL_ASSEMBLY));

  // The stored indices of all ranks must be a permutation of [0, nglobal): each
  // owned by exactly one rank (PETSc checks only that the numbers add up). The
  // column sums of the matrix are then all 1. The check is collective, so all
  // ranks fail together with the same error; the mappings are destroyed with the
  // base class. An empty space has nothing to check (PETSc's VecMin/VecMax of an
  // empty vector are +/-PETSC_MAX_REAL)
  if (unstructured and nglobal > 0) {
    Vec ones{nullptr};
    Vec column_sums{nullptr};
    BOUT_DO_PETSC(MatCreateVecs(mat_stored_to_petsc, &column_sums, &ones));
    BOUT_DO_PETSC(VecSet(ones, 1.0));
    BOUT_DO_PETSC(MatMultTranspose(mat_stored_to_petsc, ones, column_sums));
    PetscReal lowest{0.0};
    PetscReal highest{0.0};
    BOUT_DO_PETSC(VecMin(column_sums, nullptr, &lowest));
    BOUT_DO_PETSC(VecMax(column_sums, nullptr, &highest));
    BOUT_DO_PETSC(VecDestroy(&ones));
    BOUT_DO_PETSC(VecDestroy(&column_sums));
    if (lowest != 1.0 or highest != 1.0) {
      throw BoutException("The stored indices of a space of {} rows are not a "
                          "permutation of [0, {}): some are owned by no rank, or by "
                          "more than one",
                          nglobal, nglobal);
    }
  }
  // Transpose to map petsc indices to stored mesh indices
  BOUT_DO_PETSC(
      MatTranspose(mat_stored_to_petsc, MAT_INITIAL_MATRIX, &mat_petsc_to_stored));
}

Region<Ind3D> PetscCellMapping::create_region(const Field3D& cell_number,
                                              const Field3D* wall_node) {
  Region<Ind3D>::RegionIndices indices;
  BOUT_FOR_SERIAL(i, cell_number.getRegion("RGN_NOBNDRY")) {
    if (cell_number[i] >= 0 and (wall_node == nullptr or ROUND((*wall_node)[i]) == 0)) {
      indices.push_back(i);
    }
  }
  return Region<Ind3D>(indices);
}

namespace {
/// Cells of the x guard region @p region with a cell number (structured
/// meshes; padding on unstructured meshes), followed by the wall nodes inside
/// the x range of kind @p kind (1 inner, 2 outer) if @p wall_node is given
Region<Ind3D> boundaryCells(const Field3D& cell_number, const std::string& region,
                            const Field3D* wall_node, int kind) {
  Region<Ind3D>::RegionIndices indices;
  BOUT_FOR_SERIAL(i, cell_number.getRegion(region)) {
    if (cell_number[i] >= 0) {
      indices.push_back(i);
    }
  }
  if (wall_node != nullptr) {
    BOUT_FOR_SERIAL(i, cell_number.getRegion("RGN_NOBNDRY")) {
      if (cell_number[i] >= 0 and ROUND((*wall_node)[i]) == kind) {
        indices.push_back(i);
      }
    }
  }
  return Region<Ind3D>(indices);
}
} // namespace

Region<Ind3D> PetscCellMapping::create_region_xin(const Field3D& cell_number,
                                                  const Field3D* wall_node) {
  return boundaryCells(cell_number, "RGN_INNER_X", wall_node, 1);
}

Region<Ind3D> PetscCellMapping::create_region_xout(const Field3D& cell_number,
                                                   const Field3D* wall_node) {
  return boundaryCells(cell_number, "RGN_OUTER_X", wall_node, 2);
}

std::optional<Field3D> PetscCellMapping::readWallNode(const Field3D& cell_number) {
  Mesh* mesh = cell_number.getMesh();
  if (mesh == nullptr or not mesh->isUnstructured()) {
    return std::nullopt;
  }
  Field3D wall_node{mesh};
  mesh->get(wall_node, "wall_node", -1.0, false);
  return wall_node;
}

PetscCellMapping::PetscCellMapping(const Field3D& cell_number,
                                   const Field3D& forward_cell_number,
                                   const Field3D& backward_cell_number, int total_cells,
                                   bool unstructured_mesh)
    : cell_number(cell_number), forward_cell_number(forward_cell_number),
      backward_cell_number(backward_cell_number),
      yup_region(create_region(forward_cell_number)),
      ydown_region(create_region(backward_cell_number)) {
  const auto wall_node = readWallNode(cell_number);
  const Field3D* walls = wall_node.has_value() ? &wall_node.value() : nullptr;
  evolving_region = create_region(cell_number, walls);
  xin_region = create_region_xin(cell_number, walls);
  xout_region = create_region_xout(cell_number, walls);
  unstructured = unstructured_mesh;
  std::vector<int> local_indices;
  const auto push_region = [&](const Region<Ind3D>& region, const Field3D& values) {
    BOUT_FOR_SERIAL(i, region) { local_indices.push_back(ROUND(values[i])); }
  };
  push_region(evolving_region, this->cell_number);
  push_region(xin_region, this->cell_number);
  push_region(xout_region, this->cell_number);
  push_region(yup_region, this->forward_cell_number);
  push_region(ydown_region, this->backward_cell_number);
  buildPermutation(static_cast<PetscInt>(local_indices.size()), total_cells,
                   local_indices);
}

IS PetscCellMapping::makeEvolvingIS() const {
  // Collect global PETSc indices in mapOwnedInteriorCells order.
  // Reserve the known count up front to avoid reallocation.
  std::vector<PetscInt> indices;
  indices.reserve(static_cast<std::size_t>(evolving_region.size()));

  mapOwnedInteriorCells(
      [&](PetscInt row, const Ind3D& /*i*/, int /*stored*/) { indices.push_back(row); });

  IS is = nullptr;
  BOUT_DO_PETSC(ISCreateGeneral(BoutComm::get(), static_cast<PetscInt>(indices.size()),
                                indices.data(), PETSC_COPY_VALUES, &is));
  return is;
}

Mat PetscCellMapping::extractEvolvingSubmatrix(
    const PetscOperator<CellSpaceTag, CellSpaceTag>& op) const {
  IS is = makeEvolvingIS();

  Mat sub = nullptr;
  BOUT_DO_PETSC(MatCreateSubMatrix(op.raw(), is, is, MAT_INITIAL_MATRIX, &sub));

  BOUT_DO_PETSC(ISDestroy(&is));

  return sub;
}

PetscLegMapping::PetscLegMapping(int total_legs, std::vector<int> local_leg_indices,
                                 bool unstructured_mesh) {
  unstructured = unstructured_mesh;
  std::ranges::sort(local_leg_indices);
  local_leg_indices.erase(std::unique(local_leg_indices.begin(), local_leg_indices.end()),
                          local_leg_indices.end());
  buildPermutation(static_cast<PetscInt>(local_leg_indices.size()), total_legs,
                   local_leg_indices);
}

PetscCellVector makePetscCellVector(const PetscCellMappingPtr& mapping,
                                    const Field3D& field) {
  ASSERT1(field.hasParallelSlices());
  ASSERT1(field.yup().isAllocated());
  ASSERT1(field.ydown().isAllocated());
  PetscCellVector out(mapping);
  PetscScalar* x{nullptr};
  BOUT_DO_PETSC(VecGetArray(out.raw(), &x));
  mapping->mapLocalField([&](PetscInt row, const Ind3D& i) { x[row] = field[i]; });
  const auto& yup = field.yup();
  mapping->mapLocalYup([&](PetscInt row, const Ind3D& i) { x[row] = yup[i]; });
  const auto& ydown = field.ydown();
  mapping->mapLocalYdown([&](PetscInt row, const Ind3D& i) { x[row] = ydown[i]; });
  BOUT_DO_PETSC(VecRestoreArray(out.raw(), &x));
  return out;
}

Field3D toField3D(const PetscCellVector& vec, const Field3D& prototype) {
  auto mapping = std::static_pointer_cast<const PetscCellMapping>(vec.getMapping());
  // Cells outside the mapping (guards, wall nodes, padding) are zero,
  // not uninitialised memory
  Field3D result{zeroFrom(prototype)};
  result.splitParallelSlices();
  result.yup() = 0.0;
  result.ydown() = 0.0;

  const PetscScalar* x{nullptr};
  BOUT_DO_PETSC(VecGetArrayRead(vec.raw(), &x));
  mapping->mapLocalField([&](PetscInt row, const Ind3D& i) { result[i] = x[row]; });
  mapping->mapLocalYup([&](PetscInt row, const Ind3D& i) { result.yup()[i] = x[row]; });
  mapping->mapLocalYdown(
      [&](PetscInt row, const Ind3D& i) { result.ydown()[i] = x[row]; });
  BOUT_DO_PETSC(VecRestoreArrayRead(vec.raw(), &x));

  return result;
}

Field3D PetscOperators::meshGetField3D(Mesh* mesh, const std::string& name) {
  Field3D result;
  if (mesh->get(result, name, 0.0, false) != 0) {
    throw BoutException("PetscOperators requires field '{}'", name);
  }
  return result;
}

int PetscOperators::meshGetInt(const std::string& name) const {
  int result{0};
  if (mesh->get(result, name) != 0) {
    throw BoutException("PetscOperators requires int '{}'", name);
  }
  return result;
}

PetscOperators::PetscOperators(Mesh* mesh)
    : mesh(mesh), cell_mapping(std::make_shared<PetscCellMapping>(
                      meshGetField3D(mesh, "cell_number"),
                      meshGetField3D(mesh, "forward_cell_number"),
                      meshGetField3D(mesh, "backward_cell_number"),
                      meshGetInt("total_cells"), mesh->isUnstructured())),
      forward_leg_interior_number(meshGetField3D(mesh, "forward_leg_interior_number")),
      forward_leg_boundary_number(meshGetField3D(mesh, "forward_leg_boundary_number")),
      backward_leg_interior_number(meshGetField3D(mesh, "backward_leg_interior_number")),
      backward_leg_boundary_number(meshGetField3D(mesh, "backward_leg_boundary_number")) {
  std::vector<int> local_forward_legs;
  std::vector<int> local_backward_legs;
  cell_mapping->mapOwnedInteriorCells([&](PetscInt, const Ind3D& i, int) {
    const int f_int = ROUND(forward_leg_interior_number[i]);
    const int f_bnd = ROUND(forward_leg_boundary_number[i]);
    const int b_int = ROUND(backward_leg_interior_number[i]);
    const int b_bnd = ROUND(backward_leg_boundary_number[i]);
    if (f_int >= 0) {
      local_forward_legs.push_back(f_int);
    }
    if (f_bnd >= 0) {
      local_forward_legs.push_back(f_bnd);
    }
    if (b_int >= 0) {
      local_backward_legs.push_back(b_int);
    }
    if (b_bnd >= 0) {
      local_backward_legs.push_back(b_bnd);
    }
  });

  forward_leg_mapping = std::make_shared<PetscLegMapping>(meshGetInt("n_forward_legs"),
                                                          std::move(local_forward_legs),
                                                          mesh->isUnstructured());
  backward_leg_mapping = std::make_shared<PetscLegMapping>(meshGetInt("n_backward_legs"),
                                                           std::move(local_backward_legs),
                                                           mesh->isUnstructured());
}

namespace {
/// The rows of the CSR matrix @p name of the grid file that this rank owns,
/// with the checks of readLocalCSR (collective: all ranks fail together).
/// Rows of the space @p rows (size @p n_rows_name in the grid file), columns
/// (of kind @p column_kind) of the space @p cols (size @p n_cols_name)
template <typename Operator, typename Rows, typename Columns>
Operator readOwnedRows(Mesh* mesh, const std::string& name, const Rows& rows,
                       const std::string& n_rows_name, const Columns& cols,
                       const std::string& n_cols_name, const std::string& column_kind) {
  const bout::petsc::CSRSpec spec{name,        static_cast<int>(rows->globalSize()),
                                  n_rows_name, static_cast<int>(cols->globalSize()),
                                  n_cols_name, column_kind};
  return Operator(rows, cols,
                  bout::petsc::readLocalCSR(mesh, spec, rows->localStoredIndices()));
}
} // namespace

PetscForwardOperator PetscOperators::forward() const {
  if (!mesh->isUnstructured()) {
    // Structured meshes: the whole arrays; rows beyond the end of the rows
    // array are empty
    return PetscForwardOperator(forward_leg_mapping, cell_mapping,
                                 meshGetArray<int>("forward_rows"),
                                 meshGetArray<int>("forward_columns"),
                                 meshGetArray<BoutReal>("forward_weights"));
  }
  // Unstructured meshes: the owned rows
  return readOwnedRows<PetscForwardOperator>(mesh, "forward", forward_leg_mapping,
                                             "n_forward_legs", cell_mapping,
                                             "total_cells", "cell index");
}

PetscBackwardOperator PetscOperators::backward() const {
  if (!mesh->isUnstructured()) {
    // Structured meshes: the whole arrays; rows beyond the end of the rows
    // array are empty
    return PetscBackwardOperator(backward_leg_mapping, cell_mapping,
                                 meshGetArray<int>("backward_rows"),
                                 meshGetArray<int>("backward_columns"),
                                 meshGetArray<BoutReal>("backward_weights"));
  }
  // Unstructured meshes: the owned rows
  return readOwnedRows<PetscBackwardOperator>(mesh, "backward", backward_leg_mapping,
                                              "n_backward_legs", cell_mapping,
                                              "total_cells", "cell index");
}

template <typename LegTag>
PetscOperator<LegTag, CellSpaceTag>
PetscOperators::buildInjection(const Field3D& interior_leg_number,
                               const Field3D& boundary_leg_number,
                               std::shared_ptr<const PetscLegMapping> leg_mapping) const {
  using Op = PetscOperator<LegTag, CellSpaceTag>;
  bout::petsc::UniqueMat mat{new Mat{nullptr}};
  BOUT_DO_PETSC(MatCreate(BoutComm::get(), mat.get()));
  BOUT_DO_PETSC(MatSetType(*mat, MATMPIAIJ));
  BOUT_DO_PETSC(MatSetSizes(*mat, leg_mapping->localSize(), cell_mapping->localSize(),
                            leg_mapping->globalSize(), cell_mapping->globalSize()));
  BOUT_DO_PETSC(MatMPIAIJSetPreallocation(*mat, 1, nullptr, 1, nullptr));
  const PetscScalar one = 1.0;
  cell_mapping->mapOwnedInteriorCells([&](PetscInt cell_row, const Ind3D& i, int) {
    const int interior = ROUND(interior_leg_number[i]);
    const int boundary = ROUND(boundary_leg_number[i]);
    if (interior >= 0) {
      const PetscInt leg_row = leg_mapping->storedToPetsc(interior);
      BOUT_DO_PETSC(MatSetValues(*mat, 1, &leg_row, 1, &cell_row, &one, INSERT_VALUES));
    }
    if (boundary >= 0) {
      const PetscInt leg_row = leg_mapping->storedToPetsc(boundary);
      BOUT_DO_PETSC(MatSetValues(*mat, 1, &leg_row, 1, &cell_row, &one, INSERT_VALUES));
    }
  });
  BOUT_DO_PETSC(MatAssemblyBegin(*mat, MAT_FINAL_ASSEMBLY));
  BOUT_DO_PETSC(MatAssemblyEnd(*mat, MAT_FINAL_ASSEMBLY));
  return Op(leg_mapping, cell_mapping, std::move(mat));
}

template PetscForwardOperator PetscOperators::buildInjection<ForwardLegSpaceTag>(
    const Field3D&, const Field3D&, std::shared_ptr<const PetscLegMapping>) const;
template PetscBackwardOperator PetscOperators::buildInjection<BackwardLegSpaceTag>(
    const Field3D&, const Field3D&, std::shared_ptr<const PetscLegMapping>) const;

PetscForwardOperator PetscOperators::injectForward() const {
  return buildInjection<ForwardLegSpaceTag>(
      forward_leg_interior_number, forward_leg_boundary_number, forward_leg_mapping);
}

PetscBackwardOperator PetscOperators::injectBackward() const {
  return buildInjection<BackwardLegSpaceTag>(
      backward_leg_interior_number, backward_leg_boundary_number, backward_leg_mapping);
}

PetscForwardLegVector PetscOperators::forwardLegWeights() const {
  return loadLegWeights<PetscForwardLegVector>("forward_leg_weights",
                                               forward_leg_mapping);
}

PetscBackwardLegVector PetscOperators::backwardLegWeights() const {
  return loadLegWeights<PetscBackwardLegVector>("backward_leg_weights",
                                                backward_leg_mapping);
}

PetscCellOperator PetscOperators::diagonal(const Field3D& f) const {
  return PetscCellOperator::diagonal(cell_mapping, makePetscCellVector(cell_mapping, f));
}

PetscForwardLegOperator PetscOperators::diagonal(const PetscForwardLegVector& v) const {
  return PetscForwardLegOperator::diagonal(forward_leg_mapping, v);
}

PetscBackwardLegOperator PetscOperators::diagonal(const PetscBackwardLegVector& v) const {
  return PetscBackwardLegOperator::diagonal(backward_leg_mapping, v);
}

PetscOperators::Parallel PetscOperators::getParallel() const {
  // Set boundaries
  const PetscCellOperator& Neumann_fwd =
      makeNeumannOperator(cell_mapping, BoundaryDirection::Forward); // C <- C
  const PetscCellOperator& Neumann_bwd =
      makeNeumannOperator(cell_mapping, BoundaryDirection::Backward); // C <- C

  // Primitive operators from the mesh / metadata
  auto Forward = this->forward();             // L+ <- C
  auto Backward = this->backward();           // L- <- C
  auto Inject_plus = this->injectForward();   // L+ <- C
  auto Inject_minus = this->injectBackward(); // L- <- C

  // Leg weights
  const auto w_plus_vec = forwardLegWeights();
  const auto w_minus_vec = backwardLegWeights();
  const auto W_plus = diagonal(w_plus_vec);   // L+ <- L+
  const auto W_minus = diagonal(w_minus_vec); // L- <- L-

  // Weighted adjoints: C <- L+ and C <- L-
  // The Neumann_f/bwd operators set the boundary cells to which the legs are connected
  auto Restrict_minus = Neumann_fwd * Inject_plus.transpose() * W_plus;
  auto Restrict_plus = Neumann_bwd * Inject_minus.transpose() * W_minus;

  auto* coords = mesh->getCoordinates();

  // Parallel spacing in cell space
  Field3D dl = Coordinates::FieldMetric{coords->dy() * sqrt(coords->g_22())};
  dl.splitParallelSlices();
  dl.yup() = 0.0;
  dl.ydown() = 0.0;
  dl.applyParallelBoundary("parallel_neumann_o1");

  // Cell volume
  Field3D dV =
      Coordinates::FieldMetric{coords->J() * coords->dx() * coords->dy() * coords->dz()};
  if (mesh->isUnstructured() and mesh->sourceHasVar("dagp_us_volume")) {
    // Unstructured grids use dx = dz = 1 and store the poloidal volume
    // element of each node (its dual cell) separately: the area, times the
    // major radius on cylindrical grids. The physical volume is dy times
    // this, the measure that the perpendicular operator conserves. J is not
    // used: it is sqrt(g_22) on these grids, which would count R twice.
    dV = Coordinates::FieldMetric{coords->dy()} * meshGetField3D(mesh, "dagp_us_volume");
  }
  dV.splitParallelSlices();
  dV.yup() = 0.0;
  dV.ydown() = 0.0;
  dV.applyParallelBoundary("parallel_neumann_o1");

  Field3D neg_inv_dV = -1.0 / dV;
  neg_inv_dV.splitParallelSlices();
  neg_inv_dV.yup() = 0.0;
  neg_inv_dV.ydown() = 0.0;
  neg_inv_dV.applyParallelBoundary("parallel_neumann_o1");

  const auto DV = diagonal(dV);
  const auto Neg_inv_dV = diagonal(neg_inv_dV);

  // Unweighted interpolation to +1/2 and -1/2 legs
  auto Interp_plus = (Forward + Inject_plus) * 0.5;    // L+ <- C
  auto Interp_minus = (Backward + Inject_minus) * 0.5; // L- <- C

  // Leg-centered dl
  const auto dl_plus = Interp_plus(dl);
  const auto dl_minus = Interp_minus(dl);

  const auto inv_dl_plus = PetscForwardLegVector::reciprocal(dl_plus);
  const auto inv_dl_minus = PetscBackwardLegVector::reciprocal(dl_minus);

  const auto Inv_dl_plus = diagonal(inv_dl_plus);   // L+ <- L+
  const auto Inv_dl_minus = diagonal(inv_dl_minus); // L- <- L-

  // Half-step gradients
  auto Grad_plus = Inv_dl_plus * (Forward - Inject_plus);     // L+ <- C
  auto Grad_minus = Inv_dl_minus * (Inject_minus - Backward); // L- <- C

  // Cell-centered central gradient
  // Apply Neumann so that the yup/ydown cells are set. This is needed
  // so that Div_par has the correct dependence on yup/down cells.
  auto Grad_par =
      ((Restrict_minus * Grad_plus) + (Restrict_plus * Grad_minus)) * 0.5; // C <- C

  // Leg-centered volumes from unweighted interpolation
  const auto dV_plus = Interp_plus(dV);   // L+
  const auto dV_minus = Interp_minus(dV); // L-

  // Physical leg volumes include the leg weights
  const auto dV_leg_plus = PetscForwardLegVector::pointwiseMultiply(dV_plus, w_plus_vec);
  const auto dV_leg_minus =
      PetscBackwardLegVector::pointwiseMultiply(dV_minus, w_minus_vec);

  const auto DV_leg_plus = diagonal(dV_leg_plus);   // L+ <- L+
  const auto DV_leg_minus = diagonal(dV_leg_minus); // L- <- L-

  // Support-operator divergence from half-step gradients
  auto Div_minus = Neg_inv_dV * Grad_plus.transpose() * DV_leg_plus;  // C <- L+
  auto Div_plus = Neg_inv_dV * Grad_minus.transpose() * DV_leg_minus; // C <- L-

  // Cell-centered divergence paired with the cell-centered gradient
  auto Div_par = Neg_inv_dV * Grad_par.transpose() * DV; // C <- C

  // Diffusion operator assembled from the half-step pieces: C <- C
  auto Div_par_Grad_par = [&]() {
    if (!mesh->isUnstructured()) {
      return ((Div_minus * Grad_plus) + (Div_plus * Grad_minus)) * 0.5;
    }
    // Unstructured meshes: boundary virtual cells own no legs, so a face at a
    // parallel boundary appears in only one of the two half-operators (as the
    // leg from the last cell into the boundary cell), while every interior
    // face appears in both. Boundary legs therefore get weight 2 in their
    // half-operator, so that the average of the two halves contains the full
    // boundary flux.
    const auto Bndry_weight_plus = diagonal(legValues<PetscForwardLegVector>(
        forward_leg_boundary_number, forward_leg_mapping, 1.0, 2.0));
    const auto Bndry_weight_minus = diagonal(legValues<PetscBackwardLegVector>(
        backward_leg_boundary_number, backward_leg_mapping, 1.0, 2.0));
    return ((Div_minus * Bndry_weight_plus * Grad_plus)
            + (Div_plus * Bndry_weight_minus * Grad_minus))
           * 0.5;
  }();

  Parallel par{// Cell <- Cell operators
               std::move(Grad_par), std::move(Div_par), std::move(Div_par_Grad_par),
               std::move(dV),

               // Leg <-> Cell operators
               std::move(Grad_minus), std::move(Grad_plus), std::move(Div_minus),
               std::move(Div_plus),

               std::move(Backward), std::move(Forward), std::move(Inject_minus),
               std::move(Inject_plus),

               std::move(Interp_minus), std::move(Interp_plus),

               std::move(Restrict_minus), std::move(Restrict_plus),

               interiorLegMask<PetscForwardLegVector>(forward_leg_boundary_number,
                                                      forward_leg_mapping),
               interiorLegMask<PetscBackwardLegVector>(backward_leg_boundary_number,
                                                       backward_leg_mapping),

               // K2 divergence: read on first use (hasK2)
               std::nullopt, std::nullopt, nullptr, nullptr};

  if (mesh->sourceHasVar("k2_forward_weights")
      or mesh->sourceHasVar("k2_backward_weights")) {
    // Keep the leg quantities of this mesh needed to read the K2 matrices;
    // they are read only if a K2 operator is used
    par.k2_source = std::make_shared<const Parallel::K2Source>(Parallel::K2Source{
        this, PetscForwardLegVector::pointwiseMultiply(dV_leg_plus, inv_dl_plus),
        PetscBackwardLegVector::pointwiseMultiply(dV_leg_minus, inv_dl_minus),
        inv_dl_plus.copy(), inv_dl_minus.copy()});
  }
  return par;
}

namespace {
/// max |v| over the legs where mask is 1
template <typename LegVector>
BoutReal maskedMaxAbs(const LegVector& v, const LegVector& mask) {
  const auto masked = LegVector::pointwiseMultiply(v, mask);
  PetscReal result{0.0};
  BOUT_DO_PETSC(VecNorm(masked.raw(), NORM_INFINITY, &result));
  return result;
}

template <typename LegVector>
BoutReal maxAbs(const LegVector& v) {
  PetscReal result{0.0};
  BOUT_DO_PETSC(VecNorm(v.raw(), NORM_INFINITY, &result));
  return result;
}
} // namespace

bool PetscOperators::Parallel::hasK2() const {
  if (k2_source) {
    // First use: read the matrices. On an error the message is kept and
    // every later use rethrows it without reading again (the checks are
    // global, so all processors fail together); the matrices stay unset.
    const auto source = std::move(k2_source);
    k2_source.reset();
    try {
      source->operators->loadK2(*this, *source);
    } catch (...) {
      k2_error = std::current_exception();
      throw;
    }
  }
  if (k2_error) {
    std::rethrow_exception(k2_error);
  }
  return Div_minus_k2.has_value() and Div_plus_k2.has_value();
}

void PetscOperators::loadK2(const Parallel& par, const Parallel::K2Source& source) const {
  // The K2 weights contain 1 / dl+- computed by the grid generator from the
  // metric in the grid file (dl = dy * sqrt(g_22), SI units), whereas the
  // leg fluxes use the parallel lengths of this mesh, which may be
  // normalised (Hermes-3 divides g_22 by rho_s0^2 on FCI grids). Convert
  // the K2 columns to the lengths of this mesh: factor dl_file / dl_mesh
  // on each leg (1 if the metric is used unchanged).
  for (const char* name : {"k2_version", "dy", "g_22"}) {
    if (not mesh->sourceHasVar(name)) {
      throw BoutException("The grid file has K2 matrices but no {:s}, which they need; "
                          "regenerate the grid with the current zoidberg",
                          name);
    }
  }
  Field3D dl_file = meshGetField3D(mesh, "dy") * sqrt(meshGetField3D(mesh, "g_22"));
  dl_file.splitParallelSlices();
  dl_file.yup() = 0.0;
  dl_file.ydown() = 0.0;
  dl_file.applyParallelBoundary("parallel_neumann_o1");
  const auto& scale_plus = source.scale_plus;
  const auto& scale_minus = source.scale_minus;
  const auto length_plus = PetscForwardLegVector::pointwiseMultiply(
      par.Interp_plus(dl_file), source.inv_dl_plus);
  const auto length_minus = PetscBackwardLegVector::pointwiseMultiply(
      par.Interp_minus(dl_file), source.inv_dl_minus);

  constexpr int supported_version = 1;
  int version{0};
  mesh->get(version, "k2_version", 0);
  if (version < 1 or version > supported_version) {
    throw BoutException("K2 matrices of version {} in the grid file; this BOUT++ "
                        "supports version {}",
                        version, supported_version);
  }
  // Columns scaled from the lengths of the grid file to those of this mesh
  // (assigned to par only after all checks have passed)
  PetscForwardToCellOperator div_minus_k2 =
      readOwnedRows<PetscForwardToCellOperator>(mesh, "k2_forward", cell_mapping,
                                                "total_cells", forward_leg_mapping,
                                                "n_forward_legs", "leg index")
      * diagonal(length_plus);
  PetscBackwardToCellOperator div_plus_k2 =
      readOwnedRows<PetscBackwardToCellOperator>(mesh, "k2_backward", cell_mapping,
                                                 "total_cells", backward_leg_mapping,
                                                 "n_backward_legs", "leg index")
      * diagonal(length_minus);

  // Conservation: every interior leg flux leaves one cell and enters others,
  // so the dV-weighted column sums vanish on interior legs:
  // (dV^T Div_k2)_l = 0. This fails if the generator used another cell
  // volume (dy * dagp_us_volume) than this grid provides. The scale is the
  // own-face entry of a leg, dV_leg / dl (the support-operator column).
  const auto dV = makePetscCellVector(cell_mapping, par.dV);
  PetscForwardLegVector colsum_plus(forward_leg_mapping);
  PetscBackwardLegVector colsum_minus(backward_leg_mapping);
  BOUT_DO_PETSC(MatMultTranspose(div_minus_k2.raw(), dV.raw(), colsum_plus.raw()));
  BOUT_DO_PETSC(MatMultTranspose(div_plus_k2.raw(), dV.raw(), colsum_minus.raw()));
  const BoutReal error_plus =
      maskedMaxAbs(colsum_plus, par.Interior_plus) / maxAbs(scale_plus);
  const BoutReal error_minus =
      maskedMaxAbs(colsum_minus, par.Interior_minus) / maxAbs(scale_minus);
  constexpr BoutReal tolerance = 1e-10;
  if (not(error_plus < tolerance and error_minus < tolerance)) {
    throw BoutException(
        "The K2 divergence matrices of the grid file are not conservative with the "
        "cell volume dy * dagp_us_volume of this grid: relative dV-weighted column "
        "sums {:e} (forward), {:e} (backward), tolerance {:e}. Were they generated "
        "for this grid?",
        error_plus, error_minus, tolerance);
  }
  par.Div_minus_k2 = std::move(div_minus_k2);
  par.Div_plus_k2 = std::move(div_plus_k2);
  PetscReal length_min{0.0};
  PetscReal length_max{0.0};
  PetscReal length_min_minus{0.0};
  PetscReal length_max_minus{0.0};
  BOUT_DO_PETSC(VecMin(length_plus.raw(), nullptr, &length_min));
  BOUT_DO_PETSC(VecMax(length_plus.raw(), nullptr, &length_max));
  BOUT_DO_PETSC(VecMin(length_minus.raw(), nullptr, &length_min_minus));
  BOUT_DO_PETSC(VecMax(length_minus.raw(), nullptr, &length_max_minus));
  length_min = std::min(length_min, length_min_minus);
  length_max = std::max(length_max, length_max_minus);
  output_info.write("PetscOperators: K2 parallel divergence loaded (conservation "
                    "{:.1e} forward, {:.1e} backward; length factor grid file / "
                    "mesh {:e} to {:e})\n",
                    error_plus, error_minus, length_min, length_max);
}

namespace {
/// Half-step leg fluxes K * Grad f on both sides with the boundary treatment
/// of the support operators (see getParallel): if bndry_flux, boundary legs
/// weighted 2 if double_boundary, otherwise 1; without bndry_flux zero.
std::pair<PetscForwardLegVector, PetscBackwardLegVector>
legFluxes(const PetscOperators::Parallel& par, const Field3D& K, const Field3D& f,
          bool bndry_flux, bool double_boundary) {
  auto flux_plus = par.Grad_plus(f);
  auto flux_minus = par.Grad_minus(f);
  const auto K_plus = par.Interp_plus(K);
  const auto K_minus = par.Interp_minus(K);
  flux_plus = PetscForwardLegVector::pointwiseMultiply(K_plus, flux_plus);
  flux_minus = PetscBackwardLegVector::pointwiseMultiply(K_minus, flux_minus);
  if (bndry_flux and double_boundary) {
    // A boundary face appears in only one half-operator (see getParallel):
    // weight 2 on boundary legs, i.e. flux * (2 - interior mask)
    flux_plus = (flux_plus * 2.0)
                - PetscForwardLegVector::pointwiseMultiply(flux_plus, par.Interior_plus);
    flux_minus =
        (flux_minus * 2.0)
        - PetscBackwardLegVector::pointwiseMultiply(flux_minus, par.Interior_minus);
  } else if (not bndry_flux) {
    // No flux through the parallel boundaries
    flux_plus = PetscForwardLegVector::pointwiseMultiply(flux_plus, par.Interior_plus);
    flux_minus =
        PetscBackwardLegVector::pointwiseMultiply(flux_minus, par.Interior_minus);
  }
  return {std::move(flux_plus), std::move(flux_minus)};
}

void requireK2(const PetscOperators::Parallel& par) {
  if (not par.hasK2()) {
    throw BoutException(
        "The K2 parallel divergence (conduction_method = PetscOperatorK2) needs the "
        "matrices k2_forward_rows/columns/weights and k2_backward_rows/columns/weights "
        "in the grid file, which this grid does not have. Regenerate the grid with a "
        "zoidberg version that writes them, or add them to the grid file.");
  }
}
} // namespace

Field3D PetscOperators::Parallel::Div_par_K_Grad_par(const Field3D& K, const Field3D& f,
                                                     bool bndry_flux) const {
  // Boundary legs weighted 2 on unstructured meshes, 1 on structured meshes
  const auto [flux_plus, flux_minus] =
      legFluxes(*this, K, f, bndry_flux, f.getMesh()->isUnstructured());
  const auto div_minus = Div_minus(flux_plus);
  const auto div_plus = Div_plus(flux_minus);
  return (toField3D(div_minus, K) + toField3D(div_plus, K)) * 0.5;
}

Field3D PetscOperators::Parallel::Div_par_K_Grad_par_k2(const Field3D& K,
                                                        const Field3D& f,
                                                        bool bndry_flux) const {
  requireK2(*this);
  const auto [flux_plus, flux_minus] = legFluxes(*this, K, f, bndry_flux, true);
  const auto div_minus = (*Div_minus_k2)(flux_plus);
  const auto div_plus = (*Div_plus_k2)(flux_minus);
  return (toField3D(div_minus, K) + toField3D(div_plus, K)) * 0.5;
}

PetscCellOperator makeNeumannOperator(const PetscCellMappingPtr& mapping,
                                      BoundaryDirection direction) {

  // The operator is built using stored indices for both rows and columns,
  // then post-multiplied by getPetscToStored() to convert columns to PETSc
  // ordering — exactly the same pattern as assembleFromCSR.

  const PetscInt n_global = mapping->globalSize();
  const PetscInt n_local = mapping->localSize();

  // Temporary matrix in stored-column ordering.
  // Each row has at most one nonzero (either diagonal or the interior
  // neighbour), so d_nz=1, o_nz=1 is the correct preallocation.
  bout::petsc::UniqueMat temp{new Mat{nullptr}};
  BOUT_DO_PETSC(MatCreate(BoutComm::get(), temp.get()));
  BOUT_DO_PETSC(MatSetType(*temp, MATMPIAIJ));
  BOUT_DO_PETSC(MatSetSizes(*temp, n_local, n_local, n_global, n_global));
  BOUT_DO_PETSC(MatMPIAIJSetPreallocation(*temp, 1, nullptr, 1, nullptr));

  const PetscScalar one = 1.0;

  // Iterate over all locally owned cells using mapLocalField (interior +
  // X-boundary) and mapLocalYup / mapLocalYdown (parallel boundary virtual
  // cells).  For each cell we insert exactly one entry.
  //
  // mapLocalField visits cells whose stored index comes from cell_number.
  // mapLocalYup visits cells whose stored index comes from forward_cell_number.
  // mapLocalYdown visits cells whose stored index comes from backward_cell_number.
  //
  // For a forward boundary virtual cell at field index i.yp():
  //   row = stored index from forward_cell_number (the virtual cell)
  //   col = stored index from cell_number at the source cell i
  //   => virtual cell copies from the adjacent interior cell (Neumann)
  //
  // For a backward boundary virtual cell at field index i.ym():
  //   row = stored index from backward_cell_number (the virtual cell)
  //   col = stored index from cell_number at the source cell i
  //
  // For all other cells the row is the diagonal (identity).

  // Identity rows: all cells in the interior and X-boundary regions
  mapping->mapLocalField([&](PetscInt local_row, const Ind3D& i) {
    const PetscInt petsc_row = mapping->rowStart() + local_row;
    const int stored_col = ROUND(mapping->cell_number[i]);
    if (stored_col < 0) {
      throw BoutException("Check failed: stored_col, mapLocalField");
    }
    const PetscInt col = static_cast<PetscInt>(stored_col);
    BOUT_DO_PETSC(MatSetValues(*temp, 1, &petsc_row, 1, &col, &one, INSERT_VALUES));
  });

  if ((direction == BoundaryDirection::Forward)
      or (direction == BoundaryDirection::Both)) {
    // Set forward rows from interior columns
    mapping->mapLocalYup([&](PetscInt local_row, const Ind3D& i_yp) {
      const PetscInt petsc_row = mapping->rowStart() + local_row;
      const Ind3D i_src = i_yp.ym();
      const int stored_row_check = ROUND(mapping->forward_cell_number[i_src]);
      if (stored_row_check < 0) {
        throw BoutException("Check failed: stored_row, mapLocalYup");
      }
      const int stored_col = ROUND(mapping->cell_number[i_src]);
      if (stored_col < 0) {
        throw BoutException("Check failed: stored_col, mapLocalYup");
      }
      const PetscInt col = static_cast<PetscInt>(stored_col);
      BOUT_DO_PETSC(MatSetValues(*temp, 1, &petsc_row, 1, &col, &one, INSERT_VALUES));
    });
  } else {
    // Identity rows in forward boundary
    mapping->mapLocalYup([&](PetscInt local_row, const Ind3D& i_yp) {
      const PetscInt petsc_row = mapping->rowStart() + local_row;
      const Ind3D i_src = i_yp.ym();
      const int stored_col = ROUND(mapping->forward_cell_number[i_src]);
      if (stored_col < 0) {
        throw BoutException("Check failed: stored_col, mapLocalYup identity");
      }
      const PetscInt col = static_cast<PetscInt>(stored_col);
      BOUT_DO_PETSC(MatSetValues(*temp, 1, &petsc_row, 1, &col, &one, INSERT_VALUES));
    });
  }

  if ((direction == BoundaryDirection::Backward)
      or (direction == BoundaryDirection::Both)) {
    // Set backward rows from interior columns
    mapping->mapLocalYdown([&](PetscInt local_row, const Ind3D& i_ym) {
      const PetscInt petsc_row = mapping->rowStart() + local_row;
      const Ind3D i_src = i_ym.yp();
      const int stored_row_check = ROUND(mapping->backward_cell_number[i_src]);
      if (stored_row_check < 0) {
        throw BoutException("Check failed: stored_row, mapLocalYdown");
      }
      const int stored_col = ROUND(mapping->cell_number[i_src]);
      if (stored_col < 0) {
        throw BoutException("Check failed: stored_col, mapLocalYdown");
      }
      const PetscInt col = static_cast<PetscInt>(stored_col);
      BOUT_DO_PETSC(MatSetValues(*temp, 1, &petsc_row, 1, &col, &one, INSERT_VALUES));
    });
  } else {
    // Identity rows in backward boundary
    mapping->mapLocalYdown([&](PetscInt local_row, const Ind3D& i_ym) {
      const PetscInt petsc_row = mapping->rowStart() + local_row;
      const Ind3D i_src = i_ym.yp();
      const int stored_col = ROUND(mapping->backward_cell_number[i_src]);
      if (stored_col < 0) {
        throw BoutException("Check failed: stored_col, mapLocalYdown identity");
      }
      const PetscInt col = static_cast<PetscInt>(stored_col);
      BOUT_DO_PETSC(MatSetValues(*temp, 1, &petsc_row, 1, &col, &one, INSERT_VALUES));
    });
  }

  BOUT_DO_PETSC(MatAssemblyBegin(*temp, MAT_FINAL_ASSEMBLY));
  BOUT_DO_PETSC(MatAssemblyEnd(*temp, MAT_FINAL_ASSEMBLY));

  // Post-multiply by getPetscToStored() to convert stored column indices to
  // PETSc column indices — identical to the final step in assembleFromCSR.
  bout::petsc::UniqueMat out{new Mat{nullptr}};
  BOUT_DO_PETSC(MatMatMult(*temp, mapping->getPetscToStored(), MAT_INITIAL_MATRIX,
                           PETSC_DETERMINE, out.get()));

  return PetscCellOperator(mapping, mapping, std::move(out));
}

Field3D PetscOperators::computeYup(const Field3D& f) const {
  ASSERT1(f.hasParallelSlices());
  ASSERT1(f.yup().isAllocated());
  ASSERT1(f.ydown().isAllocated());

  if (!cache_forward.has_value()) {
    cache_forward = this->forward();
  }
  auto leg = cache_forward.value()(f);

  const PetscScalar* leg_x{nullptr};
  BOUT_DO_PETSC(VecGetArrayRead(leg.raw(), &leg_x));

  // Points without an interior leg (field line leaves the domain) are
  // parallel boundary points, which boundary conditions set: zero on
  // unstructured meshes, NaN on structured meshes
  const bool unstructured = mesh->isUnstructured();
  Field3D result{unstructured ? zeroFrom(f) : emptyFrom(f)};

  const PetscInt leg_row_start = forward_leg_mapping->rowStart();

  cell_mapping->mapOwnedInteriorCells([&](PetscInt /*cell_row*/, const Ind3D& i, int) {
    const int interior = ROUND(forward_leg_interior_number[i]);

    BoutReal value = 0.0;
    if (interior >= 0) {
      const PetscInt row = forward_leg_mapping->storedToPetsc(interior) - leg_row_start;
      value = leg_x[row];
    } else if (not unstructured) {
      value = BoutNaN;
    }
    result[i.yp()] = value;
  });

  BOUT_DO_PETSC(VecRestoreArrayRead(leg.raw(), &leg_x));

  // Dirichlet wall nodes (unstructured meshes) have no legs:
  // identity slices, so that operators over RGN_NOBNDRY see their values
  if (mesh->isUnstructured()) {
    BOUT_FOR_SERIAL(i, mesh->getRegion3D("RGN_WALL_NODES")) { result[i.yp()] = f[i]; }
  }

  return result;
}

Field3D PetscOperators::computeYdown(const Field3D& f) const {
  ASSERT1(f.hasParallelSlices());
  ASSERT1(f.yup().isAllocated());
  ASSERT1(f.ydown().isAllocated());

  if (!cache_backward.has_value()) {
    cache_backward = this->backward();
  }
  auto leg = cache_backward.value()(f);

  const PetscScalar* leg_x{nullptr};
  BOUT_DO_PETSC(VecGetArrayRead(leg.raw(), &leg_x));

  // Points without an interior leg (field line leaves the domain) are
  // parallel boundary points, which boundary conditions set: zero on
  // unstructured meshes, NaN on structured meshes
  const bool unstructured = mesh->isUnstructured();
  Field3D result{unstructured ? zeroFrom(f) : emptyFrom(f)};

  const PetscInt leg_row_start = backward_leg_mapping->rowStart();

  cell_mapping->mapOwnedInteriorCells([&](PetscInt /*cell_row*/, const Ind3D& i, int) {
    const int interior = ROUND(backward_leg_interior_number[i]);

    BoutReal value = 0.0;
    if (interior >= 0) {
      const PetscInt row = backward_leg_mapping->storedToPetsc(interior) - leg_row_start;
      value = leg_x[row];
    } else if (not unstructured) {
      value = BoutNaN;
    }
    result[i.ym()] = value;
  });

  BOUT_DO_PETSC(VecRestoreArrayRead(leg.raw(), &leg_x));

  // Dirichlet wall nodes (unstructured meshes) have no legs:
  // identity slices, so that operators over RGN_NOBNDRY see their values
  if (mesh->isUnstructured()) {
    BOUT_FOR_SERIAL(i, mesh->getRegion3D("RGN_WALL_NODES")) { result[i.ym()] = f[i]; }
  }

  return result;
}

std::shared_ptr<PetscOperators> PetscOperators::Cache::get(Mesh* mesh) {
  if (auto search = petscOp.find(mesh); search != petscOp.end()) {
    return search->second;
  }
  auto op = std::make_shared<PetscOperators>(mesh);
  petscOp[mesh] = op;
  return op;
}

std::shared_ptr<PetscOperators::Parallel> PetscOperators::Cache::getParallel(Mesh* mesh) {
  if (auto search = parOp.find(mesh); search != parOp.end()) {
    return search->second;
  }
  auto op = get(mesh);
  auto par = std::make_shared<PetscOperators::Parallel>(op->getParallel());
  parOp[mesh] = par;
  return par;
}

void PetscOperators::Cache::release(Mesh* mesh) {
  // The Parallel operators are derived from the PetscOperators: release first
  parOp.erase(mesh);
  petscOp.erase(mesh);
}

void PetscOperators::Cache::cleanup() {
  parOp.clear();
  petscOp.clear();
}

std::map<Mesh*, std::shared_ptr<PetscOperators::Parallel>> PetscOperators::Cache::parOp;
std::map<Mesh*, std::shared_ptr<PetscOperators>> PetscOperators::Cache::petscOp;
#endif
