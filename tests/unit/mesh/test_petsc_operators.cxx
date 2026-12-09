#include "bout/build_defines.hxx"

#if BOUT_HAS_PETSC

#include "gtest/gtest.h"

#include "bout/array.hxx"
#include "bout/bout_types.hxx"
#include "bout/boutexception.hxx"
#include "bout/griddata.hxx"
#include "bout/mesh.hxx"
#include "bout/output.hxx"
#include "bout/output_bout_types.hxx"
#include "bout/petsc_operators.hxx"
#include "bout/region.hxx"

#include "fake_mesh_fixture.hxx"
#include "test_extras.hxx"

#include <cmath>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

// Reuse the "standard" fixture for FakeMesh
using PetscMappingTest = FakeMeshFixture;

TEST_F(PetscMappingTest, create_region_empty) {
  const Field3D cell_number{-1.0}; // No cells >= 0

  auto rgn = PetscCellMapping::create_region(cell_number);

  ASSERT_EQ(0, rgn.size());
}

TEST_F(PetscMappingTest, create_region) {
  Field3D cell_number{-1.0}; // No cells >= 0

  // Note: 1 boundary cell in X and Y
  cell_number(0, 0, 0) = 0; // Corner
  cell_number(1, 1, 0) = 1; // In domain
  cell_number(0, 1, 1) = 2; // Xin boundary

  auto rgn = PetscCellMapping::create_region(cell_number);
  ASSERT_EQ(1, rgn.size());

  const Ind3D expected_ind = cell_number.indexAt(1, 1, 0);
  ASSERT_TRUE(expected_ind == *rgn.begin());
}

TEST_F(PetscMappingTest, create_region_xin) {
  Field3D cell_number{-1.0}; // No cells >= 0

  // Note: 1 boundary cell in X and Y
  cell_number(0, 0, 0) = 0; // Corner
  cell_number(1, 1, 0) = 1; // In domain
  cell_number(0, 1, 1) = 2; // Xin boundary

  auto rgn = PetscCellMapping::create_region_xin(cell_number);
  ASSERT_EQ(1, rgn.size());

  const Ind3D expected_ind = cell_number.indexAt(0, 1, 1);
  ASSERT_TRUE(expected_ind == *rgn.begin());
}

TEST_F(PetscMappingTest, mapping) {
  Field3D cell_number{-1.0}; // No cells >= 0

  // Note: 1 boundary cell in X and Y
  cell_number(0, 0, 0) = 2; // Corner
  cell_number(1, 1, 0) = 0; // In domain
  cell_number(0, 1, 1) = 1; // Xin boundary

  const Field3D forward_cell_number{-1.0};
  const Field3D backward_cell_number{-1.0};

  const PetscCellMapping mapping(cell_number, forward_cell_number, backward_cell_number,
                                 2);

  // Two cells: one evolving and one in xin
  ASSERT_EQ(2, mapping.localSize());
  ASSERT_EQ(2, mapping.globalSize());
}

TEST_F(PetscMappingTest, not_a_permutation) {
  Field3D cell_number{-1.0};
  // Two cells with the same number, and no cell 1: the numbers add up to the
  // size of the space, but are not a permutation
  cell_number(1, 1, 0) = 0;
  cell_number(0, 1, 1) = 0;

  const Field3D forward_cell_number{-1.0};
  const Field3D backward_cell_number{-1.0};

  // Checked on unstructured meshes only
  EXPECT_THROW(
      PetscCellMapping(cell_number, forward_cell_number, backward_cell_number, 2, true),
      BoutException);
}

TEST_F(PetscMappingTest, structured_no_permutation_check) {
  // On structured meshes the stored indices are not checked to be a
  // permutation, and a negative size is not refused
  Field3D cell_number{-1.0};
  cell_number(1, 1, 0) = 0;
  cell_number(0, 1, 1) = 0;
  const Field3D forward_cell_number{-1.0};
  const Field3D backward_cell_number{-1.0};
  EXPECT_NO_THROW(
      PetscCellMapping(cell_number, forward_cell_number, backward_cell_number, 2));
  EXPECT_NO_THROW(PetscLegMapping(-1, {}));
}

TEST_F(PetscMappingTest, negative_stored_index) {
  // Stored indices {-1, 0} for a space of 2: PETSc ignores the negative column,
  // so the numbers add up but the column sums are 0 and 1. Builds with
  // CHECK >= 1 stop at the assertion on the sign, others at the permutation
  // check; each build must reach exactly the path that is meant to catch it
#if CHECK >= 1
  const std::string expected = "stored_col >= 0";
#else
  const std::string expected = "not a permutation of [0, 2)";
#endif
  try {
    PetscLegMapping mapping(2, {-1, 0}, true);
    FAIL() << "No exception";
  } catch (const BoutException& e) {
    const std::string what = e.what();
    EXPECT_TRUE(what.find(expected) != std::string::npos) << what;
  }
}

TEST_F(PetscMappingTest, negative_global_size) {
  // -1 is PETSC_DECIDE to MatSetSizes: the size would be taken from the local
  // sizes and the permutation check skipped. It is refused with its own message
  try {
    PetscLegMapping mapping(-1, {}, true);
    FAIL() << "No exception";
  } catch (const BoutException& e) {
    const std::string what = e.what();
    EXPECT_TRUE(what.find("size of an index space is negative (-1)") != std::string::npos)
        << what;
  }
}

TEST_F(PetscMappingTest, empty_space) {
  // No cells at all: a 0 x 0 mapping, as before the permutation check
  const Field3D cell_number{-1.0};
  const Field3D forward_cell_number{-1.0};
  const Field3D backward_cell_number{-1.0};

  EXPECT_NO_THROW(
      PetscCellMapping(cell_number, forward_cell_number, backward_cell_number, 0));
  const PetscCellMapping mapping(cell_number, forward_cell_number, backward_cell_number,
                                 0);
  EXPECT_EQ(0, mapping.localSize());
  EXPECT_EQ(0, mapping.globalSize());
}

namespace {
/// Grid source with 1D arrays that records the ranges that are read
class RecordingSource : public GridDataSource {
public:
  std::map<std::string, std::vector<int>> ints;
  std::map<std::string, std::vector<BoutReal>> reals;
  std::map<std::string, int> scalars;
  std::map<std::string, Field3D> fields;
  /// Does the source tell the size of its arrays (like GridFile)? If not
  /// (like GridFromOptions) the arrays are read in full
  bool know_shape{true};
  /// Throw (like an I/O error) when a range of this array is read
  std::string fail_on;

  /// Ranges requested: name, offset, length
  std::vector<std::tuple<std::string, int, int>> ranges;
  /// Arrays read in full
  std::vector<std::string> full;

  bool hasVar(const std::string& name) const override {
    return ints.contains(name) or reals.contains(name) or scalars.contains(name)
           or fields.contains(name);
  }
  std::vector<int> getShape(const std::string& name) const override {
    if (not know_shape) {
      return {};
    }
    if (ints.contains(name)) {
      return {static_cast<int>(ints.at(name).size())};
    }
    if (reals.contains(name)) {
      return {static_cast<int>(reals.at(name).size())};
    }
    return {};
  }
  bool get(Mesh*, std::string&, const std::string&, const std::string&) override {
    return false;
  }
  bool get(Mesh*, int& var, const std::string& name, int) override {
    if (not scalars.contains(name)) {
      return false;
    }
    var = scalars.at(name);
    return true;
  }
  bool get(Mesh*, BoutReal&, const std::string&, BoutReal) override { return false; }
  bool get(Mesh*, Field2D&, const std::string&, BoutReal, CELL_LOC) override {
    return false;
  }
  bool get(Mesh*, Field3D& var, const std::string& name, BoutReal, CELL_LOC) override {
    if (not fields.contains(name)) {
      return false;
    }
    var = fields.at(name);
    return true;
  }
  bool get(Mesh*, FieldPerp&, const std::string&, BoutReal, CELL_LOC) override {
    return false;
  }
  bool get(Array<int>& var, const std::string& name) override {
    return getFull(var, ints, name);
  }
  bool get(Array<BoutReal>& var, const std::string& name) override {
    return getFull(var, reals, name);
  }
  bool get(Mesh*, std::vector<int>& var, const std::string& name, int len, int offset,
           Direction) override {
    return getRange(var, ints, name, len, offset);
  }
  bool get(Mesh*, std::vector<BoutReal>& var, const std::string& name, int len,
           int offset, Direction) override {
    return getRange(var, reals, name, len, offset);
  }
  bool hasXBoundaryGuards(Mesh*) override { return true; }
  bool hasYBoundaryGuards() override { return true; }

private:
  template <typename Out, typename Map>
  bool getFull(Out& var, const Map& map, const std::string& name) {
    if (not map.contains(name)) {
      return false;
    }
    full.push_back(name);
    const auto& values = map.at(name);
    var = Out(static_cast<int>(values.size()));
    std::copy(values.begin(), values.end(), var.begin());
    return true;
  }
  template <typename Out, typename Map>
  bool getRange(Out& var, const Map& map, const std::string& name, int len, int offset) {
    if (not map.contains(name)) {
      return false;
    }
    if (name == fail_on) {
      throw std::runtime_error("read failed");
    }
    ranges.emplace_back(name, offset, len);
    const auto& values = map.at(name);
    var.assign(values.begin() + offset, values.begin() + offset + len);
    return true;
  }
};

using Ranges = std::vector<std::tuple<std::string, int, int>>;
} // namespace

// readLocalCSR must read the whole rows array, but only the entries of the owned
// rows of columns and weights
TEST_F(PetscMappingTest, read_local_csr_ranges) {
  FakeMesh localmesh{3, 3, 3};
  auto* source = new RecordingSource;
  localmesh.setGridDataSource(source);
  // Row:      0      1 (empty)  2        3    4        5
  source->ints["m_rows"] = {0, 2, 2, 5, 6, 9, 12};
  source->ints["m_columns"] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
  source->reals["m_weights"] = {10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21};
  const bout::petsc::CSRSpec spec{"m", 6, "rows", 12, "columns"};

  // Rows next to each other in the file are read together; others separately, in
  // the order of the owned rows. Row 7 is outside the matrix: empty
  const std::vector<int> owned{5, 0, 1, 3, 7};
  const auto local = bout::petsc::readLocalCSR(&localmesh, spec, owned);

  EXPECT_EQ(local.ptr, (std::vector<int>{0, 3, 5, 5, 6, 6}));
  EXPECT_EQ(local.cols, (std::vector<int>{9, 10, 11, 0, 1, 5}));
  EXPECT_EQ(local.weights, (std::vector<BoutReal>{19, 20, 21, 10, 11, 15}));
  // The rows array in full once; the entries of the owned rows only (6 of 12)
  EXPECT_EQ(source->ranges, (Ranges{{"m_rows", 0, 7},
                                    {"m_columns", 9, 3},
                                    {"m_weights", 9, 3},
                                    {"m_columns", 0, 2},
                                    {"m_weights", 0, 2},
                                    {"m_columns", 5, 1},
                                    {"m_weights", 5, 1}}));
  EXPECT_TRUE(source->full.empty());

  // No owned rows: only the rows array
  source->ranges.clear();
  const auto none = bout::petsc::readLocalCSR(&localmesh, spec, {});
  EXPECT_EQ(none.ptr, std::vector<int>{0});
  EXPECT_TRUE(none.cols.empty());
  EXPECT_EQ(source->ranges, (Ranges{{"m_rows", 0, 7}}));

  // A column outside the range is an error, naming the rank
  source->ints["m_columns"][4] = 12;
  try {
    bout::petsc::readLocalCSR(&localmesh, spec, {2});
    FAIL() << "No exception";
  } catch (const BoutException& e) {
    EXPECT_NE(std::string(e.what()).find("m_columns: column index 12 outside [0, "
                                         "columns = 12) (first found on rank 0)"),
              std::string::npos);
  }
  // Not in the rows that are owned
  EXPECT_NO_THROW(bout::petsc::readLocalCSR(&localmesh, spec, {0, 3, 4, 5}));

  // A read that fails is reported as the same error on all ranks, after the
  // collective, not as an exception of the source
  source->fail_on = "m_weights";
  try {
    bout::petsc::readLocalCSR(&localmesh, spec, {0});
    FAIL() << "No exception";
  } catch (const BoutException& e) {
    EXPECT_NE(std::string(e.what()).find(
                  "m: reading the rows of the ranks failed (first on rank 0, see its "
                  "log)"),
              std::string::npos)
        << e.what();
  }
}

// A source that does not tell the sizes of its arrays (empty shape, e.g.
// GridFromOptions) is read in full, with the same result
TEST_F(PetscMappingTest, read_local_csr_unknown_shape) {
  FakeMesh localmesh{3, 3, 3};
  auto* source = new RecordingSource;
  source->know_shape = false;
  localmesh.setGridDataSource(source);
  source->ints["m_rows"] = {0, 2, 2, 5, 6, 9, 12};
  source->ints["m_columns"] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
  source->reals["m_weights"] = {10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21};
  const bout::petsc::CSRSpec spec{"m", 6, "rows", 12, "columns"};

  const auto local = bout::petsc::readLocalCSR(&localmesh, spec, {5, 0, 1, 3, 7});
  EXPECT_EQ(local.ptr, (std::vector<int>{0, 3, 5, 5, 6, 6}));
  EXPECT_EQ(local.cols, (std::vector<int>{9, 10, 11, 0, 1, 5}));
  EXPECT_EQ(local.weights, (std::vector<BoutReal>{19, 20, 21, 10, 11, 15}));
  EXPECT_TRUE(source->ranges.empty());
  EXPECT_EQ(source->full, (std::vector<std::string>{"m_rows", "m_columns", "m_weights"}));

  // Missing array: an error, not "unknown"
  EXPECT_THROW(
      bout::petsc::readLocalCSR(&localmesh, {"missing", 6, "rows", 12, "c"}, {0}),
      BoutException);
}

TEST_F(PetscMappingTest, read_local_values_ranges) {
  FakeMesh localmesh{3, 3, 3};
  auto* source = new RecordingSource;
  localmesh.setGridDataSource(source);
  source->reals["w"] = {0, 1, 2, 3, 4, 5, 6, 7};

  // Values next to each other are read together; indices outside the array give 0
  const auto values = bout::petsc::readLocalValues(&localmesh, "w", {3, 4, 5, 1, 9, -2});
  EXPECT_EQ(values, (std::vector<BoutReal>{3, 4, 5, 1, 0, 0}));
  EXPECT_EQ(source->ranges, (Ranges{{"w", 3, 3}, {"w", 1, 1}}));
}

using PetscOperatorTest = FakeMeshFixture;

TEST_F(PetscOperatorTest, identity) {
  Field3D cell_number{-1.0};
  const Field3D forward_cell_number{-1.0};
  const Field3D backward_cell_number{-1.0};

  // Three cells active
  cell_number(1, 1, 0) = 0;
  cell_number(1, 2, 0) = 1;
  cell_number(1, 2, 1) = 2;

  auto mapping = std::make_shared<const PetscCellMapping>(
      cell_number, forward_cell_number, backward_cell_number, 3);
  ASSERT_EQ(3, mapping->localSize());

  const auto rows = Array<int>::fromValues({0, 1, 2, 3});
  const auto cols = Array<int>::fromValues({0, 1, 2});
  const auto weights = Array<BoutReal>::fromValues({1.0, 1.0, 1.0});

  const PetscCellOperator identity(mapping, mapping, rows, cols, weights);

  Field3D value{0.0};
  value(1, 1, 0) = 10;
  value(1, 2, 0) = 21;
  value(1, 2, 1) = 32;
  value.splitParallelSlices();
  value.yup() = -1.0;
  value.ydown() = -1.0;

  const Field3D result = identity(value);

  EXPECT_EQ(10, result(1, 1, 0));
  EXPECT_EQ(21, result(1, 2, 0));
  EXPECT_EQ(32, result(1, 2, 1));
}

TEST_F(PetscOperatorTest, identity_yupdown) {
  Field3D cell_number{-1.0};
  Field3D forward_cell_number{-1.0};
  Field3D backward_cell_number{-1.0};

  // Three cells active
  cell_number(1, 1, 0) = 0;
  cell_number(1, 2, 0) = 1;
  cell_number(1, 2, 1) = 2;

  forward_cell_number(1, 2, 0) = 3;
  backward_cell_number(1, 1, 2) = 4;

  auto mapping = std::make_shared<const PetscCellMapping>(
      cell_number, forward_cell_number, backward_cell_number, 5);
  ASSERT_EQ(5, mapping->localSize());

  const auto rows = Array<int>::fromValues({0, 1, 2, 3});
  const auto cols = Array<int>::fromValues({0, 1, 2});
  const auto weights = Array<BoutReal>::fromValues({1.0, 1.0, 1.0});

  const PetscCellOperator identity(mapping, mapping, rows, cols, weights);

  Field3D value{0.0};
  value(1, 1, 0) = 10;
  value(1, 2, 0) = 21;
  value(1, 2, 1) = 32;
  value.splitParallelSlices();
  value.yup() = -1.0;
  value.ydown() = -1.0;

  const Field3D result = identity(value);

  EXPECT_EQ(10, result(1, 1, 0));
  EXPECT_EQ(21, result(1, 2, 0));
  EXPECT_EQ(32, result(1, 2, 1));
}

// Cells outside the mapping (guards, wall nodes, ...) of a PETSc operator
// result must be defined (zero), not whatever memory the Array store reuses
TEST_F(PetscOperatorTest, unmapped_cells_zero) {
  Field3D cell_number{-1.0};
  Field3D forward_cell_number{-1.0};
  Field3D backward_cell_number{-1.0};

  cell_number(1, 1, 0) = 0;
  cell_number(1, 2, 0) = 1;
  cell_number(1, 2, 1) = 2;
  forward_cell_number(1, 2, 0) = 3;
  backward_cell_number(1, 1, 2) = 4;

  auto mapping = std::make_shared<const PetscCellMapping>(
      cell_number, forward_cell_number, backward_cell_number, 5);

  const auto rows = Array<int>::fromValues({0, 1, 2, 3});
  const auto cols = Array<int>::fromValues({0, 1, 2});
  const auto weights = Array<BoutReal>::fromValues({1.0, 1.0, 1.0});

  const PetscCellOperator identity(mapping, mapping, rows, cols, weights);

  Field3D value{0.0};
  value(1, 1, 0) = 10;
  value(1, 2, 0) = 21;
  value(1, 2, 1) = 32;
  value.splitParallelSlices();
  value.yup() = -1.0;
  value.ydown() = -1.0;

  // Fill the Array store with poisoned blocks, so that an uninitialised
  // result would pick them up
  constexpr BoutReal poison = 777.0;
  {
    std::vector<Field3D> poisoned;
    for (int n = 0; n < 16; ++n) {
      poisoned.emplace_back(poison);
    }
  }

  const Field3D result = identity(value);
  ASSERT_TRUE(result.hasParallelSlices());

  for (const auto& i : result.getRegion("RGN_ALL")) {
    if (cell_number[i] >= 0) {
      EXPECT_EQ(value[i], result[i]) << "mapped cell " << i.ind;
    } else {
      EXPECT_EQ(0.0, result[i]) << "unmapped cell " << i.ind;
    }
    if (forward_cell_number[i] < 0) {
      EXPECT_EQ(0.0, result.yup()[i]) << "unmapped yup cell " << i.ind;
    } else {
      EXPECT_TRUE(std::isfinite(result.yup()[i]));
    }
    if (backward_cell_number[i] < 0) {
      EXPECT_EQ(0.0, result.ydown()[i]) << "unmapped ydown cell " << i.ind;
    } else {
      EXPECT_TRUE(std::isfinite(result.ydown()[i]));
    }
  }
}

namespace {
/// Number of inode groups PETSc uses in the local (diagonal) block of
/// an MPIAIJ matrix; 0 if the inode routines are switched off
PetscInt localInodeCount(Mat mat) {
  Mat diag{nullptr};
  Mat offdiag{nullptr};
  const PetscInt* colmap{nullptr};
  BOUT_DO_PETSC(MatMPIAIJGetSeqAIJ(mat, &diag, &offdiag, &colmap));
  PetscInt node_count{0};
  PetscInt* sizes{nullptr};
  PetscInt limit{0};
  BOUT_DO_PETSC(MatInodeGetInodeSizes(diag, &node_count, &sizes, &limit));
  return node_count;
}
} // namespace

// Operator matrices of unstructured meshes must not use the PETSc inode
// routines: the inode kernel is much slower than plain AIJ for these
// matrices. Structured meshes keep PETSc's default (bit-identical results).
TEST_F(PetscOperatorTest, no_inode_routines) {
  Field3D cell_number{-1.0};
  const Field3D forward_cell_number{-1.0};
  const Field3D backward_cell_number{-1.0};

  cell_number(1, 1, 0) = 0;
  cell_number(1, 2, 0) = 1;
  cell_number(1, 2, 1) = 2;
  cell_number(1, 3, 0) = 3;

  // Rows 0-2 have the same non-zero pattern, so PETSc would make an inode of them
  const auto rows = Array<int>::fromValues({0, 2, 4, 6, 7});
  const auto cols = Array<int>::fromValues({0, 1, 0, 1, 0, 1, 3});
  const auto weights = Array<BoutReal>::fromValues({1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0});

  // Structured mesh: inodes are used (the test matrix would use them)
  {
    auto mapping = std::make_shared<const PetscCellMapping>(
        cell_number, forward_cell_number, backward_cell_number, 4, false);
    const PetscCellOperator op(mapping, mapping, rows, cols, weights);
    EXPECT_GT(localInodeCount(op.raw()), 0);
  }

  auto mapping = std::make_shared<const PetscCellMapping>(
      cell_number, forward_cell_number, backward_cell_number, 4, true);
  const PetscCellOperator op(mapping, mapping, rows, cols, weights);
  EXPECT_EQ(0, localInodeCount(op.raw()));

  // Operators made from existing operators
  EXPECT_EQ(0, localInodeCount((op * op).raw()));
  EXPECT_EQ(0, localInodeCount(op.transpose().raw()));
}

namespace {
/// A grid for PetscOperators on the fixture mesh: two evolving cells, (1, 1, 0)
/// and (1, 2, 0), and one forward leg, from the first cell to the second. The
/// field line of the second cell has no interior forward leg. No backward legs
class PetscOperatorsGrid {
public:
  explicit PetscOperatorsGrid(bool unstructured) : source(new RecordingSource) {
    Field3D cell_number{-1.0};
    cell_number(1, 1, 0) = 0;
    cell_number(1, 2, 0) = 1;
    Field3D forward_leg_interior_number{-1.0};
    forward_leg_interior_number(1, 1, 0) = 0;
    source->fields["cell_number"] = cell_number;
    source->fields["forward_cell_number"] = Field3D{-1.0};
    source->fields["backward_cell_number"] = Field3D{-1.0};
    source->fields["forward_leg_interior_number"] = forward_leg_interior_number;
    source->fields["forward_leg_boundary_number"] = Field3D{-1.0};
    source->fields["backward_leg_interior_number"] = Field3D{-1.0};
    source->fields["backward_leg_boundary_number"] = Field3D{-1.0};
    source->scalars["total_cells"] = 2;
    source->scalars["n_forward_legs"] = 1;
    source->scalars["n_backward_legs"] = 0;
    source->ints["forward_rows"] = {0, 1};
    source->ints["forward_columns"] = {1};
    source->reals["forward_weights"] = {1.0};
    source->ints["backward_rows"] = {0};
    source->ints["backward_columns"] = {};
    source->reals["backward_weights"] = {};
    if (unstructured) {
      // No wall nodes
      Field3D wall_node{-1.0};
      BOUT_FOR_SERIAL(i, wall_node.getRegion("RGN_NOBNDRY")) { wall_node[i] = 0.0; }
      source->scalars["unstructured"] = 1;
      source->scalars["wall_layout"] = 1;
      source->fields["wall_node"] = wall_node;
    }
    auto* fake_mesh = static_cast<FakeMesh*>(bout::globals::mesh);
    fake_mesh->setGridDataSource(source);
    if (unstructured) {
      fake_mesh->createWallBoundaries();
    }
  }
  RecordingSource* source; ///< Owned by the mesh
};
} // namespace

// The checks of the forward_rows size depend on the mesh kind: on structured
// meshes rows beyond the end of the array are empty
TEST_F(PetscOperatorTest, forward_rows_size_structured) {
  const PetscOperatorsGrid grid(false);
  grid.source->ints["forward_rows"] = {0};
  const PetscOperators ops(bout::globals::mesh);
  EXPECT_NO_THROW(ops.forward());
}

TEST_F(PetscOperatorTest, forward_rows_size_unstructured) {
  const PetscOperatorsGrid grid(true);
  grid.source->ints["forward_rows"] = {0};
  const PetscOperators ops(bout::globals::mesh);
  EXPECT_THROW(ops.forward(), BoutException);
}

// Points whose field line has no interior forward leg: NaN on structured
// meshes (to be set by a boundary condition), zero on unstructured meshes
TEST_F(PetscOperatorTest, compute_yup_without_leg) {
  for (const bool unstructured : {false, true}) {
    const PetscOperatorsGrid grid(unstructured);
    const PetscOperators ops(bout::globals::mesh);
    Field3D f{0.0};
    f(1, 1, 0) = 3.0;
    f(1, 2, 0) = 5.0;
    f.splitParallelSlices();
    f.yup() = 0.0;
    f.ydown() = 0.0;

    const Field3D yup = ops.computeYup(f);
    EXPECT_EQ(5.0, yup(1, 2, 0)) << "unstructured " << unstructured;
    if (unstructured) {
      EXPECT_EQ(0.0, yup(1, 3, 0));
    } else {
      EXPECT_TRUE(std::isnan(yup(1, 3, 0))) << yup(1, 3, 0);
    }
  }
}

#endif // BOUT_HAS_PETSC
