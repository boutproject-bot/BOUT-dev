#include "bout/build_defines.hxx"

#if BOUT_HAS_PETSC

#include "gtest/gtest.h"

#include "bout/array.hxx"
#include "bout/bout_types.hxx"
#include "bout/output.hxx"
#include "bout/output_bout_types.hxx"
#include "bout/petsc_operators.hxx"
#include "bout/region.hxx"

#include "fake_mesh_fixture.hxx"
#include "test_extras.hxx"

#include <cmath>
#include <memory>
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
  output.write("Expecting {} == {}\n", expected_ind, *rgn.begin());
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

#endif // BOUT_HAS_PETSC
