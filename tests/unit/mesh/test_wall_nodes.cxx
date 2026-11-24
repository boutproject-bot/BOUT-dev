#include "gtest/gtest.h"

#include "bout/boundary_factory.hxx"
#include "bout/boundary_op.hxx"
#include "bout/boundary_region.hxx"
#include "bout/boundary_standard.hxx"
#include "bout/boutcomm.hxx"
#include "bout/boutexception.hxx"
#include "bout/build_defines.hxx"
#include "bout/field3d.hxx"
#include "bout/options.hxx"
#include "bout/petsc_preconditioner.hxx"

#include "fake_mesh_fixture.hxx"

#include <memory>
#include <string>

// The unit tests use the global mesh
using namespace bout::globals;

/// Unstructured mesh (unstructured = 1, nz = 1) with one Dirichlet wall node
/// (cell_number >= 0) and one padding cell (cell_number = -1) in each x guard
/// column: inner guard x = 0: wall node at y = 1, padding at y = 2; outer
/// guard x = 4: padding at y = 1, wall node at y = 2
class WallNodesTest : public FakeMeshFixture_tmpl<5, 4, 1> {
public:
  WallNodesTest() {
    Field3D cell_number{-1.0, mesh};
    int number = 0;
    for (const auto& i : cell_number.getRegion("RGN_NOBNDRY")) {
      cell_number[i] = number++;
    }
    cell_number(0, 1, 0) = number++;
    cell_number(4, 2, 0) = number++;

    Options grid;
    grid["unstructured"] = 1;
    grid["cell_number"] = cell_number;
    auto* fake_mesh = static_cast<FakeMesh*>(mesh);
    fake_mesh->setGridDataSource(new FakeGridDataSource(grid));
    fake_mesh->createBoundaries();
  }

  /// The mesh boundary region with this label
  static std::shared_ptr<BoundaryRegionBase> region(const std::string& label) {
    for (const auto& reg : mesh->getBoundaries()) {
      if (reg->label == label) {
        return reg;
      }
    }
    throw BoutException("No boundary region {:s}", label);
  }
};

TEST_F(WallNodesTest, DirichletNodeSetsBoundaryCells) {
  Field3D f{1.0, mesh};
  const std::unique_ptr<BoundaryOp> op{dynamic_cast<BoundaryOp*>(
      BoundaryFactory::getInstance()->create("dirichlet_node(2.5)", region("core")))};
  ASSERT_NE(op, nullptr);
  op->apply(f);

  // The wall node gets the value itself (not half way to the interior)
  EXPECT_DOUBLE_EQ(f(0, 1, 0), 2.5);
  // dirichlet_node sets every boundary cell, including padding cells (not
  // used by the operators)
  EXPECT_DOUBLE_EQ(f(0, 2, 0), 2.5);
  // Interior and the outer guard cells are unchanged
  EXPECT_DOUBLE_EQ(f(1, 1, 0), 1.0);
  EXPECT_DOUBLE_EQ(f(1, 2, 0), 1.0);
  EXPECT_DOUBLE_EQ(f(4, 1, 0), 1.0);
  EXPECT_DOUBLE_EQ(f(4, 2, 0), 1.0);
}

TEST_F(WallNodesTest, OnlyDirichletNodeFromOptionsOnWallNodes) {
  auto* factory = BoundaryFactory::getInstance();
  Options::root()["f"]["bndry_xin"] = "neumann";
  Options::root()["f"]["bndry_xout"] = "dirichlet_node(1.0)";
  Options::root()["f"]["bndry_yup"] = "neumann";

  // Index neighbours are not geometric neighbours of the wall nodes
  EXPECT_THROW(factory->createFromOptions("f", region("core")), BoutException);

  // dirichlet_node on the x regions, and ordinary conditions on the y
  // regions are accepted
  const std::unique_ptr<BoundaryOpBase> xout{
      factory->createFromOptions("f", region("sol"))};
  EXPECT_NE(dynamic_cast<BoundaryDirichletNode*>(xout.get()), nullptr);
  const std::unique_ptr<BoundaryOpBase> yup{
      factory->createFromOptions("f", region("upper_target"))};
  EXPECT_NE(yup, nullptr);
}

TEST_F(WallNodesTest, OrdinaryConditionWithoutWallNodes) {
  // Only the outer x guard column has a wall node; grids without walls
  // keep ordinary x conditions
  Field3D cell_number{-1.0, mesh};
  cell_number(4, 2, 0) = 0.0;
  Options grid;
  grid["unstructured"] = 1;
  grid["cell_number"] = cell_number;
  static_cast<FakeMesh*>(mesh)->setGridDataSource(new FakeGridDataSource(grid));

  auto* factory = BoundaryFactory::getInstance();
  Options::root()["f"]["bndry_all"] = "neumann";
  const std::unique_ptr<BoundaryOpBase> xin{
      factory->createFromOptions("f", region("core"))};
  EXPECT_NE(dynamic_cast<BoundaryNeumann*>(xin.get()), nullptr);
  EXPECT_THROW(factory->createFromOptions("f", region("sol")), BoutException);
}

TEST_F(WallNodesTest, ApplyBoundaryByNameKeepsWallNodes) {
  Field3D f{1.0, mesh};
  f(1, 2, 0) = 2.0;
  f(3, 1, 0) = 3.0;
  f(0, 1, 0) = 5.0; // wall node
  f(0, 2, 0) = 7.0; // padding
  f(4, 1, 0) = 8.0; // padding
  f(4, 2, 0) = 6.0; // wall node

  f.applyBoundary("neumann");
  EXPECT_DOUBLE_EQ(f(0, 1, 0), 5.0);
  EXPECT_DOUBLE_EQ(f(4, 2, 0), 6.0);
  // The padding cells are set by the condition
  EXPECT_DOUBLE_EQ(f(0, 2, 0), 2.0);
  EXPECT_DOUBLE_EQ(f(4, 1, 0), 3.0);

  // Also for a single region
  f(0, 2, 0) = 7.0;
  f.applyBoundary("core", "neumann");
  EXPECT_DOUBLE_EQ(f(0, 1, 0), 5.0);
  EXPECT_DOUBLE_EQ(f(0, 2, 0), 2.0);

  // dirichlet_node sets the wall nodes
  f.applyBoundary("dirichlet_node(9.0)");
  EXPECT_DOUBLE_EQ(f(0, 1, 0), 9.0);
  EXPECT_DOUBLE_EQ(f(4, 2, 0), 9.0);
}

#if BOUT_HAS_PETSC
TEST_F(WallNodesTest, JacobianColouringThrows) {
  // The colouring pattern is a structured index-space stencil
  PetscPreconditioner preconditioner;
  Field3D index{0.0, mesh};
  Options options;
  EXPECT_THROW(
      preconditioner.createJacobianPattern(index, options, 1, 0, 1, BoutComm::get()),
      BoutException);
}
#endif
