#include "gtest/gtest.h"

#include "bout/build_defines.hxx"

#include "bout/boundary_factory.hxx"
#include "bout/boundary_op.hxx"
#include "bout/boundary_region.hxx"
#include "bout/boundary_standard.hxx"
#include "bout/boutexception.hxx"
#include "bout/field2d.hxx"
#include "bout/field3d.hxx"
#include "bout/options.hxx"
#if BOUT_HAS_PETSC
#include "bout/boutcomm.hxx"
#include "bout/petsc_operators.hxx"
#include "bout/petsc_preconditioner.hxx"
#endif

#include "fake_mesh_fixture.hxx"
#include "gmock/gmock.h"

#include <functional>
#include <memory>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

// The unit tests use the global mesh
using namespace bout::globals;

/// Unstructured mesh with Dirichlet wall nodes inside the x range
/// (wall_layout = 1): x = 1 inner wall, x = 2, 3 evolving nodes, x = 4 outer
/// wall, x = 0 and 5 padding; y = 1, 2 inside, nz = 1
class WallLayoutTest : public FakeMeshFixture_tmpl<6, 4, 1> {
public:
  WallLayoutTest() {
    Field3D wall_node{-1.0, mesh};
    Field3D cell_number{-1.0, mesh};
    int number = 0;
    for (int x = 2; x <= 3; ++x) {
      for (int y = 1; y <= 2; ++y) {
        wall_node(x, y, 0) = 0;
        cell_number(x, y, 0) = number++;
      }
    }
    for (int x : {1, 4}) {
      for (int y = 1; y <= 2; ++y) {
        wall_node(x, y, 0) = (x == 1) ? 1 : 2;
        cell_number(x, y, 0) = number++;
      }
    }
    grid["unstructured"] = 1;
    grid["wall_layout"] = 1;
    grid["wall_node"] = wall_node;
    grid["cell_number"] = cell_number;
    auto* fake_mesh = static_cast<FakeMesh*>(mesh);
    fake_mesh->setGridDataSource(new FakeGridDataSource(grid));
    fake_mesh->createBoundaries();
    mesh->createWallBoundaries();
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

  /// (x, y) of the cells visited by the legacy iteration with next()
  static std::set<std::pair<int, int>> visited(const std::string& label) {
    std::set<std::pair<int, int>> cells;
    auto* reg = region(label)->getLegacyPointer();
    for (reg->first(); !reg->isDone(); reg->next()) {
      EXPECT_TRUE(cells.emplace(reg->x, reg->y).second);
    }
    return cells;
  }

  static std::set<std::pair<int, int>> column(int x) { return {{x, 1}, {x, 2}}; }

  Options grid;
};

TEST_F(WallLayoutTest, Regions) {
  EXPECT_EQ(mesh->wallLayout(), 1);
  std::set<std::pair<int, int>> walls;
  for (const auto& i : mesh->getRegion3D("RGN_WALL_NODES")) {
    walls.emplace(i.x(), i.y());
  }
  std::set<std::pair<int, int>> expected = column(1);
  expected.merge(column(4));
  EXPECT_EQ(walls, expected);
  EXPECT_EQ(mesh->getRegion2D("RGN_WALL_NODES").size(), 4);

  std::set<std::pair<int, int>> evolving;
  for (const auto& i : mesh->getRegion3D("RGN_EVOLVING")) {
    evolving.emplace(i.x(), i.y());
  }
  expected = column(2);
  expected.merge(column(3));
  EXPECT_EQ(evolving, expected);
  EXPECT_EQ(mesh->getRegion2D("RGN_EVOLVING").size(), 4);
}

TEST_F(WallLayoutTest, BoundaryRegions) {
  for (const auto& [label, location, x] :
       {std::tuple{"wall_in", BNDRY_XIN, 1}, std::tuple{"wall_out", BNDRY_XOUT, 4}}) {
    const auto reg = region(label);
    EXPECT_EQ(reg->location, location);
    EXPECT_FALSE(reg->isX);
    EXPECT_FALSE(reg->isY);
    EXPECT_FALSE(reg->isParallel);
    auto* legacy = reg->getLegacyPointer();
    EXPECT_EQ(legacy->bx, 0);
    EXPECT_EQ(legacy->by, 0);
    EXPECT_EQ(legacy->width, 1);
    EXPECT_EQ(visited(label), column(x));
    // next1d visits the same cells
    std::set<std::pair<int, int>> cells;
    for (legacy->first(); !legacy->isDone(); legacy->next1d()) {
      cells.emplace(legacy->x, legacy->y);
    }
    EXPECT_EQ(cells, column(x));
  }
}

TEST_F(WallLayoutTest, DirichletNodeFromOptions) {
  auto* factory = BoundaryFactory::getInstance();
  Options::root()["f"]["bndry_xin"] = "dirichlet_node(2.5)";
  Options::root()["f"]["bndry_xout"] = "dirichlet_node(3.5)";
  Field3D f{1.0, mesh};
  for (const auto* label : {"wall_in", "wall_out"}) {
    const std::unique_ptr<BoundaryOp> op{
        dynamic_cast<BoundaryOp*>(factory->createFromOptions("f", region(label)))};
    ASSERT_NE(dynamic_cast<BoundaryDirichletNode*>(op.get()), nullptr);
    op->apply(f);
  }
  for (int y = 1; y <= 2; ++y) {
    EXPECT_DOUBLE_EQ(f(1, y, 0), 2.5);
    EXPECT_DOUBLE_EQ(f(4, y, 0), 3.5);
    EXPECT_DOUBLE_EQ(f(2, y, 0), 1.0);
    EXPECT_DOUBLE_EQ(f(3, y, 0), 1.0);
    EXPECT_DOUBLE_EQ(f(0, y, 0), 1.0); // padding: other regions
    EXPECT_DOUBLE_EQ(f(5, y, 0), 1.0);
  }

  // The time derivative of the wall nodes (next()) is zeroed
  *f.timeDeriv() = 1.0;
  const std::unique_ptr<BoundaryOp> op{
      dynamic_cast<BoundaryOp*>(factory->createFromOptions("f", region("wall_in")))};
  op->apply_ddt(f);
  for (int y = 1; y <= 2; ++y) {
    EXPECT_DOUBLE_EQ((*f.timeDeriv())(1, y, 0), 0.0);
    EXPECT_DOUBLE_EQ((*f.timeDeriv())(2, y, 0), 1.0);
    EXPECT_DOUBLE_EQ((*f.timeDeriv())(4, y, 0), 1.0);
  }
}

TEST_F(WallLayoutTest, OnlyDirichletNodeOnWallRegions) {
  auto* factory = BoundaryFactory::getInstance();
  Options::root()["f"]["bndry_all"] = "neumann";
  // Index neighbours are not geometric neighbours of the wall nodes
  EXPECT_THROW(factory->createFromOptions("f", region("wall_in")), BoutException);
  EXPECT_THROW(factory->createFromOptions("f", region("wall_out")), BoutException);
  // The x guard cells are padding: ordinary conditions are accepted there
  const std::unique_ptr<BoundaryOpBase> xin{
      factory->createFromOptions("f", region("core"))};
  EXPECT_NE(dynamic_cast<BoundaryNeumann*>(xin.get()), nullptr);
}

TEST_F(WallLayoutTest, ApplyBoundaryByNameKeepsWallNodes) {
  Field3D f{1.0, mesh};
  f(1, 1, 0) = 5.0;
  f(4, 2, 0) = 6.0;
  f.applyBoundary("neumann");
  EXPECT_DOUBLE_EQ(f(1, 1, 0), 5.0);
  EXPECT_DOUBLE_EQ(f(4, 2, 0), 6.0);
  f.applyBoundary("dirichlet_node(9.0)");
  EXPECT_DOUBLE_EQ(f(1, 1, 0), 9.0);
  EXPECT_DOUBLE_EQ(f(4, 2, 0), 9.0);
  EXPECT_DOUBLE_EQ(f(2, 1, 0), 1.0);
}

TEST_F(WallLayoutTest, SetBoundaryToCopiesWallNodes) {
  Field3D source{0.0, mesh};
  Field3D f{1.0, mesh};
  Field2D source_2d{0.0, mesh};
  Field2D f_2d{1.0, mesh};
  for (int x = 0; x < 6; ++x) {
    for (int y = 0; y < 4; ++y) {
      source(x, y, 0) = 10.0 * x + y;
      source_2d(x, y) = 10.0 * x + y;
    }
  }
  f.setBoundaryTo(source);
  f_2d.setBoundaryTo(source_2d);
  for (int y = 1; y <= 2; ++y) {
    for (int x : {1, 4}) {
      EXPECT_DOUBLE_EQ(f(x, y, 0), source(x, y, 0));
      EXPECT_DOUBLE_EQ(f_2d(x, y), source_2d(x, y));
    }
    // Evolving nodes are not boundary cells
    EXPECT_DOUBLE_EQ(f(2, y, 0), 1.0);
    EXPECT_DOUBLE_EQ(f_2d(3, y), 1.0);
  }
}

/// Unstructured grids without wall_layout = 1 are refused, with a message
/// that says how to fix the grid
TEST_F(WallLayoutTest, OtherLayoutsRefused) {
  for (const auto& [layout, found] :
       {std::pair{0, "found wall_layout = 0"}, std::pair{2, "found wall_layout = 2"}}) {
    grid["wall_layout"].force(layout);
    static_cast<FakeMesh*>(mesh)->setGridDataSource(new FakeGridDataSource(grid));
    for (const auto& call : {std::function<void()>([]() { mesh->wallLayout(); }),
                             std::function<void()>([]() { mesh->createWallBoundaries(); })}) {
      EXPECT_THAT(call, ::testing::ThrowsMessage<BoutException>(::testing::AllOf(
                            ::testing::HasSubstr(
                                "unstructured grids must have wall_layout = 1; "
                                "regenerate the grid with the current zoidberg"),
                            ::testing::HasSubstr(found))));
    }
  }
}

TEST_F(WallLayoutTest, MissingLayoutRefused) {
  Options without;
  without["unstructured"] = 1;
  without["wall_node"] = grid["wall_node"];
  without["cell_number"] = grid["cell_number"];
  static_cast<FakeMesh*>(mesh)->setGridDataSource(new FakeGridDataSource(without));
  EXPECT_THAT([]() { mesh->createWallBoundaries(); },
              ::testing::ThrowsMessage<BoutException>(::testing::AllOf(
                  ::testing::HasSubstr("unstructured grids must have wall_layout = 1"),
                  ::testing::HasSubstr("wall_layout is missing"))));
}

/// Structured meshes are unaffected: wall_layout is not read, and there are
/// no wall regions
TEST_F(WallLayoutTest, StructuredUnaffected) {
  for (const int unstructured : {0, -1}) {
    Options structured;
    if (unstructured == 0) {
      structured["unstructured"] = 0;
    }
    structured["wall_layout"] = 0;
    static_cast<FakeMesh*>(mesh)->setGridDataSource(new FakeGridDataSource(structured));
    EXPECT_FALSE(mesh->isUnstructured());
    EXPECT_EQ(mesh->wallLayout(), 0);
    EXPECT_NO_THROW(mesh->createWallBoundaries());
  }
}

TEST_F(WallLayoutTest, MissingWallNodeThrows) {
  Options without;
  without["unstructured"] = 1;
  without["wall_layout"] = 1;
  static_cast<FakeMesh*>(mesh)->setGridDataSource(new FakeGridDataSource(without));
  EXPECT_THROW(mesh->createWallBoundaries(), BoutException);
}

/// Grids without wall_placement are read as 0 (walls at the x ends); a
/// restart file must have the same value (absent = 0 on both sides)
TEST_F(WallLayoutTest, WallPlacement) {
  EXPECT_EQ(mesh->wallPlacement(), 0);
  Options restart;
  EXPECT_NO_THROW(mesh->checkRestartWallPlacement(restart));
  restart["wall_placement"] = 0;
  EXPECT_NO_THROW(mesh->checkRestartWallPlacement(restart));
  restart["wall_placement"].force(1);
  EXPECT_THAT([&]() { mesh->checkRestartWallPlacement(restart); },
              ::testing::ThrowsMessage<BoutException>(::testing::HasSubstr(
                  "The restart file has wall_placement = 1, the grid wall_placement "
                  "= 0")));
}

/// A structured mesh ignores a grid wall_placement: 0, nothing is read
TEST_F(WallLayoutTest, StructuredIgnoresPlacement) {
  Options structured;
  structured["unstructured"] = 0;
  structured["wall_placement"] = 1;
  static_cast<FakeMesh*>(mesh)->setGridDataSource(new FakeGridDataSource(structured));
  EXPECT_EQ(mesh->wallPlacement(), 0);
  Options restart;
  EXPECT_NO_THROW(mesh->checkRestartWallPlacement(restart));
}

TEST_F(WallLayoutTest, OtherPlacementRefused) {
  grid["wall_placement"] = 2;
  static_cast<FakeMesh*>(mesh)->setGridDataSource(new FakeGridDataSource(grid));
  EXPECT_THAT([]() { mesh->wallPlacement(); },
              ::testing::ThrowsMessage<BoutException>(
                  ::testing::HasSubstr("found wall_placement = 2")));
}

/// Unstructured mesh with the wall nodes spread along x (wall_placement =
/// 1): x = 1 evolving, x = 2 outer wall, x = 3 evolving, x = 4 inner wall,
/// x = 5 evolving, x = 0 and 6 padding; y = 1, 2 inside, nz = 1. The outer
/// wall is before the inner wall in x, so that a mapping ordering the walls
/// by x instead of by kind fails. Cell numbers: the evolving cells in x
/// order, then the inner and the outer wall cells
class WallPlacementTest : public FakeMeshFixture_tmpl<7, 4, 1> {
public:
  WallPlacementTest() {
    Field3D wall_node{-1.0, mesh};
    Field3D cell_number{-1.0, mesh};
    int number = 0;
    for (int x : {1, 3, 5, 4, 2}) {
      for (int y = 1; y <= 2; ++y) {
        wall_node(x, y, 0) = (x == 4) ? 1 : (x == 2) ? 2 : 0;
        cell_number(x, y, 0) = number++;
      }
    }
    grid["unstructured"] = 1;
    grid["wall_layout"] = 1;
    grid["wall_placement"] = 1;
    grid["wall_node"] = wall_node;
    grid["cell_number"] = cell_number;
    auto* fake_mesh = static_cast<FakeMesh*>(mesh);
    fake_mesh->setGridDataSource(new FakeGridDataSource(grid));
    fake_mesh->createBoundaries();
    mesh->createWallBoundaries();
  }

  static std::set<std::pair<int, int>> column(int x) { return {{x, 1}, {x, 2}}; }

  /// (x, y) of the cells in a region
  static std::set<std::pair<int, int>> cells(const std::string& name) {
    std::set<std::pair<int, int>> result;
    for (const auto& i : mesh->getRegion3D(name)) {
      result.emplace(i.x(), i.y());
    }
    return result;
  }

  Options grid;
};

TEST_F(WallPlacementTest, Regions) {
  EXPECT_EQ(mesh->wallPlacement(), 1);
  std::set<std::pair<int, int>> expected = column(2);
  expected.merge(column(4));
  EXPECT_EQ(cells("RGN_WALL_NODES"), expected);
  expected = column(1);
  expected.merge(column(3));
  expected.merge(column(5));
  EXPECT_EQ(cells("RGN_EVOLVING"), expected);
  EXPECT_EQ(mesh->getRegion2D("RGN_EVOLVING").size(), 6);
}

TEST_F(WallPlacementTest, DirichletNode) {
  Field3D f{1.0, mesh};
  f.applyBoundary("dirichlet_node(9.0)");
  for (const auto& reg : mesh->getBoundaries()) {
    if (reg->label == "wall_in" or reg->label == "wall_out") {
      std::set<std::pair<int, int>> visited;
      auto* legacy = reg->getLegacyPointer();
      for (legacy->first(); !legacy->isDone(); legacy->next()) {
        visited.emplace(legacy->x, legacy->y);
      }
      EXPECT_EQ(visited, column(reg->label == "wall_in" ? 4 : 2));
    }
  }
  for (int y = 1; y <= 2; ++y) {
    for (int x : {2, 4}) {
      EXPECT_DOUBLE_EQ(f(x, y, 0), 9.0);
    }
    for (int x : {1, 3, 5}) {
      EXPECT_DOUBLE_EQ(f(x, y, 0), 1.0);
    }
  }
}

/// A restart file without wall_placement (written before it was saved)
/// counts as 0 and is refused on a grid with wall_placement = 1; the
/// message says that the file has none. One with wall_placement = 0 is
/// refused with the values of both
TEST_F(WallPlacementTest, RestartCheck) {
  Options restart;
  EXPECT_THAT([&]() { mesh->checkRestartWallPlacement(restart); },
              ::testing::ThrowsMessage<BoutException>(::testing::AllOf(
                  ::testing::HasSubstr("The restart file has no wall_placement"),
                  ::testing::HasSubstr("the grid wall_placement = 1"))));
  restart["wall_placement"] = 0;
  EXPECT_THAT([&]() { mesh->checkRestartWallPlacement(restart); },
              ::testing::ThrowsMessage<BoutException>(::testing::HasSubstr(
                  "The restart file has wall_placement = 0, the grid wall_placement "
                  "= 1")));
  restart["wall_placement"].force(1);
  EXPECT_NO_THROW(mesh->checkRestartWallPlacement(restart));
}

#if BOUT_HAS_PETSC
/// The local PETSc rows are the evolving cells in x order, then the inner
/// and the outer wall cells, wherever the walls are in x (here the inner
/// wall is at x = 4, after the outer wall at x = 2)
TEST_F(WallPlacementTest, PetscCellMapping) {
  Field3D cell_number{mesh};
  mesh->get(cell_number, "cell_number", -1.0, false);
  const Field3D no_cells{-1.0, mesh};
  const PetscCellMapping mapping(cell_number, no_cells, no_cells, 10);
  EXPECT_EQ(mapping.localSize(), 10);

  std::vector<std::tuple<int, int, int>> interior;
  mapping.mapOwnedInteriorCells([&](PetscInt row, const Ind3D& i, int stored) {
    EXPECT_EQ(row, static_cast<PetscInt>(interior.size()));
    interior.emplace_back(i.x(), i.y(), stored);
  });
  const std::vector<std::tuple<int, int, int>> expected_interior{
      {1, 1, 0}, {1, 2, 1}, {3, 1, 2}, {3, 2, 3}, {5, 1, 4}, {5, 2, 5}};
  EXPECT_EQ(interior, expected_interior);

  std::vector<std::pair<int, int>> field;
  mapping.mapLocalField([&](PetscInt row, const Ind3D& i) {
    EXPECT_EQ(row, static_cast<PetscInt>(field.size()));
    field.emplace_back(i.x(), i.y());
  });
  const std::vector<std::pair<int, int>> expected_field{
      {1, 1}, {1, 2}, {3, 1}, {3, 2}, {5, 1}, {5, 2}, {4, 1}, {4, 2}, {2, 1}, {2, 2}};
  EXPECT_EQ(field, expected_field);

  const std::vector<int> expected_stored{0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
  EXPECT_EQ(mapping.localStoredIndices(), expected_stored);
}
#endif

#if BOUT_HAS_PETSC
TEST_F(WallLayoutTest, JacobianColouringNeedsOperators) {
  // The colouring pattern comes from the operators stored in the grid file,
  // which this grid does not have
  PetscPreconditioner preconditioner;
  Field3D index{0.0, mesh};
  Options options;
  EXPECT_THROW(
      preconditioner.createJacobianPattern(index, options, 1, 0, 1, BoutComm::get()),
      BoutException);
}
#endif

#if BOUT_HAS_PETSC
/// PETSc cell mapping: the wall nodes inside the x range are the inner and
/// outer X-boundary cells, not evolving cells, so the local rows are the
/// evolving cells, then the inner walls, then the outer walls
TEST_F(WallLayoutTest, PetscCellMappingSplitsWallNodes) {
  Field3D cell_number{mesh};
  mesh->get(cell_number, "cell_number", -1.0, false);
  const Field3D no_cells{-1.0, mesh};
  const PetscCellMapping mapping(cell_number, no_cells, no_cells, 8);
  EXPECT_EQ(mapping.localSize(), 8);

  std::vector<std::tuple<int, int, int>> interior;
  mapping.mapOwnedInteriorCells([&](PetscInt row, const Ind3D& i, int stored) {
    EXPECT_EQ(row, static_cast<PetscInt>(interior.size()));
    interior.emplace_back(i.x(), i.y(), stored);
  });
  const std::vector<std::tuple<int, int, int>> expected_interior{
      {2, 1, 0}, {2, 2, 1}, {3, 1, 2}, {3, 2, 3}};
  EXPECT_EQ(interior, expected_interior);

  std::vector<std::pair<int, int>> field;
  mapping.mapLocalField([&](PetscInt row, const Ind3D& i) {
    EXPECT_EQ(row, static_cast<PetscInt>(field.size()));
    field.emplace_back(i.x(), i.y());
  });
  const std::vector<std::pair<int, int>> expected_field{
      {2, 1}, {2, 2}, {3, 1}, {3, 2}, {1, 1}, {1, 2}, {4, 1}, {4, 2}};
  EXPECT_EQ(field, expected_field);

  const std::vector<int> expected_stored{0, 1, 2, 3, 4, 5, 6, 7};
  EXPECT_EQ(mapping.localStoredIndices(), expected_stored);

  // Without wall_node the wall nodes are evolving cells
  EXPECT_EQ(PetscCellMapping::create_region(cell_number).size(), 8);
  EXPECT_EQ(PetscCellMapping::create_region_xin(cell_number).size(), 0);
}
#endif

/// wall_node must be the same at every z (nz = 2 here)
class WallLayoutZTest : public FakeMeshFixture_tmpl<6, 4, 2> {
public:
  /// Walls at x = 1 (inner) and x = 4 (outer), at every z
  static Field3D wallNode() {
    Field3D wall_node{0.0, mesh};
    for (int y = 1; y <= 2; ++y) {
      for (int z = 0; z < 2; ++z) {
        wall_node(1, y, z) = 1;
        wall_node(4, y, z) = 2;
      }
    }
    return wall_node;
  }
  static void setGrid(const Field3D& wall_node) {
    Options grid;
    grid["unstructured"] = 1;
    grid["wall_layout"] = 1;
    grid["wall_node"] = wall_node;
    static_cast<FakeMesh*>(mesh)->setGridDataSource(new FakeGridDataSource(grid));
    static_cast<FakeMesh*>(mesh)->createBoundaries();
  }
};

TEST_F(WallLayoutZTest, UniformInZ) {
  setGrid(wallNode());
  mesh->createWallBoundaries();
  EXPECT_EQ(mesh->getRegion3D("RGN_WALL_NODES").size(), 8);
  EXPECT_EQ(mesh->getRegion2D("RGN_WALL_NODES").size(), 4);
}

TEST_F(WallLayoutZTest, VaryingInZThrows) {
  Field3D wall_node = wallNode();
  wall_node(1, 2, 1) = 0;
  setGrid(wall_node);
  EXPECT_THROW(mesh->createWallBoundaries(), BoutException);
}
