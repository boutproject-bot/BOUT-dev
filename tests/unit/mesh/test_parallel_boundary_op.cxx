#include "gtest/gtest.h"

#include "bout/boundary_region_iter.hxx"
#include "bout/field3d.hxx"
#include "bout/parallel_boundary_op.hxx"
#include "bout/sys/expressionparser.hxx"

#include "fake_mesh_fixture.hxx"

#include <memory>
#include <tuple>

// The unit tests use the global mesh
using namespace bout::globals;
using bout::boundary::BoundaryRegionFCI;

TEST(ParallelBoundaryOpIsNumberTest, IsNumber) {
  EXPECT_TRUE(bout::utils::isNumber("10"));
  EXPECT_TRUE(bout::utils::isNumber(" 1.5e3 "));
  EXPECT_TRUE(bout::utils::isNumber("-2"));
  // stringToReal would read 10 from these
  EXPECT_FALSE(bout::utils::isNumber("10 * y"));
  EXPECT_FALSE(bout::utils::isNumber("10y"));
  EXPECT_FALSE(bout::utils::isNumber("y"));
  EXPECT_FALSE(bout::utils::isNumber(""));
}

/// Two parallel boundary regions with the same label (as FCI_forward for
/// the inner and the outer boundary), one point each, in different cells
/// (xstart = 1, xend = 3)
class ParallelBoundaryOpTest : public FakeMeshFixture_tmpl<5, 5, 7> {
public:
  ParallelBoundaryOpTest() {
    for (const auto& [location, type, ix] :
         {std::tuple{BNDRY_PAR_FWD_XIN, BoundaryParType::xin_fwd, mesh->xstart},
          std::tuple{BNDRY_PAR_FWD_XOUT, BoundaryParType::xout_fwd, mesh->xend}}) {
      auto region =
          std::make_shared<BoundaryRegionFCI>("FCI_forward", location, +1, mesh);
      region->add_point(ix, iy, 0, ix, iy + 0.5, 0, 0.5, 1, +1);
      mesh->addBoundaryPar(region, type);
    }
  }

  /// Field with zero parallel slices
  static Field3D makeField() {
    Field3D f{0.0, mesh};
    f.splitParallelSlices();
    f.yup() = 0.0;
    f.ydown() = 0.0;
    return f;
  }

  /// y index of the boundary points
  static constexpr int iy = 2;
};

TEST_F(ParallelBoundaryOpTest, ApplyToEveryRegionWithLabel) {
  Field3D f = makeField();
  f.applyParallelBoundary("FCI_forward", "parallel_dirichlet_o1(3.0)");

  EXPECT_DOUBLE_EQ(f.yup()(mesh->xstart, iy + 1, 0), 3.0);
  EXPECT_DOUBLE_EQ(f.yup()(mesh->xend, iy + 1, 0), 3.0);
}

TEST_F(ParallelBoundaryOpTest, ApplyFieldToEveryRegionWithLabel) {
  Field3D f = makeField();
  Field3D value{4.0, mesh};
  f.applyParallelBoundary("FCI_forward", "parallel_dirichlet_o1", &value);

  EXPECT_DOUBLE_EQ(f.yup()(mesh->xstart, iy + 1, 0), 4.0);
  EXPECT_DOUBLE_EQ(f.yup()(mesh->xend, iy + 1, 0), 4.0);
}

TEST_F(ParallelBoundaryOpTest, ExpressionStartingWithNumber) {
  // "10 * y" is an expression, not the constant 10
  Field3D f = makeField();
  f.applyParallelBoundary("FCI_forward", "parallel_dirichlet_o1(10 * y)");
  Field3D g = makeField();
  g.applyParallelBoundary("FCI_forward", "parallel_dirichlet_o1(y)");

  for (const int ix : {mesh->xstart, mesh->xend}) {
    EXPECT_NE(g.yup()(ix, iy + 1, 0), 0.0);
    EXPECT_NE(f.yup()(ix, iy + 1, 0), 10.0);
    EXPECT_DOUBLE_EQ(f.yup()(ix, iy + 1, 0), 10 * g.yup()(ix, iy + 1, 0));
  }

  // Parsed as an expression: an unknown name in it is an error
  Field3D h = makeField();
  EXPECT_THROW(h.applyParallelBoundary("FCI_forward",
                                       "parallel_dirichlet_o1(10 * not_a_variable)"),
               ParseException);
}
