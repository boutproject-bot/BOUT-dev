// Parallel slices and Grad_par of a field read from the grid file, with the
// parallel transform chosen in the input (shifted or shiftedmap). Writes,
// for each cell, the values of its forward and backward slices (which are
// stored at y + 1 and y - 1) so that runs on different layouts of the same
// cells can be compared cell by cell. Where field lines end on targets, a
// parallel Dirichlet condition sets the slices; the number of target points
// in each kind of parallel boundary region, and the number the default y
// boundary iterator visits, are written too. With two y guard cells the
// slices two steps along the field are written as well. Also the
// finite-volume divergences along the field of f v and f v v, and, if the
// grid has a_test and g_test, the perpendicular diffusion Div(a Grad_perp g).

#include "bout/bout.hxx"
#include "bout/boutcomm.hxx"
#include "bout/coordinates.hxx"
#include "bout/difops.hxx"
#include "bout/field2d.hxx"
#include "bout/field3d.hxx"
#include "bout/fv_ops.hxx"
#include "bout/fv_ops_impl.hxx"
#include "bout/globals.hxx"
#include "bout/invert_laplace.hxx"
#include "bout/mesh.hxx"
#include "bout/options.hxx"
#include "bout/options_io.hxx"
#include "bout/yboundary_regions.hxx"

#include <cstdlib>
#include <fmt/format.h>
#include <iterator>
#include <mpi.h>

namespace {
int globalSum(int local) {
  int total = 0;
  MPI_Allreduce(&local, &total, 1, MPI_INT, MPI_SUM, BoutComm::get());
  return total;
}
} // namespace

int main(int argc, char** argv) {
  BoutInitialise(argc, argv);
  {
    Mesh* mesh = bout::globals::mesh;
    Field3D f{mesh};
    if (mesh->get(f, "f_test", 0.0, false) != 0) {
      throw BoutException("f_test not in the grid file");
    }
    mesh->communicate(f); // Also calculates the parallel slices
    // Value 0.3 at the targets (no effect where there are none)
    f.applyParallelBoundary("parallel_dirichlet_o3(0.3)");

    Field3D up{zeroFrom(f)};
    Field3D down{zeroFrom(f)};
    BOUT_FOR(i, f.getRegion("RGN_NOBNDRY")) {
      up[i] = f.yup()[i.yp()];
      down[i] = f.ydown()[i.ym()];
    }

    Options dump;
    dump["f_up"] = up;
    dump["f_down"] = down;
    dump["grad_par"] = Grad_par(f);

    // With two y guard cells: the slices two steps along the field
    Field3D up2{zeroFrom(f)};
    Field3D down2{zeroFrom(f)};
    if (mesh->ystart >= 2) {
      BOUT_FOR(i, f.getRegion("RGN_NOBNDRY")) {
        up2[i] = f.yup(1)[i.yp(2)];
        down2[i] = f.ydown(1)[i.ym(2)];
      }
    }
    dump["f_up2"] = up2;
    dump["f_down2"] = down2;

    // Finite-volume fluxes along the field with limited face values: the
    // field-aligned operators, and on the map their FCI form, which with two
    // y guard cells takes the faces from the slices two steps along
    Field3D v{0.4 + (0.3 * f)};
    Field3D sound{zeroFrom(f) + 1.5};
    mesh->communicate(v, sound);
    v.applyParallelBoundary("parallel_dirichlet_o2(0.7)");
    sound.applyParallelBoundary("parallel_neumann_o1");
    Field3D flow_ylow;
    Field3D fv_mod{zeroFrom(f)};
    Field3D fv_fvv{zeroFrom(f)};
    // The field-aligned operators need two y guard cells
    if (f.isFci() or mesh->ystart >= 2) {
      fv_mod = FV::Div_par_mod(f, v, sound, flow_ylow, true, false, f.isFci());
      fv_fvv = FV::Div_par_fvv(f, v, sound, true, f.isFci());
    }
    dump["fv_mod"] = fv_mod;
    dump["fv_fvv"] = fv_fvv;

    for (const auto type : {BoundaryParType::xin_fwd, BoundaryParType::xin_bwd,
                            BoundaryParType::xout_fwd, BoundaryParType::xout_bwd}) {
      int points = 0;
      for (const auto& region : mesh->getBoundariesPar(type)) {
        points += static_cast<int>(std::distance(region->begin(), region->end()));
      }
      dump[fmt::format("points_{}", toString(type))] = globalSum(points);
    }
    int ybndry_up = 0;
    int ybndry_down = 0;
    int ybndry_second = 0; // field lines that end after their first step
    f.getCoordinates()->getYBoundary().iter([&](const auto& point) {
      (point.dir() > 0 ? ybndry_up : ybndry_down) += 1;
      if (std::abs(point.offset()) == 2) {
        ybndry_second += 1;
      }
    });
    dump["ybndry_up"] = globalSum(ybndry_up);
    dump["ybndry_down"] = globalSum(ybndry_down);
    dump["ybndry_second"] = globalSum(ybndry_second);

    // Transport across the flux surfaces: Div(a Grad_perp g), with the
    // boundary conditions of the input ([a], [g]) in the x guard cells or,
    // on the map, in the radial boundary cells
    if (mesh->sourceHasVar("a_test")) {
      Field3D a{mesh};
      Field3D g{mesh};
      mesh->get(a, "a_test", 0.0, false);
      mesh->get(g, "g_test", 0.0, false);
      a.setBoundary("a");
      g.setBoundary("g");
      mesh->communicate(a, g);
      a.applyBoundary();
      g.applyBoundary();
      // Conduction along the field, without a flux through the targets
      Field3D flow_ylow;
      dump["conduction"] = Div_par_K_Grad_par_mod(a, g, flow_ylow, false);
      if (FV::Div_a_Grad_perp_FCI_shiftedmap::available(mesh)) {
        const auto dagp = FV::Div_a_Grad_perp_FCI::create(mesh, 1.0);
        Field3D flow_xlow;
        Field3D flow_zlow;
        dump["dagp"] = (*dagp)(a, g, flow_xlow, flow_zlow, false);
        dump["dagp_flow_xlow"] = flow_xlow;
        dump["dagp_upwind"] = (*dagp)(a, g, true);
        // The other scales of the bound on the correction for skewed faces
        using Scale = FV::Div_a_Grad_perp_FCI_shiftedmap::Scale;
        const auto& list = dynamic_cast<const FV::Div_a_Grad_perp_FCI_shiftedmap&>(*dagp);
        dump["dagp_logarithm"] = list(a, g, nullptr, false, Scale::logarithm);
        dump["dagp_signed"] = list(a, g, nullptr, false, Scale::signed_);
        dump["dagp_none"] = list(a, g, nullptr, false, Scale::none);
      } else {
        // The field-aligned form: without parallel slices the operator
        // transforms to field-aligned coordinates itself
        a.clearParallelSlices();
        g.clearParallelSlices();
        dump["dagp"] = FV::Div_a_Grad_perp(a, g);
      }
      dump["a_bc"] = a;
      dump["g_bc"] = g;
      // Cells that the time solver does not evolve
      const int not_evolved =
          mesh->hasRegion3D("RGN_WALL_NODES")
              ? static_cast<int>(mesh->getRegion3D("RGN_WALL_NODES").size())
              : 0;
      dump["not_evolved"] = globalSum(not_evolved);
    }

    // Inversion of the perpendicular Laplacian on a list of cells with a
    // coefficient for each face: D / C Div(C Grad_perp x) + A x = b
    if (mesh->sourceHasVar("lap_b")) {
      Field3D b{mesh};
      Field3D x0{mesh};
      Field2D coef_a{mesh};
      Field2D coef_c{mesh};
      Field2D coef_d{mesh};
      mesh->get(b, "lap_b", 0.0, false);
      mesh->get(x0, "lap_x0", 0.0, false);
      mesh->get(coef_a, "lap_a", 0.0, false);
      mesh->get(coef_c, "lap_c", 1.0, false);
      mesh->get(coef_d, "lap_d", 1.0, false);
      auto laplace = Laplacian::create(&Options::root()["laplace_test"]);
      laplace->setCoefA(coef_a);
      laplace->setCoefC(coef_c);
      laplace->setCoefD(coef_d);
      dump["laplace"] = laplace->solve(b, x0);
      // A second solve uses the stored factors
      dump["laplace_again"] = laplace->solve(2.0 * b, x0);
    }

    // E x B advection on a list of cells with a coefficient for each face
    if (mesh->sourceHasVar("exb_n")) {
      Field3D n{mesh};
      Field3D phi{mesh};
      mesh->get(n, "exb_n", 0.0, false);
      mesh->get(phi, "exb_phi", 0.0, false);
      // A potential with a value on the core boundary: the flows along its
      // edges in z do not vanish
      n.setBoundary("a");
      phi.setBoundary("p");
      mesh->communicate(n, phi);
      n.applyBoundary();
      phi.applyBoundary();
      const FV::ExBAdvectionShiftedMap exb{mesh, 1.0, 1.0};
      dump["exb"] = exb(n, phi, true);
      dump["exb_closed"] = exb(n, phi, false);
      // In other units: lengths in units of 2, fields in units of 4
      const FV::ExBAdvectionShiftedMap scaled{mesh, 2.0, 4.0};
      dump["exb_scaled"] = scaled(n, phi, true);
      if (mesh->sourceHasVar("xmap_inner_exb_poloidal")) {
        // With the flow from the potential at one z, and with n on the
        // faces from a slope limiter
        dump["exb_poloidal"] = exb(n, phi, true, true);
        dump["exb_second"] =
            exb(n, phi, false, true, [](FV::Stencil1D& cell) { FV::MC{}(cell); });
      }
    }

    bout::writeDefaultOutputFile(dump);
  }
  BoutFinalise();
  return 0;
}
