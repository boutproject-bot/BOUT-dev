// Parallel slices and Grad_par of a field read from the grid file, with the
// parallel transform chosen in the input (shifted or shiftedmap). Writes,
// for each cell, the values of its forward and backward slices (which are
// stored at y + 1 and y - 1) so that runs on different layouts of the same
// cells can be compared cell by cell. Where field lines end on targets, a
// parallel Dirichlet condition sets the slices; the number of target points
// in each kind of parallel boundary region, and the number the default y
// boundary iterator visits, are written too. With two y guard cells the
// slices two steps along the field are written as well. Also the
// finite-volume divergences along the field of f v and f v v.

#include "bout/bout.hxx"
#include "bout/boutcomm.hxx"
#include "bout/coordinates.hxx"
#include "bout/difops.hxx"
#include "bout/field3d.hxx"
#include "bout/fv_ops.hxx"
#include "bout/globals.hxx"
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

    bout::writeDefaultOutputFile(dump);
  }
  BoutFinalise();
  return 0;
}
