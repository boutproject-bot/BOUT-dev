// The finite-volume parallel advection operators on field lines that end on
// targets, with given values beyond the targets. See
// test_fv_par_reconstruct_targets.py

#include "bout/bout.hxx"
#include "bout/coordinates.hxx"
#include "bout/field3d.hxx"
#include "bout/field_factory.hxx"
#include "bout/fv_ops.hxx"
#include "bout/globals.hxx"
#include "bout/options.hxx"
#include "bout/options_io.hxx"
#include "bout/region.hxx"
#include "bout/yboundary_regions.hxx"

#include <string>

namespace {
Field3D create(const std::string& name) {
  return FieldFactory::get()->create3D(name, Options::getRoot(), bout::globals::mesh);
}

/// The field `name` with the values of `name`_up and `name`_down one cell
/// beyond the upper and lower targets. On field-aligned meshes these are the
/// y guard cells, which the expression of `name` already fills. On FCI
/// meshes they are the parallel slices where the field line leaves the
/// domain.
Field3D withValuesBeyondTargets(const std::string& name) {
  auto* mesh = bout::globals::mesh;
  Field3D f = create(name);
  mesh->communicate(f);
  if (f.isFci()) {
    const Field3D beyond_up = create(name + "_up");
    const Field3D beyond_down = create(name + "_down");
    const auto& yboundary = mesh->getCoordinates()->getYBoundary();
    BOUT_FOR_SERIAL(i, f.getRegion("RGN_NOBNDRY")) {
      if (yboundary.contains<+1>(i)) {
        f.yup()[i.yp()] = beyond_up[i];
      }
      if (yboundary.contains<-1>(i)) {
        f.ydown()[i.ym()] = beyond_down[i];
      }
    }
  }
  return f;
}
} // namespace

int main(int argc, char** argv) {
  BoutInitialise(argc, argv);
  {
    const bool reconstruct =
        Options::root()["reconstruct"]
            .doc("On FCI meshes: fluxes from values reconstructed at the cell faces")
            .withDefault(true);

    const Field3D f = withValuesBeyondTargets("f");
    const Field3D v = withValuesBeyondTargets("v");
    const Field3D wave_speed = withValuesBeyondTargets("wave_speed");

    Options dump;
    Field3D flow_ylow;
    dump["f"] = f;
    dump["v"] = v;
    // The flux at the targets fixed to the mid-point values, and free
    dump["mod_fixflux"] =
        FV::Div_par_mod(f, v, wave_speed, flow_ylow, true, false, reconstruct);
    dump["mod"] = FV::Div_par_mod(f, v, wave_speed, flow_ylow, false, false, reconstruct);
    dump["fvv_fixflux"] = FV::Div_par_fvv(f, v, wave_speed, true, reconstruct);
    dump["fvv"] = FV::Div_par_fvv(f, v, wave_speed, false, reconstruct);
    bout::writeDefaultOutputFile(dump);
  }
  BoutFinalise();
  return 0;
}
