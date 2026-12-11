// Refusals on unstructured meshes: loads the mesh and the FCI maps, then
// does one action that some meshes or options refuse. See
// test_fci_refusals_unstructured.py.

#include "bout/bout.hxx"
#include "bout/coordinates.hxx"
#include "bout/boutexception.hxx"
#include "bout/field3d.hxx"
#include "bout/field_factory.hxx"
#include "bout/fv_ops.hxx"
#include "bout/globals.hxx"
#include "bout/options.hxx"
#include "bout/output.hxx"
#include "bout/paralleltransform.hxx"

#include <string>

int main(int argc, char** argv) {
  BoutInitialise(argc, argv);
  {
    using bout::globals::mesh;
    const auto action =
        Options::root()["action"]
            .doc("none, integrate (integrateParallelSlices), dagp, upwind "
                 "or flows (Div_a_Grad_perp_FCI_unstructured without and with "
                 "upwinding, and with the flows)")
            .withDefault<std::string>("none");
    // Creates the parallel transform (FCI maps)
    mesh->getCoordinates();
    Field3D f = FieldFactory::get()->create3D("f", Options::getRoot(), mesh);
    mesh->communicate(f);

    if (action == "integrate") {
      mesh->getCoordinates()->getParallelTransform().integrateParallelSlices(f);
    } else if (action == "dagp" or action == "upwind") {
      const auto dagp = FV::Div_a_Grad_perp_FCI_unstructured::create(mesh, 1.0);
      const Field3D result = (*dagp)(f, f, action == "upwind");
    } else if (action == "flows") {
      const auto dagp = FV::Div_a_Grad_perp_FCI_unstructured::create(mesh, 1.0);
      Field3D flow_R;
      Field3D flow_Z;
      const Field3D result = (*dagp)(f, f, flow_R, flow_Z, false);
    } else if (action != "none") {
      throw BoutException("Unknown action '{}'", action);
    }
    output.write("action {} done\n", action);
  }
  BoutFinalise();
  return 0;
}
