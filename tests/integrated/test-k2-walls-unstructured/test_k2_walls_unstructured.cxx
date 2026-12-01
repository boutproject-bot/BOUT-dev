// K2 parallel conduction on a grid with Dirichlet wall nodes inside the x
// range, on any processor split. See runtest.

#include "bout/bout.hxx"
#include "bout/boutexception.hxx"
#include "bout/difops.hxx"
#include "bout/field3d.hxx"
#include "bout/field_factory.hxx"
#include "bout/globals.hxx"
#include "bout/options.hxx"
#include "bout/options_io.hxx"
#include "bout/petsc_operators.hxx"

#include <string>

namespace {
/// The production entry point of the K2 conduction
Field3D k2Conduction(const Field3D& K, const Field3D& f, bool bndry_flux) {
  Field3D flow;
  return Div_par_K_Grad_par_mod(K, f, flow, bndry_flux,
                                bout::ConductionMethod::PetscOperatorK2);
}
} // namespace

int main(int argc, char** argv) {
  BoutInitialise(argc, argv);
  {
    using bout::globals::mesh;
    const auto par = PetscOperators::Cache::getParallel(mesh);
    if (not par->hasK2()) {
      throw BoutException("The grid has no K2 matrices");
    }

    // Variable conduction coefficient (Neumann at the parallel walls, as the
    // conduction models do)
    Field3D K = FieldFactory::get()->create3D("kappa", Options::getRoot(), mesh);
    mesh->communicate(K);
    K.applyParallelBoundary("parallel_neumann_o1");

    // Profile with Dirichlet values T_wall on the parallel walls. The wall
    // nodes keep the profile values (inputs of the interpolation)
    Field3D T = FieldFactory::get()->create3D("T", Options::getRoot(), mesh);
    Field3D T_wall = FieldFactory::get()->create3D("T_wall", Options::getRoot(), mesh);
    mesh->communicate(T, T_wall);
    for (const std::string label : {"FCI_forward", "FCI_backward"}) {
      T.applyParallelBoundary(label, "parallel_dirichlet_o2", &T_wall);
    }

    Options dump;
    dump["kappa"] = K;
    dump["T"] = T;
    for (const std::string name : {"cell_number", "wall_node"}) {
      Field3D value{mesh};
      mesh->get(value, name, -1.0, false);
      dump[name] = value;
    }
    dump["div_k2_bndry"] = k2Conduction(K, T, true);
    dump["div_k2_nobndry"] = k2Conduction(K, T, false);

    bout::writeDefaultOutputFile(dump);
  }
  BoutFinalise();
  return 0;
}
