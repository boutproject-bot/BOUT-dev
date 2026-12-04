// Support operators on an unstructured grid with parallel (y) walls:
// cell volume and boundary fluxes. See test_petsc_operators_unstructured.py.

#include "bout/boundary_factory.hxx"
#include "bout/boundary_region_iter.hxx"
#include "bout/bout.hxx"
#include "bout/boutcomm.hxx"
#include "bout/boutexception.hxx"
#include "bout/coordinates.hxx"
#include "bout/difops.hxx"
#include "bout/field3d.hxx"
#include "bout/field_factory.hxx"
#include "bout/fv_ops.hxx"
#include "bout/globals.hxx"
#include "bout/options.hxx"
#include "bout/options_io.hxx"
#include "bout/output.hxx"
#include "bout/parallel_boundary_op.hxx"
#include "bout/petsc_operators.hxx"

#include <cstdio>
#include <memory>
#include <string>

int main(int argc, char** argv) {
  BoutInitialise(argc, argv);

  {
    using bout::globals::mesh;
    // Optional length normalisation of the metric, as Hermes-3 does on FCI
    // grids (g_ij / L^2, J / L^3): the operators must then use the
    // normalised lengths, also the K2 matrices whose weights were computed
    // from the (unnormalised) metric in the grid file
    const BoutReal length_normalisation =
        Options::root()["length_normalisation"].withDefault(1.0);
    if (length_normalisation != 1.0) {
      MetricNormaliser norm;
      norm.g = length_normalisation * length_normalisation;
      norm.J = length_normalisation * length_normalisation * length_normalisation;
      mesh->getCoordinates()->normaliseMetric(norm);
    }
    if (Options::root()["dagp"]
            .doc("Only create the unstructured Div_a_Grad_perp (reads the dagp_us_* "
                 "arrays and checks them)")
            .withDefault(false)) {
      FV::Div_a_Grad_perp_FCI_unstructured::create(mesh, 1.0);
      output.write("dagp operator created\n");
      BoutFinalise();
      return 0;
    }
    if (Options::root()["report_inodes"]
            .doc("Print how many inode groups PETSc uses in the local block of each "
                 "operator matrix, then stop")
            .withDefault(false)) {
      {
        const auto par = PetscOperators::Cache::getParallel(mesh);
        // Triggers creation of the K2 operators too
        Field3D K{1.0, mesh};
        mesh->communicate(K);
        K.applyParallelBoundary("parallel_neumann_o1");
        Field3D g{1.0, mesh};
        mesh->communicate(g);
        g.applyParallelBoundary("parallel_neumann_o1");
        const bool with_k2 = Options::root()["k2"].withDefault(true);
        if (with_k2) {
          par->Div_par_K_Grad_par_k2(K, g, true);
      }
      const auto report = [&](const std::string& name, Mat mat) {
        Mat diag{nullptr};
        Mat offdiag{nullptr};
        const PetscInt* colmap{nullptr};
        BOUT_DO_PETSC(MatMPIAIJGetSeqAIJ(mat, &diag, &offdiag, &colmap));
        PetscInt node_count{0};
        PetscInt* sizes{nullptr};
        PetscInt limit{0};
        BOUT_DO_PETSC(MatInodeGetInodeSizes(diag, &node_count, &sizes, &limit));
        // Every rank reports (output only writes on rank 0)
        std::printf("INODES rank %d %s %d\n", BoutComm::rank(), name.c_str(),
                    static_cast<int>(node_count));
        std::fflush(stdout);
      };
      report("Grad_par", par->Grad_par.raw());
      report("Div_par", par->Div_par.raw());
      report("Div_par_Grad_par", par->Div_par_Grad_par.raw());
      report("Grad_minus", par->Grad_minus.raw());
      report("Grad_plus", par->Grad_plus.raw());
      report("Div_minus", par->Div_minus.raw());
      report("Div_plus", par->Div_plus.raw());
      report("Backward", par->Backward.raw());
      report("Forward", par->Forward.raw());
      report("Inject_minus", par->Inject_minus.raw());
      report("Inject_plus", par->Inject_plus.raw());
      report("Interp_minus", par->Interp_minus.raw());
      report("Interp_plus", par->Interp_plus.raw());
      report("Restrict_minus", par->Restrict_minus.raw());
      report("Restrict_plus", par->Restrict_plus.raw());
      if (with_k2) {
        report("Div_minus_k2", par->Div_minus_k2->raw());
        report("Div_plus_k2", par->Div_plus_k2->raw());
      }
      }
      BoutFinalise();
      return 0;
    }

    const auto par = PetscOperators::Cache::getParallel(mesh);

    // f linear along the (straight) field lines, with its values at the
    // walls (half a cell beyond the last cells) as boundary values, set in
    // three ways that must agree:
    //  - fb: field values (f at the nearest wall in each boundary cell) through
    //    BoundaryFactory + clone for every parallel region;
    //  - f_label: the same field values through the label-based
    //    Field3D::applyParallelBoundary (labels are not unique);
    //  - f_expr: the expression form, evaluated at the boundary point.
    Field3D f = FieldFactory::get()->create3D("f", Options::getRoot(), mesh);
    Field3D fb = FieldFactory::get()->create3D("f_wall", Options::getRoot(), mesh);
    mesh->communicate(f);
    Field3D f_label = copy(f);
    Field3D f_expr = copy(f);
    auto* factory = BoundaryFactory::getInstance();
    for (const auto& region : mesh->getBoundariesPar()) {
      const std::unique_ptr<BoundaryOpPar> tmp{
          dynamic_cast<BoundaryOpPar*>(factory->create("parallel_dirichlet_o2", region))};
      const std::unique_ptr<BoundaryOpPar> op{tmp->clone(region.get(), &fb)};
      op->apply(f);
    }
    for (const std::string label : {"FCI_forward", "FCI_backward"}) {
      f_label.applyParallelBoundary(label, "parallel_dirichlet_o2", &fb);
    }
    f_expr.applyParallelBoundary("parallel_dirichlet_o2(10 * y / (2 * pi))");

    // Grid variables in a boundary expression are read in the plane of the
    // boundary cell: cell_number differs between planes
    Field3D cell_number{mesh};
    mesh->get(cell_number, "cell_number", -1.0, false);
    Field3D h{0.0, mesh};
    mesh->communicate(h);
    int gridvar_mismatch = 0;
    for (const auto& region : mesh->getBoundariesPar()) {
      const std::unique_ptr<BoundaryOpPar> op{dynamic_cast<BoundaryOpPar*>(
          factory->create("parallel_dirichlet_o1(gridvar:cell_number)", region))};
      op->apply(h);
      for (const auto& pnt : *region) {
        if (std::abs(pnt.at(h, 0) - cell_number[pnt.ind()]) > 1e-12) {
          ++gridvar_mismatch;
        }
      }
    }

    Field3D K{1.0, mesh};
    mesh->communicate(K);
    K.applyParallelBoundary("parallel_neumann_o1");

    Field3D volume{mesh};
    mesh->get(volume, "dagp_us_volume", 0.0, false);

    Options dump;
    dump["f"] = f;
    dump["dV"] = par->dV;
    dump["dy_volume"] = mesh->getCoordinates()->dy() * volume;
    dump["dl"] = mesh->getCoordinates()->dy() * sqrt(mesh->getCoordinates()->g_22());
    dump["div_bndry"] = par->Div_par_K_Grad_par(K, f, true);
    dump["div_nobndry"] = par->Div_par_K_Grad_par(K, f, false);
    dump["laplace_par"] = par->Div_par_Grad_par(f);
    dump["div_bndry_label"] = par->Div_par_K_Grad_par(K, f_label, true);
    dump["div_bndry_expr"] = par->Div_par_K_Grad_par(K, f_expr, true);
    MPI_Allreduce(MPI_IN_PLACE, &gridvar_mismatch, 1, MPI_INT, MPI_SUM, BoutComm::get());
    dump["gridvar_mismatch"] = gridvar_mismatch;

    // Variable coefficient, Neumann boundaries: with bndry_flux = false the
    // physical volume integral of the divergence vanishes
    Field3D Kv = FieldFactory::get()->create3D("K_variable", Options::getRoot(), mesh);
    Field3D g = FieldFactory::get()->create3D("g", Options::getRoot(), mesh);
    mesh->communicate(Kv, g);
    Kv.applyParallelBoundary("parallel_neumann_o1");
    g.applyParallelBoundary("parallel_neumann_o1");
    dump["div_variable"] = par->Div_par_K_Grad_par(Kv, g, false);

    // The production entry point with the support operator, which must not
    // read the K2 matrices of the grid (run on grids with broken K2 matrices)
    {
      Field3D flow;
      dump["so_div_mod"] =
          Div_par_K_Grad_par_mod(K, f, flow, true, bout::ConductionMethod::PetscOperator);
    }

    // K2 divergence (matrices from the grid file, if present)
    const bool use_k2 = Options::root()["k2"]
                            .doc("Use the K2 divergence (reads the K2 matrices)")
                            .withDefault(true);
    if (Options::root()["k2_catch"]
            .doc("Broken K2 matrices: check that a caught load failure is cached")
            .withDefault(false)) {
      // First call throws; the matrices stay unset and the source is
      // released; the second call rethrows the same error without reading
      std::string first;
      std::string second;
      try {
        par->hasK2();
      } catch (const BoutException& e) {
        first = e.what();
      }
      const bool released = par->k2_source == nullptr;
      try {
        par->hasK2();
      } catch (const BoutException& e) {
        second = e.what();
      }
      const bool ok = not first.empty() and first == second and released
                      and not par->Div_minus_k2.has_value()
                      and not par->Div_plus_k2.has_value();
      dump["k2_failure_cached"] = ok ? 1 : 0;
    } else {
      dump["has_k2"] = use_k2 and par->hasK2() ? 1 : 0;
      if (not use_k2) {
        // Nothing else uses K2
      } else if (par->hasK2()) {
        Field3D flow;
        dump["k2_div_bndry"] = par->Div_par_K_Grad_par_k2(K, f, true);
        dump["k2_div_nobndry"] = par->Div_par_K_Grad_par_k2(K, f, false);
        dump["k2_laplace_par"] = par->Div_par_Grad_par_k2(f);
        dump["k2_div_mod"] = Div_par_K_Grad_par_mod(
            K, f, flow, true, bout::ConductionMethod::PetscOperatorK2);
        dump["k2_div_variable"] = par->Div_par_K_Grad_par_k2(Kv, g, false);
        dump["k2_div_mod_variable"] = Div_par_K_Grad_par_mod(
            Kv, g, flow, false, bout::ConductionMethod::PetscOperatorK2);
        // Variable K with the Dirichlet values of f at the walls: boundary
        // fluxes enter through the boundary legs, which hold only their own
        // face, as in the support operator
        dump["k2_div_variable_bndry"] = par->Div_par_K_Grad_par_k2(Kv, f, true);
        dump["so_div_variable_bndry"] = par->Div_par_K_Grad_par(Kv, f, true);
      } else {
        // Without the matrices, both entry points must throw a clear error
        int errors = 0;
        try {
          par->Div_par_K_Grad_par_k2(K, f, true);
        } catch (const BoutException& e) {
          output.write("Expected error: {}\n", e.what());
          errors +=
              std::string(e.what()).find("k2_forward_rows") != std::string::npos ? 1 : 0;
        }
        try {
          Field3D flow;
          Div_par_K_Grad_par_mod(K, f, flow, true,
                                 bout::ConductionMethod::PetscOperatorK2);
        } catch (const BoutException& e) {
          errors +=
              std::string(e.what()).find("k2_forward_rows") != std::string::npos ? 1 : 0;
        }
        dump["k2_missing_errors"] = errors;
      }
    }
    bout::writeDefaultOutputFile(dump);
  }

  BoutFinalise();
  return 0;
}
