// K2 parallel conduction on a grid with Dirichlet wall nodes inside the x
// range, on any processor split. See test_k2_walls_unstructured.py.

#include "bout/bout.hxx"
#include "bout/boutcomm.hxx"
#include "bout/boutexception.hxx"
#include "bout/difops.hxx"
#include "bout/field3d.hxx"
#include "bout/field_factory.hxx"
#include "bout/globals.hxx"
#include "bout/options.hxx"
#include "bout/options_io.hxx"
#include "bout/petsc_operators.hxx"

#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace {
/// The production entry point of the K2 conduction
Field3D k2Conduction(const Field3D& K, const Field3D& f, bool bndry_flux) {
  Field3D flow;
  return Div_par_K_Grad_par_mod(K, f, flow, bndry_flux,
                                bout::ConductionMethod::PetscOperatorK2);
}

/// Is the matrix made from the rows of this rank (readLocalCSR) equal to the one made
/// from the arrays of the grid read in full? Returns the number of differences (0 or 1)
template <typename Operator>
int compareCSR(Mesh* mesh, const std::string& name,
               const std::shared_ptr<const PetscIndexMapping>& out,
               const std::shared_ptr<const PetscIndexMapping>& in) {
  Array<int> rows;
  Array<int> columns;
  Array<BoutReal> weights;
  if (mesh->get(rows, name + "_rows") != 0 or mesh->get(columns, name + "_columns") != 0
      or mesh->get(weights, name + "_weights") != 0) {
    throw BoutException("Missing array {}", name);
  }
  int n_cols = static_cast<int>(in->globalSize());
  if (mesh->sourceHasVar(name + "_ncols")) {
    mesh->get(n_cols, name + "_ncols");
  }
  const Operator full(out, in, rows, columns, weights);
  const Operator owned(out, in,
                       bout::petsc::readLocalCSR(
                           mesh,
                           bout::petsc::CSRSpec{name, static_cast<int>(out->globalSize()),
                                                "rows", n_cols, "columns"},
                           out->localStoredIndices()));
  PetscBool equal{PETSC_FALSE};
  BOUT_DO_PETSC(MatEqual(full.raw(), owned.raw(), &equal));
  output.write("{}: {}\n", name, equal ? "equal" : "DIFFERENT");
  return equal ? 0 : 1;
}

/// The matrices of the grid (forward and backward, K2, perpendicular operator): the
/// number of matrices compared, and of those that differ, on all ranks
std::pair<int, int> compareMatrices(Mesh* mesh) {
  const auto ops = PetscOperators::Cache::get(mesh);
  const auto& cells = ops->cellMapping();
  const auto forward = ops->forward().outMapping();
  const auto backward = ops->backward().outMapping();

  // Face points, as in the perpendicular operator
  std::vector<int> local_facepoints;
  int n_facepoints{0};
  if (mesh->sourceHasVar("dagp_us_n_facepoints")) {
    mesh->get(n_facepoints, "dagp_us_n_facepoints");
    Array<int> owner;
    mesh->get(owner, "dagp_us_facepoint_owner");
    for (int fp = 0; fp < n_facepoints; ++fp) {
      if (cells->ownsStored(owner[fp])) {
        local_facepoints.push_back(fp);
      }
    }
  }
  const auto faces = std::make_shared<const PetscFacePointMapping>(
      n_facepoints, local_facepoints, cells->noInodes());

  int compared{0};
  int different{0};
  const auto compare =
      [&]<typename Operator>(std::type_identity<Operator>, const std::string& name,
                             const std::shared_ptr<const PetscIndexMapping>& out,
                             const std::shared_ptr<const PetscIndexMapping>& in) {
        if (mesh->sourceHasVar(name + "_rows")) {
          different += compareCSR<Operator>(mesh, name, out, in);
          ++compared;
        }
      };
  compare(std::type_identity<PetscForwardOperator>{}, "forward", forward, cells);
  compare(std::type_identity<PetscBackwardOperator>{}, "backward", backward, cells);
  compare(std::type_identity<PetscForwardToCellOperator>{}, "k2_forward", cells, forward);
  compare(std::type_identity<PetscBackwardToCellOperator>{}, "k2_backward", cells,
          backward);
  for (const std::string name :
       {"dagp_us_gradp", "dagp_us_value", "dagp_us_left", "dagp_us_right"}) {
    compare(std::type_identity<PetscCellToFacePointOperator>{}, name, faces, cells);
  }
  for (const std::string name : {"dagp_us_div", "dagp_us_flowR", "dagp_us_flowZ"}) {
    compare(std::type_identity<PetscFacePointToCellOperator>{}, name, cells, faces);
  }
  int counts[2] = {compared, different};
  MPI_Allreduce(MPI_IN_PLACE, counts, 2, MPI_INT, MPI_MAX, BoutComm::get());
  return {counts[0], counts[1]};
}
} // namespace

int main(int argc, char** argv) {
  BoutInitialise(argc, argv);
  {
    using bout::globals::mesh;
    if (Options::root()["csr_identity"]
            .doc("Only compare the matrices made from the rows of each rank "
                 "with those made from the arrays read in full")
            .withDefault(false)) {
      const auto [compared, different] = compareMatrices(mesh);
      Options dump;
      dump["csr_compared"] = compared;
      dump["csr_different"] = different;
      bout::writeDefaultOutputFile(dump);
      BoutFinalise();
      return 0;
    }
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
