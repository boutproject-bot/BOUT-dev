// K2 parallel conduction with a variable coefficient on a gmsh grid with
// centroid unknowns and Dirichlet walls: conservation (wall flux) and
// dissipation. See test_k2_energy_unstructured.py.

#include "bout/bout.hxx"
#include "bout/boutcomm.hxx"
#include "bout/boutexception.hxx"
#include "bout/difops.hxx"
#include "bout/field3d.hxx"
#include "bout/field_factory.hxx"
#include "bout/globals.hxx"
#include "bout/options.hxx"
#include "bout/options_io.hxx"
#include "bout/output.hxx"
#include "bout/petsc_operators.hxx"

#include <cstdint>
#include <fstream>
#include <string>
#include <vector>

namespace {
/// The production entry point of the K2 conduction
Field3D k2Conduction(const Field3D& K, const Field3D& f, bool bndry_flux) {
  Field3D flow;
  return Div_par_K_Grad_par_mod(K, f, flow, bndry_flux,
                                bout::ConductionMethod::PetscOperatorK2);
}

/// Dense matrix A_ij = (L e_j)_i of L u = Div_par(K Grad_par u) (K2,
/// bndry_flux = true) on the evolving cells, u = 0 on all walls: the
/// Dirichlet wall nodes (RGN_WALL_NODES) and the parallel walls (boundary
/// value 0). Written by rank 0 to @p filename (int64 N, then dV[N], then A
/// row-major), the evolving cells numbered rank by rank in RGN_EVOLVING order.
void writeOperatorMatrix(Mesh* mesh, const Field3D& K, const Field3D& dV,
                         const std::string& filename) {
  const auto& region = mesh->getRegion3D("RGN_EVOLVING");
  const auto& indices = region.getIndices();
  const int n_local = static_cast<int>(indices.size());
  const int nproc = BoutComm::size();
  const int rank = BoutComm::rank();
  std::vector<int> counts(nproc);
  MPI_Allgather(&n_local, 1, MPI_INT, counts.data(), 1, MPI_INT, BoutComm::get());
  std::vector<int> offsets(nproc + 1, 0);
  for (int r = 0; r < nproc; ++r) {
    offsets[r + 1] = offsets[r] + counts[r];
  }
  const int n_global = offsets[nproc];

  std::vector<BoutReal> local(static_cast<std::size_t>(n_local) * n_global);
  for (int j = 0; j < n_global; ++j) {
    Field3D u{0.0, mesh};
    if (j >= offsets[rank] and j < offsets[rank + 1]) {
      u[indices[j - offsets[rank]]] = 1.0;
    }
    mesh->communicate(u);
    u.applyParallelBoundary("parallel_dirichlet_o2(0)");
    const Field3D Lu = k2Conduction(K, u, true);
    int i = 0;
    BOUT_FOR_SERIAL(ind, region) {
      local[static_cast<std::size_t>(i) * n_global + j] = Lu[ind];
      ++i;
    }
  }
  std::vector<BoutReal> dV_local;
  BOUT_FOR_SERIAL(ind, region) { dV_local.push_back(dV[ind]); }

  std::vector<BoutReal> matrix;
  std::vector<BoutReal> volume;
  std::vector<int> matrix_counts(nproc);
  std::vector<int> matrix_offsets(nproc);
  for (int r = 0; r < nproc; ++r) {
    matrix_counts[r] = counts[r] * n_global;
    matrix_offsets[r] = offsets[r] * n_global;
  }
  if (rank == 0) {
    matrix.resize(static_cast<std::size_t>(n_global) * n_global);
    volume.resize(n_global);
  }
  MPI_Gatherv(local.data(), n_local * n_global, MPI_DOUBLE, matrix.data(),
              matrix_counts.data(), matrix_offsets.data(), MPI_DOUBLE, 0,
              BoutComm::get());
  MPI_Gatherv(dV_local.data(), n_local, MPI_DOUBLE, volume.data(), counts.data(),
              offsets.data(), MPI_DOUBLE, 0, BoutComm::get());
  if (rank == 0) {
    std::ofstream out(filename, std::ios::binary);
    const std::int64_t n = n_global;
    out.write(reinterpret_cast<const char*>(&n), sizeof(n));
    out.write(reinterpret_cast<const char*>(volume.data()),
              static_cast<std::streamsize>(volume.size() * sizeof(BoutReal)));
    out.write(reinterpret_cast<const char*>(matrix.data()),
              static_cast<std::streamsize>(matrix.size() * sizeof(BoutReal)));
    if (not out) {
      throw BoutException("Could not write {}", filename);
    }
  }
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

    // Smooth profile with Dirichlet values T_wall on the parallel walls
    Field3D T = FieldFactory::get()->create3D("T", Options::getRoot(), mesh);
    Field3D T_wall = FieldFactory::get()->create3D("T_wall", Options::getRoot(), mesh);
    mesh->communicate(T, T_wall);
    for (const std::string label : {"FCI_forward", "FCI_backward"}) {
      T.applyParallelBoundary(label, "parallel_dirichlet_o2", &T_wall);
    }

    Options dump;
    dump["kappa"] = K;
    dump["T"] = T;
    dump["dV"] = par->dV;
    for (const std::string name : {"cell_number", "wall_node"}) {
      Field3D value{mesh};
      mesh->get(value, name, -1.0, false);
      dump[name] = value;
    }

    // K2 divergence with and without the flux through the parallel walls
    dump["div_k2_bndry"] = k2Conduction(K, T, true);
    dump["div_k2_nobndry"] = k2Conduction(K, T, false);

    // Reference wall flux, from the leg fluxes q = Interp(K) Grad(T) of the
    // boundary legs only (weight 2, as in the conduction operators), with
    // the support-operator half-divergences: each boundary leg puts
    // q dV_leg / (dV dl) into its source cell, i.e. the flux q times the
    // face area. Does not use the K2 matrices, but uses the same leg fluxes
    // as the operator (as legFluxes in petsc_operators.cxx): an error in
    // Interp or Grad cancels, so this is a K2-vs-support-operator
    // consistency check. The dissipation check is the independent part.
    {
      auto q_plus = PetscForwardLegVector::pointwiseMultiply(par->Interp_plus(K),
                                                            par->Grad_plus(T));
      auto q_minus = PetscBackwardLegVector::pointwiseMultiply(par->Interp_minus(K),
                                                              par->Grad_minus(T));
      q_plus = (q_plus * 2.0)
               - PetscForwardLegVector::pointwiseMultiply(q_plus, par->Interior_plus)
                     * 2.0;
      q_minus =
          (q_minus * 2.0)
          - PetscBackwardLegVector::pointwiseMultiply(q_minus, par->Interior_minus)
                * 2.0;
      dump["wall_flux_density"] =
          (toField3D(par->Div_minus(q_plus), T) + toField3D(par->Div_plus(q_minus), T))
          * 0.5;
    }

    const auto matrix_file = Options::root()["matrix_file"]
                                 .doc("Output file of the dense operator matrix")
                                 .withDefault<std::string>("");
    if (not matrix_file.empty()) {
      writeOperatorMatrix(mesh, K, par->dV, matrix_file);
    }

    bout::writeDefaultOutputFile(dump);
  }
  BoutFinalise();
  return 0;
}
