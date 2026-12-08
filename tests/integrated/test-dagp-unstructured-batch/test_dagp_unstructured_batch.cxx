// Batch call of the unstructured perpendicular operator against single
// calls (bitwise), and the single-pass batch call against the PETSc path
// (round-off), and which path the batch calls take (MatMult calls counted
// with the PETSc event log). See test_dagp_unstructured_batch.py.

#include "bout/bout.hxx"
#include "bout/boutcomm.hxx"
#include "bout/boutexception.hxx"
#include "bout/field3d.hxx"
#include "bout/field_factory.hxx"
#include "bout/fv_ops.hxx"
#include "bout/globals.hxx"
#include "bout/options.hxx"
#include "bout/options_io.hxx"
#include "bout/output.hxx"
#include "bout/petsclib.hxx"

#include <fmt/format.h>
#include <petsclog.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace {
/// Number of cells whose values differ in any bit: all cells on unstructured
/// meshes (the operator sets the guards to zero), the interior otherwise (the
/// test binary also runs on structured FCI grids)
int bitwiseDifferences(const Field3D& x, const Field3D& y) {
  int count = 0;
  const auto* region = x.getMesh()->isUnstructured() ? "RGN_ALL" : "RGN_NOBNDRY";
  BOUT_FOR_SERIAL(i, x.getRegion(region)) {
    if (std::memcmp(&x[i], &y[i], sizeof(BoutReal)) != 0) {
      ++count;
    }
  }
  return count;
}

/// max |x - y| and max |y| over all cells and ranks; counts the cells where
/// x or y is not finite
std::array<BoutReal, 2> maxDifference(const Field3D& x, const Field3D& y,
                                      int& not_finite) {
  BoutReal local[2] = {0.0, 0.0};
  const auto* region = x.getMesh()->isUnstructured() ? "RGN_ALL" : "RGN_NOBNDRY";
  BOUT_FOR_SERIAL(i, x.getRegion(region)) {
    if (not std::isfinite(x[i]) or not std::isfinite(y[i])) {
      ++not_finite;
      continue;
    }
    local[0] = std::max(local[0], std::abs(x[i] - y[i]));
    local[1] = std::max(local[1], std::abs(y[i]));
  }
  std::array<BoutReal, 2> global{};
  MPI_Allreduce(local, global.data(), 2, MPI_DOUBLE, MPI_MAX, BoutComm::get());
  return global;
}

/// difference / scale (difference if scale is zero)
BoutReal scaled(BoutReal difference, BoutReal scale) {
  return scale > 0 ? difference / scale : difference;
}

/// max |x - y| / max |y| over all cells and ranks (max |x - y| if y is
/// zero); counts the cells where x or y is not finite
BoutReal relativeDifference(const Field3D& x, const Field3D& y, int& not_finite) {
  const auto difference = maxDifference(x, y, not_finite);
  return scaled(difference[0], difference[1]);
}
} // namespace

int main(int argc, char** argv) {
  BoutInitialise(argc, argv);

  {
    using bout::globals::mesh;
    auto* factory = FieldFactory::get();
    Field3D f0 = factory->create3D("f0", Options::getRoot(), mesh);
    Field3D f1 = factory->create3D("f1", Options::getRoot(), mesh);
    Field3D f2 = factory->create3D("f2", Options::getRoot(), mesh);
    Field3D f3 = factory->create3D("f3", Options::getRoot(), mesh);
    Field3D f4 = factory->create3D("f4", Options::getRoot(), mesh);
    Field3D a = factory->create3D("a", Options::getRoot(), mesh);
    mesh->communicate(f0, f1, f2, f3, f4, a);
    const std::vector<const Field3D*> fs{&f0, &f1, &f2, &f3, &f4};

    // dagp: the default operator (single-pass batch call on unstructured
    // meshes); reference: the batch call through the PETSc calls of
    // operator(), bitwise as single calls
    const auto dagp = FV::Div_a_Grad_perp_FCI_unstructured::create(mesh, 1.0);
    const auto unstructuredReference = [&](BoutReal rho_s0) {
      return std::make_shared<FV::Div_a_Grad_perp_FCI_unstructured>(mesh, rho_s0, false);
    };
    const auto reference = unstructuredReference(1.0);

    // Coefficient of term k: a temporary, different for every term
    const auto coefficient = [&](int k) { return a * (1.0 + 0.25 * k) + 0.1 * k * f1; };

    // Which f each term uses: 1 to 5 terms, repeated and distinct f, the
    // anomalous-diffusion pattern (3 x N, 1 x T) and interleaved repeats;
    // 4 distinct f, and 9 terms (the single-pass call takes 4 at a time);
    // f4 depends on R only (its flowZ nearly cancels)
    const std::vector<std::vector<int>> cases{{0},
                                              {0, 0},
                                              {0, 1},
                                              {0, 0, 0, 1},
                                              {0, 1, 0},
                                              {0, 1, 2, 0, 1},
                                              {2, 2, 2, 2, 2},
                                              {0, 1, 2, 3},
                                              {3, 2, 1, 0, 3, 2, 1, 0, 1},
                                              {4},
                                              {0, 1, 2, 4},
                                              {4, 2, 1, 0, 4, 2, 1, 0, 1}};

    int differences = 0;
    BoutReal max_result = 0.0;
    BoutReal max_flow = 0.0;
    BoutReal max_relative = 0.0;
    int not_finite = 0;
    // The single-pass batch call of op against the reference batch call
    const auto compare =
        [&](const FV::Div_a_Grad_perp_FCI_unstructured& op,
            const std::vector<FV::Div_a_Grad_perp_FCI_unstructured::Term>& terms,
            const std::vector<Field3D>& batch, const std::vector<Field3D>* flow_x,
            const std::vector<Field3D>* flow_z, bool upwinding) {
          std::vector<Field3D> x(3, f2);
          std::vector<Field3D> z;
          const auto result = op.apply(terms, flow_x != nullptr ? &x : nullptr,
                                       flow_z != nullptr ? &z : nullptr, upwinding);
          if (result.size() != batch.size()
              or (flow_x != nullptr
                  and (x.size() != batch.size() or z.size() != batch.size()))) {
            ++not_finite;
            return;
          }
          for (std::size_t k = 0; k < batch.size(); ++k) {
            max_relative = std::max(max_relative,
                                    relativeDifference(result[k], batch[k], not_finite));
            if (flow_x != nullptr) {
              // Both flows of a term by the flux scale of the term
              const auto dx = maxDifference(x[k], (*flow_x)[k], not_finite);
              const auto dz = maxDifference(z[k], (*flow_z)[k], not_finite);
              const BoutReal scale = std::max(dx[1], dz[1]);
              max_relative =
                  std::max({max_relative, scaled(dx[0], scale), scaled(dz[0], scale)});
            }
          }
        };
    // Reference batch call against single calls made after it; the flow
    // vectors start with other contents (the call replaces them). Then the
    // single-pass call, and single calls of dagp after it
    const auto check = [&](const std::vector<FV::Div_a_Grad_perp_FCI_unstructured::Term>&
                               terms,
                           bool flows, bool upwinding, const std::string& name) {
      std::vector<Field3D> flow_x(7, f2);
      std::vector<Field3D> flow_z(1, f2);
      const auto batch = reference->apply(terms, flows ? &flow_x : nullptr,
                                          flows ? &flow_z : nullptr, upwinding);
      int case_differences = 0;
      if (batch.size() != terms.size()
          or (flows
              and (flow_x.size() != terms.size() or flow_z.size() != terms.size()))) {
        case_differences += 1;
      } else {
        for (std::size_t k = 0; k < terms.size(); ++k) {
          if (flows) {
            Field3D single_x;
            Field3D single_z;
            const Field3D single =
                (*reference)(terms[k].a, *terms[k].f, single_x, single_z, upwinding);
            case_differences += bitwiseDifferences(batch[k], single)
                                + bitwiseDifferences(flow_x[k], single_x)
                                + bitwiseDifferences(flow_z[k], single_z);
            max_flow = std::max(
                {max_flow, max(abs(flow_x[k]), true), max(abs(flow_z[k]), true)});
          } else {
            case_differences += bitwiseDifferences(
                batch[k], (*reference)(terms[k].a, *terms[k].f, upwinding));
          }
          max_result = std::max(max_result, max(abs(batch[k]), true));
        }
        compare(*dagp, terms, batch, flows ? &flow_x : nullptr,
                flows ? &flow_z : nullptr, upwinding);
        for (std::size_t k = 0; k < terms.size(); ++k) {
          case_differences += bitwiseDifferences(
              (*dagp)(terms[k].a, *terms[k].f, upwinding), batch[k]);
        }
      }
      if (case_differences != 0) {
        output.write("{} flows {} upwinding {}: {} differences on rank {}\n", name, flows,
                     upwinding, case_differences, BoutComm::rank());
      }
      differences += case_differences;
    };

    Field3D shared_a = coefficient(1);
    for (const bool flows : {false, true}) {
      for (const bool upwinding : {false, true}) {
        for (const auto& which_f : cases) {
          std::vector<FV::Div_a_Grad_perp_FCI_unstructured::Term> terms;
          for (std::size_t k = 0; k < which_f.size(); ++k) {
            terms.push_back({coefficient(static_cast<int>(k)), fs[which_f[k]]});
          }
          check(terms, flows, upwinding, fmt::format("case {}", which_f.size()));
        }
        check({}, flows, upwinding, "empty");
        // a and f the same object; one a for several terms; the a of one term
        // is the f of another
        check({{f0, &f0}, {shared_a, &f1}, {shared_a, &f0}, {f1, &f2}}, flows, upwinding,
              "shared fields");
      }
    }

    // One flow vector only, and a term without f: both throw
    int flow_error = 0;
    try {
      std::vector<Field3D> flow_x;
      reference->apply({{a, &f0}}, &flow_x, nullptr, false);
    } catch (const BoutException&) {
      flow_error = 1;
    }
    try {
      reference->apply({{a, nullptr}}, nullptr, nullptr, false);
      flow_error = 0;
    } catch (const BoutException&) {
    }

    // The same f object with other data in a second batch call: the result
    // follows the data (both batch calls)
    int follows = 1;
    for (const auto* op : {reference.get(), dagp.get()}) {
      Field3D g = copy(f0);
      const auto first = op->apply({{a, &g}, {2.0 * a, &g}}, nullptr, nullptr, false);
      g = copy(f1);
      const auto second = op->apply({{a, &g}, {2.0 * a, &g}}, nullptr, nullptr, false);
      const auto expected =
          reference->apply({{a, &f1}, {2.0 * a, &f1}}, nullptr, nullptr, false);
      int other = 0;
      // The results change somewhere (all ranks: a rank that holds only
      // wall nodes has zero results for any data)
      int changed = bitwiseDifferences(first[0], second[0]);
      MPI_Allreduce(MPI_IN_PLACE, &changed, 1, MPI_INT, MPI_SUM, BoutComm::get());
      if (relativeDifference(second[0], expected[0], other) > 1e-12
          or relativeDifference(second[1], expected[1], other) > 1e-12 or other != 0
          or changed == 0) {
        follows = 0;
      }
    }
    if (bitwiseDifferences(reference->apply({{a, &f1}}, nullptr, nullptr, false)[0],
                           (*reference)(a, f1, false))
        != 0) {
      follows = 0;
    }

    // A second operator (other matrices: rho_s0 scales them): its single-pass
    // call uses its own matrices
    if (mesh->isUnstructured()) {
      const FV::Div_a_Grad_perp_FCI_unstructured other(mesh, 2.0);
      std::vector<FV::Div_a_Grad_perp_FCI_unstructured::Term> terms{{a, &f0}, {f2, &f1}};
      std::vector<Field3D> flow_x;
      std::vector<Field3D> flow_z;
      const auto batch = unstructuredReference(2.0)->apply(terms, &flow_x, &flow_z, false);
      compare(other, terms, batch, &flow_x, &flow_z, false);
      compare(*dagp, {{4.0 * a, &f0}}, {batch[0]}, nullptr, nullptr, false);
    }

    // Which path the batch calls take: the PETSc path applies the matrices
    // with MatMult (PetscOperator::apply), the single-pass kernel reads the
    // matrix arrays itself and makes no MatMult call. MatMult calls on all
    // ranks, counted with the PETSc event log; -1 if not counted
    int kernel_mults = -1;
    int reference_mults = -1;
    int upwinding_mults = -1;
    if (mesh->isUnstructured()) {
      BOUT_DO_PETSC(PetscLogDefaultBegin());
      PetscLogEvent mat_mult{0};
      BOUT_DO_PETSC(PetscLogEventGetId("MatMult", &mat_mult));
      const auto count = [&]() {
        PetscEventPerfInfo info{};
        BOUT_DO_PETSC(PetscLogEventGetPerfInfo(0, mat_mult, &info));
        return info.count;
      };
      const auto mults = [&](const FV::Div_a_Grad_perp_FCI_unstructured& op,
                             bool upwinding) {
        // Five terms (two calls of the kernel), with flows
        const std::vector<FV::Div_a_Grad_perp_FCI_unstructured::Term> terms{
            {a, &f0}, {f2, &f1}, {2.0 * a, &f0}, {a, &f3}, {f1, &f4}};
        std::vector<Field3D> flow_x;
        std::vector<Field3D> flow_z;
        const int before = count();
        op.apply(terms, &flow_x, &flow_z, upwinding);
        int calls = count() - before;
        MPI_Allreduce(MPI_IN_PLACE, &calls, 1, MPI_INT, MPI_SUM, BoutComm::get());
        return calls;
      };
      kernel_mults = mults(*dagp, false);
      // Controls: the reference operator, and upwinding (PETSc path)
      reference_mults = mults(*reference, false);
      upwinding_mults = mults(*dagp, true);
    }

    MPI_Allreduce(MPI_IN_PLACE, &differences, 1, MPI_INT, MPI_SUM, BoutComm::get());
    MPI_Allreduce(MPI_IN_PLACE, &follows, 1, MPI_INT, MPI_MIN, BoutComm::get());
    MPI_Allreduce(MPI_IN_PLACE, &flow_error, 1, MPI_INT, MPI_MIN, BoutComm::get());
    MPI_Allreduce(MPI_IN_PLACE, &max_result, 1, MPI_DOUBLE, MPI_MAX, BoutComm::get());
    MPI_Allreduce(MPI_IN_PLACE, &max_flow, 1, MPI_DOUBLE, MPI_MAX, BoutComm::get());
    MPI_Allreduce(MPI_IN_PLACE, &not_finite, 1, MPI_INT, MPI_SUM, BoutComm::get());

    Options dump;
    dump["differences"] = differences;
    dump["follows_data"] = follows;
    dump["max_result"] = max_result;
    dump["max_flow"] = max_flow;
    dump["flow_error"] = flow_error;
    dump["max_relative_difference"] = max_relative;
    dump["not_finite"] = not_finite;
    dump["kernel_mat_mults"] = kernel_mults;
    dump["reference_mat_mults"] = reference_mults;
    dump["upwinding_mat_mults"] = upwinding_mults;
    bout::writeDefaultOutputFile(dump);
  }

  BoutFinalise();
  return 0;
}
