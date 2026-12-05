// Batch call of the unstructured perpendicular operator against single
// calls (bitwise). See test_dagp_unstructured_batch.py.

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

#include <fmt/format.h>

#include <algorithm>
#include <cstring>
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
} // namespace

int main(int argc, char** argv) {
  BoutInitialise(argc, argv);

  {
    using bout::globals::mesh;
    auto* factory = FieldFactory::get();
    Field3D f0 = factory->create3D("f0", Options::getRoot(), mesh);
    Field3D f1 = factory->create3D("f1", Options::getRoot(), mesh);
    Field3D f2 = factory->create3D("f2", Options::getRoot(), mesh);
    Field3D a = factory->create3D("a", Options::getRoot(), mesh);
    mesh->communicate(f0, f1, f2, a);
    const std::vector<const Field3D*> fs{&f0, &f1, &f2};

    const auto dagp = FV::Div_a_Grad_perp_FCI::create(mesh, 1.0);

    // Coefficient of term k: a temporary, different for every term
    const auto coefficient = [&](int k) { return a * (1.0 + 0.25 * k) + 0.1 * k * f1; };

    // Which f each term uses: 1 to 5 terms, repeated and distinct f, the
    // anomalous-diffusion pattern (3 x N, 1 x T) and interleaved repeats
    const std::vector<std::vector<int>> cases{
        {0}, {0, 0}, {0, 1}, {0, 0, 0, 1}, {0, 1, 0}, {0, 1, 2, 0, 1}, {2, 2, 2, 2, 2}};

    int differences = 0;
    BoutReal max_result = 0.0;
    BoutReal max_flow = 0.0;
    // Batch call against single calls made after it; the flow vectors start
    // with other contents (the call replaces them)
    const auto check = [&](const std::vector<FV::Div_a_Grad_perp_FCI::Term>& terms,
                           bool flows, bool upwinding, const std::string& name) {
      std::vector<Field3D> flow_x(7, f2);
      std::vector<Field3D> flow_z(1, f2);
      const auto batch = dagp->apply(terms, flows ? &flow_x : nullptr,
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
                (*dagp)(terms[k].a, *terms[k].f, single_x, single_z, upwinding);
            case_differences += bitwiseDifferences(batch[k], single)
                                + bitwiseDifferences(flow_x[k], single_x)
                                + bitwiseDifferences(flow_z[k], single_z);
            max_flow = std::max(
                {max_flow, max(abs(flow_x[k]), true), max(abs(flow_z[k]), true)});
          } else {
            case_differences +=
                bitwiseDifferences(batch[k], (*dagp)(terms[k].a, *terms[k].f, upwinding));
          }
          max_result = std::max(max_result, max(abs(batch[k]), true));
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
          std::vector<FV::Div_a_Grad_perp_FCI::Term> terms;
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

    // One flow vector only
    int flow_error = 0;
    try {
      std::vector<Field3D> flow_x;
      dagp->apply({{a, &f0}}, &flow_x, nullptr, false);
    } catch (const BoutException&) {
      flow_error = 1;
    }

    // The same f object with other data in a second batch call: the result
    // follows the data
    Field3D g = copy(f0);
    const auto first = dagp->apply({{a, &g}, {2.0 * a, &g}}, nullptr, nullptr, false);
    g = copy(f1);
    const auto second = dagp->apply({{a, &g}, {2.0 * a, &g}}, nullptr, nullptr, false);
    const int second_differences =
        bitwiseDifferences(second[0], (*dagp)(a, f1, false))
        + bitwiseDifferences(second[1], (*dagp)(2.0 * a, f1, false));
    int follows = (second_differences == 0 and bitwiseDifferences(first[0], second[0]) > 0)
                      ? 1
                      : 0;

    MPI_Allreduce(MPI_IN_PLACE, &differences, 1, MPI_INT, MPI_SUM, BoutComm::get());
    MPI_Allreduce(MPI_IN_PLACE, &follows, 1, MPI_INT, MPI_MIN, BoutComm::get());
    MPI_Allreduce(MPI_IN_PLACE, &flow_error, 1, MPI_INT, MPI_MIN, BoutComm::get());
    MPI_Allreduce(MPI_IN_PLACE, &max_result, 1, MPI_DOUBLE, MPI_MAX, BoutComm::get());
    MPI_Allreduce(MPI_IN_PLACE, &max_flow, 1, MPI_DOUBLE, MPI_MAX, BoutComm::get());

    Options dump;
    dump["differences"] = differences;
    dump["follows_data"] = follows;
    dump["max_result"] = max_result;
    dump["max_flow"] = max_flow;
    dump["flow_error"] = flow_error;
    bout::writeDefaultOutputFile(dump);
  }

  BoutFinalise();
  return 0;
}
