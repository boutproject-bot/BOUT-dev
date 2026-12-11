// Memory use of a rank after each step of setting up the operators of an
// unstructured grid: the current and the peak resident memory, written to
// data/mem.<rank>.txt. See test_grid_memory_unstructured.py.

#include "bout/array.hxx"
#include "bout/bout.hxx"
#include "bout/boutcomm.hxx"
#include "bout/field3d.hxx"
#include "bout/fv_ops.hxx"
#include "bout/globals.hxx"
#include "bout/options.hxx"
#include "bout/petsc_operators.hxx"

#if defined(__GLIBC__)
#include <malloc.h>
#endif

#include <fstream>
#include <iterator>
#include <string>

namespace {
/// A value in kB of /proc/self/status (Linux), e.g. VmRSS or VmHWM
long statusKb(const std::string& key) {
  std::ifstream status("/proc/self/status");
  std::string line;
  while (std::getline(status, line)) {
    if (line.rfind(key + ":", 0) == 0) {
      return std::stol(line.substr(key.size() + 1));
    }
  }
  return -1;
}

std::string report;

void stage(const std::string& name) {
  MPI_Barrier(BoutComm::get());
  report += fmt::format("{} {} {}\n", name, statusKb("VmRSS"), statusKb("VmHWM"));
}
} // namespace

int main(int argc, char** argv) {
  BoutInitialise(argc, argv);
  stage("init");
  {
    using bout::globals::mesh;
    // The grid without dagp_us_* and k2_* arrays has no operators to make
    const bool operators = Options::root()["operators"].withDefault(true);
    auto par = PetscOperators::Cache::getParallel(mesh);
    stage("parallel");
    if (operators) {
      par->hasK2();
      stage("k2");
      const auto dagp = FV::Div_a_Grad_perp_FCI_unstructured::create(mesh, 1.0);
      stage("dagp");
#if defined(__GLIBC__)
      // Memory that is not used any more but not returned to the system: kept by
      // the store of Array, or free in the heap. Without glibc (malloc_trim) the
      // stage is not written and the test is skipped
      Array<int>::cleanup();
      Array<BoutReal>::cleanup();
      malloc_trim(0);
      stage("trim");
#endif
    }
  }
  const int rank = BoutComm::rank();
  std::ofstream(Options::root()["datadir"].withDefault<std::string>("data") + "/mem."
                + std::to_string(rank) + ".txt")
      << report;
  BoutFinalise();
  return 0;
}
