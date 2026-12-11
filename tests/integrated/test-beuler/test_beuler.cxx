#include "bout/petsclib.hxx"
#include "bout/physicsmodel.hxx"
#include "bout/solver.hxx"

#include <cmath>
#include <memory>
#include <string>
#include <vector>

// A simple phyics model with a stiff decay towards a steady state solution
//
class TestSolver : public PhysicsModel {
public:
  Field3D f, g;

  int init(bool UNUSED(restarting)) override {
    solver->add(f, "f");
    solver->add(g, "g");

    f = 1.0;
    g = 0.0;

    return 0;
  }

  int rhs(BoutReal time) override {
    // Backward Euler evaluates the right-hand side at the end of each step
    if (times.empty() or time != times.back()) {
      times.push_back(time);
    }
    // This should have a steady-state solution f=0, g=1
    ddt(f) = 998 * f + 1998 * (g - 1.0);
    ddt(g) = -999 * f - 1999 * (g - 1.0);

    return 0;
  }

  bool check_solution(BoutReal atol) {
    // Return true if correct solution
    return (std::abs(f(1, 1, 0)) < atol) and (std::abs(g(1, 1, 0) - 1) < atol);
  }

  // Don't need any restarting, or options to control data paths
  int postInit(bool) override { return 0; }

  /// Times at which the right-hand side was evaluated
  std::vector<BoutReal> times;
};

/// Integrates the model with the solver options in @p options, and returns
/// the times of its steps, or nothing if the solution is wrong (@p tolerance
/// > 0)
std::vector<BoutReal> integrate(Options* options, BoutReal tolerance) {
  auto solver = std::unique_ptr<Solver>{Solver::create("beuler", options)};

  TestSolver model{};
  solver->setModel(&model);

  BoutMonitor bout_monitor{};
  solver->addMonitor(&bout_monitor, Solver::BACK);

  solver->solve();

  if (tolerance > 0 and not model.check_solution(tolerance)) {
    return {};
  }
  return model.times;
}

int main(int argc, char** argv) {
  // Absolute tolerance for difference between the actual value and the
  // expected value
  constexpr BoutReal tolerance = 1.e-5;

  // Our own output to stdout, as main library will only be writing to log files
  Output output_test;

  auto& root = Options::root();

  root["mesh"]["MXG"] = 1;
  root["mesh"]["MYG"] = 1;
  root["mesh"]["nx"] = 3;
  root["mesh"]["ny"] = 1;
  root["mesh"]["nz"] = 1;

  root["output"]["enabled"] = false;
  root["restart_files"]["enabled"] = false;

  PetscLib::setArgs(argc, argv);
  Solver::setArgs(argc, argv);
  BoutComm::setArgs(argc, argv);

  bout::globals::mpi = new MpiWrapper();

  // Keeps PETSc initialised between the solvers
  const PetscLib petsc{};

  bout::globals::mesh = Mesh::create();
  bout::globals::mesh->load();

  // Global options
  root["nout"] = 20;
  root["timestep"] = 1;

  // Get specific options section for this solver. Can't just use default
  // "solver" section, as we run into problems when solvers use the same
  // name for an option with inconsistent defaults
  auto* options = Options::getRoot()->getSection("beuler");
  if (integrate(options, tolerance).empty()) {
    output_test << " FAILED\n";
    return 1;
  }

  // The timestep controller (PID on the nonlinear iterations) takes the same
  // steps whether the Jacobian is matrix-free or a finite-difference matrix
  // when every step takes one Newton iteration (ksponly)
  std::vector<std::vector<BoutReal>> steps;
  for (const bool matrix_free : {false, true}) {
    auto* section =
        Options::getRoot()->getSection(matrix_free ? "beuler_mf" : "beuler_fd");
    (*section)["snes_type"] = "ksponly";
    (*section)["matrix_free"] = matrix_free;
    steps.push_back(integrate(section, 0.0));
    if (steps.back().empty()) {
      output_test << " FAILED (matrix_free = " << matrix_free << ")\n";
      return 1;
    }
  }
  bool same = steps[0].size() == steps[1].size();
  for (std::size_t i = 0; same and i < steps[0].size(); ++i) {
    same = std::abs(steps[0][i] - steps[1][i]) <= 1e-10 * std::abs(steps[0][i]);
  }
  if (not same) {
    output_test << " FAILED: " << steps[0].size() << " steps with the matrix, "
                << steps[1].size() << " matrix-free\n";
    return 1;
  }
  output_test << " PASSED\n";
  return 0;
}
