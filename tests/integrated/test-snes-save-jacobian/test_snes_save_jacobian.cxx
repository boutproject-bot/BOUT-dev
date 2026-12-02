#include <bout/bout_types.hxx>
#include <bout/field3d.hxx>
#include <bout/options.hxx>
#include <bout/physicsmodel.hxx>
#include <bout/unused.hxx>

class TestSolver : public PhysicsModel {
public:
  Field3D f, g;

  int init(bool UNUSED(restarting)) override {
    solver->add(f, "f");
    solver->add(g, "g");

    f = 1.0;
    g = 0.0;

    source = Options::root()["model"]["source"]
                 .doc("Constant source of g, left out of the evaluations with "
                      "linear = true")
                 .withDefault(0.0);

    return 0;
  }

  // A model may leave terms that do not depend on the state out of the
  // evaluations for the Jacobian (linear = true): `source` is such a term.
  // The Jacobian does not depend on it.
  int rhs(BoutReal UNUSED(time), bool linear) override {
    ddt(f) = -0.1 * f;
    ddt(g) = 0.5 * f - g;
    if (not linear) {
      ddt(g) += source;
    }
    return 0;
  }

private:
  BoutReal source{0.0};
};

BOUTMAIN(TestSolver);
