// One right-hand-side evaluation on an unstructured grid with Dirichlet
// walls inside the x range. See test_wall_layout_unstructured.py

#include "bout/bout.hxx"
#include "bout/derivs.hxx"
#include "bout/difops.hxx"
#include "bout/field3d.hxx"
#include "bout/field_factory.hxx"
#include "bout/fv_ops.hxx"
#include "bout/physicsmodel.hxx"
#include "bout/solver.hxx"

/// Evaluates the right-hand side once (with the solver's boundary handling
/// before and after it) and writes the output
class OneRhsSolver : public Solver {
public:
  explicit OneRhsSolver(Options* options = nullptr) : Solver(options) {}
  int run() override {
    run_rhs(simtime);
    call_monitors(simtime, 1, 1);
    return 0;
  }
};
RegisterSolver<OneRhsSolver> register_one_rhs("one_rhs");

class WallLayoutModel : public PhysicsModel {
  Field3D T, K;
  // Outputs: the time derivative after the solver's post-processing, the
  // parallel and perpendicular parts of the right-hand side, and the
  // parallel slices of T at their own cells
  Field3D ddt_T, par, perp, T_yup, T_ydown;
  std::shared_ptr<FV::Div_a_Grad_perp_FCI_unstructured> dagp;

protected:
  int init(bool) override {
    K = FieldFactory::get()->create3D("K", Options::getRoot(), mesh);
    mesh->communicate(K);
    dagp = FV::Div_a_Grad_perp_FCI_unstructured::create(mesh, 1.0);
    SOLVE_FOR(T);
    for (auto* f : {&ddt_T, &par, &perp, &T_yup, &T_ydown}) {
      *f = 0.0;
    }
    SAVE_REPEAT(ddt_T, par, perp, T_yup, T_ydown);
    return 0;
  }

  int rhs(BoutReal) override {
    mesh->communicate(T);
    T.applyParallelBoundary();
    T_yup = 0.0;
    T_ydown = 0.0;
    BOUT_FOR_SERIAL(i, T.getRegion("RGN_NOBNDRY")) {
      T_yup[i] = T.yup()[i.yp()];
      T_ydown[i] = T.ydown()[i.ym()];
    }
    par = Grad2_par2(T) + Grad_par(T);
    perp = (*dagp)(K, T, false);
    // The source is nonzero at the wall nodes too: their time derivative is
    // zero only through the solver
    ddt(T) = par + perp + K;
    return 0;
  }

  int outputMonitor(BoutReal, int iter, int) override {
    if (iter > 0) {
      ddt_T = ddt(T);
    }
    return 0;
  }
};

BOUTMAIN(WallLayoutModel);
