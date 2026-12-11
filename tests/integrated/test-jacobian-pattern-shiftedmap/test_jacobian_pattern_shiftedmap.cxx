// Two fields on a field-aligned mesh stored as a list of cells (shiftedmap),
// coupled along the magnetic field by advection with limited face values and
// by conduction, and across it by the perpendicular diffusion through the
// radial neighbours. See test_jacobian_pattern_shiftedmap.py

#include <bout/bout_types.hxx>
#include <bout/difops.hxx>
#include <bout/field3d.hxx>
#include <bout/fv_ops.hxx>
#include <bout/physicsmodel.hxx>
#include <bout/unused.hxx>

#include <memory>

class JacobianPattern : public PhysicsModel {
  Field3D n, T;
  std::shared_ptr<FV::Div_a_Grad_perp_FCI_shiftedmap> perpendicular;

protected:
  int init(bool UNUSED(restarting)) override {
    solver->add(n, "n");
    solver->add(T, "T");
    perpendicular = FV::Div_a_Grad_perp_FCI_shiftedmap::create(mesh, 1.0);
    return 0;
  }

  int rhs(BoutReal UNUSED(time)) override {
    mesh->communicate(n, T);
    n.applyParallelBoundary("parallel_neumann_o2");
    T.applyParallelBoundary("parallel_neumann_o2");
    Field3D speed{zeroFrom(n) + 2.0};
    mesh->communicate(speed);
    speed.applyParallelBoundary("parallel_neumann_o1");
    Field3D flow_ylow;
    // Faces from two cells along the field in either direction
    ddt(n) = -FV::Div_par_mod(n, T, speed, flow_ylow, true, false, true)
             + (*perpendicular)(T, n, false);
    ddt(T) = Div_par_K_Grad_par_mod(n, T, flow_ylow, false) - (n * T);
    return 0;
  }
};

BOUTMAIN(JacobianPattern);
