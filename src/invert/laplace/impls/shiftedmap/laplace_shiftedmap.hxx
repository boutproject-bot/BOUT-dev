/**************************************************************************
 * Perpendicular Laplacian inversion on a list of cells (shiftedmap), one
 * sparse solve for each Fourier mode in z
 *
 **************************************************************************
 * Copyright 2026 BOUT++ contributors
 *
 * Contact: Ben Dudson, dudson2@llnl.gov
 *
 * This file is part of BOUT++.
 *
 * BOUT++ is free software: you can redistribute it and/or modify
 * it under the terms of the GNU Lesser General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * BOUT++ is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public License
 * along with BOUT++.  If not, see <http://www.gnu.org/licenses/>.
 *
 **************************************************************************/

#ifndef BOUT_LAPLACE_SHIFTEDMAP_H
#define BOUT_LAPLACE_SHIFTEDMAP_H

#include "bout/build_defines.hxx"
#include "bout/invert_laplace.hxx"

#if not BOUT_HAS_PETSC

namespace {
const RegisterUnavailableLaplace
    registerlaplaceshiftedmap(LAPLACE_SHIFTEDMAP, "BOUT++ was not configured with PETSc");
}

#else

#include "bout/bout_types.hxx"
#include "bout/dcomplex.hxx"
#include "bout/field2d.hxx"
#include "bout/field3d.hxx"
#include "bout/fieldperp.hxx"
#include "bout/petsclib.hxx"

#include <petscksp.h>

#include <array>
#include <vector>

class LaplaceShiftedMap;

namespace {
const RegisterLaplace<LaplaceShiftedMap> registerlaplaceshiftedmap(LAPLACE_SHIFTEDMAP);
}

/// Solves
///
///     D / C * Div(C Grad_perp x) + A x = b
///
/// on a list of cells with the `shiftedmap` parallel transform whose grid
/// gives every face a coefficient (`xmap_inner_coef` and so on, see
/// `ShiftedMetricMap`). A, C and D do not depend on z, so the Fourier modes
/// in z separate. For each mode the cells are coupled through their faces:
///
/// - the faces towards the inner and outer radial neighbour, at the same z;
/// - the faces towards the neighbours along the magnetic field, which are in
///   general not normal to the flux surfaces. For the mode without variation
///   in z these carry the whole gradient perpendicular to the field. For the
///   other modes they carry its part across the flux surfaces
///   (`xmap_forward_radial_coef`, `xmap_backward_radial_coef`) between the
///   cell and its neighbour at the toroidal angle the field line reaches,
///   which is a phase factor for a Fourier mode;
/// - for the modes that vary in z, the direction across the field within
///   the flux surface is the z direction: - k_z^2 g33 x;
/// - with the stencils of the correction for skewed faces in the grid
///   (`xmap_<side>_skew_<k>_x`, `_y`, `_w`, `_wr`, `_dzeta`, see
///   zoidberg.shiftedmap.recast_faces), a face also takes the difference of
///   the field between its two ends: for the mode without
///   variation the weights `_w`, as Div_a_Grad_perp_FCI_shiftedmap without
///   its bound (the solve is linear), and for the other modes on the faces
///   along the field the weights `_wr` of the radial part, each cell at the
///   toroidal angle (`_dzeta`) the field line reaches.
///
/// Every processor gets the data of all, and the modes are shared out among
/// the processors: each factorises one sparse matrix for each of its modes
/// when the coefficients change and solves with the factors.
///
/// Radial boundary cells (`xmap_boundary`): by default the solution is zero
/// on the boundary face. With INVERT_SET the value in x0's boundary cell is
/// the value on the boundary face, as in BOUT++'s other Laplacians: the
/// boundary cell mirrors the cell through it. With INVERT_AC_GRAD (modes that vary in z) or INVERT_DC_GRAD (the
/// mode that does not) there is no gradient across the face: the boundary
/// cell has the value of the cell it bounds, also where it is in the stencil
/// of a skewed face. The inner
/// boundary flags act on core and private-flux boundary cells, the outer
/// flags on scrape-off-layer boundary cells.
class LaplaceShiftedMap : public Laplacian {
public:
  LaplaceShiftedMap(Options* opt = nullptr, CELL_LOC loc = CELL_CENTRE,
                    Mesh* mesh_in = nullptr, Solver* solver = nullptr);
  ~LaplaceShiftedMap() override;
  LaplaceShiftedMap(const LaplaceShiftedMap&) = delete;
  LaplaceShiftedMap(LaplaceShiftedMap&&) = delete;
  LaplaceShiftedMap& operator=(const LaplaceShiftedMap&) = delete;
  LaplaceShiftedMap& operator=(LaplaceShiftedMap&&) = delete;

  using Laplacian::setCoefA;
  using Laplacian::setCoefC;
  using Laplacian::setCoefD;
  using Laplacian::setCoefEx;
  using Laplacian::setCoefEz;
  void setCoefA(const Field2D& val) override {
    A = val;
    changed = true;
  }
  void setCoefC(const Field2D& val) override {
    C = val;
    changed = true;
  }
  void setCoefD(const Field2D& val) override {
    D = val;
    changed = true;
  }
  void setCoefEx(const Field2D& UNUSED(val)) override {
    throw BoutException("LaplaceShiftedMap does not have Ex coefficient");
  }
  void setCoefEz(const Field2D& UNUSED(val)) override {
    throw BoutException("LaplaceShiftedMap does not have Ez coefficient");
  }

  using Laplacian::solve;
  FieldPerp solve(const FieldPerp& UNUSED(b)) override {
    throw BoutException("LaplaceShiftedMap couples the whole list of cells: "
                        "use the Field3D version of solve");
  }
  Field3D solve(const Field3D& b) override { return solve(b, zeroFrom(b)); }
  Field3D solve(const Field3D& b, const Field3D& x0) override;

private:
  /// Values of the cells of all processors, in the order of the global cell
  /// number (global x * global ny + global y), on every processor
  std::vector<BoutReal> gather(const Field2D& f) const;
  /// The same for every z: [cell * nz + z]
  std::vector<BoutReal> gather(const Field3D& f) const;
  /// Does this processor solve this mode?
  bool mine(int mode) const { return (mode % nproc) == rank; }
  /// Factorises the matrix of each mode of this processor
  void factorise();
  /// Is there no gradient across the boundary face of a cell of this kind?
  bool noGradient(int kind, int mode) const;
  /// Does a boundary cell of this kind keep its value in x0?
  bool keepsValue(int kind) const;
  /// The cell a boundary cell bounds, -1 if none
  int boundedCell(int v) const {
    return (neighbour[1][v] >= 0) ? neighbour[1][v] : neighbour[0][v];
  }

  Field2D A, C, D;
  bool changed{true};

  PetscLib lib;
  int rank{0};
  int nproc{1};
  int ncells{0}; ///< Cells of all processors, with boundary cells and padding
  int nz{0};
  int nmodes{0};
  BoutReal zlength{0.0};
  std::vector<int> counts;        ///< Cells of each processor
  std::vector<int> displacements; ///< and where they start in the gathered buffers
  std::vector<int> cell_of;       ///< Global cell number of each gathered cell
  std::vector<int> own_cells;     ///< Global cell number of this processor's cells

  /// Sides of a cell: inner, outer, forward, backward
  std::array<std::vector<int>, 4> neighbour;   ///< global cell number, -1 if none
  std::array<std::vector<BoutReal>, 4> whole;  ///< coefficient, mode without variation
  std::array<std::vector<BoutReal>, 4> radial; ///< coefficient, the other modes
  std::array<std::vector<BoutReal>, 4> angle;  ///< toroidal angle to the neighbour
  /// A cell of the stencil of a skewed face and its weights
  struct SkewEntry {
    int cell;        ///< global cell number
    BoutReal whole;  ///< weight for the mode without variation in z
    BoutReal radial; ///< weight for the other modes
    BoutReal angle;  ///< toroidal angle to the cell along the field line
  };
  std::array<std::vector<std::vector<SkewEntry>>, 4> skew; ///< [side][cell]
  std::vector<BoutReal> volume;                ///< J dx dy
  std::vector<BoutReal> g33;
  std::vector<int> kind;   ///< xmap_boundary: 0 for a cell of the domain
  std::vector<int> row_of; ///< Number among the cells of the domain, -1 if not one
  std::vector<int> domain; ///< Global cell number of each cell of the domain
  std::vector<BoutReal> Ag, Cg, Dg; ///< The coefficients of all cells

  std::vector<Mat> matrices;
  std::vector<KSP> solvers;
  Vec rhs{nullptr};
  Vec solution{nullptr};
};

#endif // BOUT_HAS_PETSC

#endif // BOUT_LAPLACE_SHIFTEDMAP_H
