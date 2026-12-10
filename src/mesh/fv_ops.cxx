#include "bout/fv_ops.hxx"
#include "parallel/fci_comm.hxx"
#include "bout/fv_ops_impl.hxx"

#include "bout/assert.hxx"
#include "bout/bout_types.hxx"
#include "bout/boutcomm.hxx"
#include "bout/boutexception.hxx"
#include "bout/build_config.hxx"
#include "bout/constants.hxx"
#include "bout/coordinates.hxx"
#include "bout/dcomplex.hxx"
#include "bout/fft.hxx"
#include "bout/field2d.hxx"
#include "bout/field3d.hxx"
#include "bout/globals.hxx"
#include "bout/msg_stack.hxx"
#include "bout/options.hxx"
#include "bout/output.hxx"
#include "bout/paralleltransform.hxx"
#include "bout/region.hxx"
#include "bout/utils.hxx"
#include <bout/yboundary_regions.hxx>
#if BOUT_HAS_PETSC
#include "bout/petsc_interface.hxx"
#include "bout/petsc_operators.hxx"
#include <mpi.h>
#include <petscmat.h>
#include <petscvec.h>
#endif

#include <algorithm>
#include <array>
#include <functional>
#include <limits>
#include <map>
#include <math.h>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace {
template <class T>
struct Slices {
  T c;
  T up;
  T down;
  Slices(bool use_slices, const T& field)
      : c(use_slices ? field : toFieldAligned(field)), up(use_slices ? field.yup() : c),
        down(use_slices ? field.ydown() : c) {}
};
template <class T>
Slices<T> makeslices(bool use_slices, const T& field) {
  return Slices<T>(use_slices, field);
}
} // namespace

namespace FV {

namespace {
/// The Y and Z fluxes of Div_a_Grad_perp, from values along the magnetic field
template <class Metric>
Field3D divAGradPerpYZ(const Slices<Field3D>& f_slice, const Slices<Field3D>& a_slice,
                       const Slices<Metric>& g23, const Slices<Metric>& g_23,
                       const Slices<Metric>& J, const Slices<Metric>& dy,
                       const Slices<Metric>& dz, const Slices<Metric>& Bxy,
                       const Metric& g33, bool y_derivatives, bool fci);
} // namespace

Field3D Div_a_Grad_perp(const Field3D& a, const Field3D& f) {
  ASSERT2(a.getLocation() == f.getLocation());

  Mesh* mesh = a.getMesh();

  Field3D result{zeroFrom(f)};

  Coordinates* coord = f.getCoordinates();

  // Flux in x

  const int xs = mesh->xstart - 1;
  const int xe = mesh->xend;
  if (xs >= 0) {
    for (int i = xs; i <= xe; i++) {
      for (int j = mesh->ystart; j <= mesh->yend; j++) {
        for (int k = mesh->zstart; k <= mesh->zend; k++) {
          // Calculate flux from i to i+1

          const BoutReal fout = 0.5 * (a(i, j, k) + a(i + 1, j, k))
                                * (coord->J(i, j, k) * coord->g11(i, j, k)
                                   + coord->J(i + 1, j, k) * coord->g11(i + 1, j, k))
                                * (f(i + 1, j, k) - f(i, j, k))
                                / (coord->dx(i, j, k) + coord->dx(i + 1, j, k));

          result(i, j, k) += fout / (coord->dx(i, j, k) * coord->J(i, j, k));
          result(i + 1, j, k) -= fout / (coord->dx(i + 1, j, k) * coord->J(i + 1, j, k));
        }
      }
    }
  } else {
    ASSERT1(mesh->xend == 0);
  }

  const bool fci = f.hasParallelSlices() && a.hasParallelSlices();

  if (bout::build::use_metric_3d and fci) {
    // 3D Metric, need yup/ydown fields.
    // Requires previous communication of metrics
    // -- should insert communication here?
    if (!coord->g23().hasParallelSlices() || !coord->g_23().hasParallelSlices()
        || !coord->dy().hasParallelSlices() || !coord->dz().hasParallelSlices()
        || !coord->Bxy().hasParallelSlices() || !coord->J().hasParallelSlices()) {
      throw BoutException("metrics have no yup/down!");
    }
  }

  // A singleton global Y mesh has no Y derivatives, even if guards exist.
  const bool y_derivatives = mesh->GlobalNy > 1;
  ASSERT1(!y_derivatives || mesh->ystart > 0);

  // Y fluxes and the mixed part of the Z flux require Y derivatives.

  // Fields containing values along the magnetic field

  // Values on this y slice (centre).
  // This is needed because toFieldAligned may modify the field
  const auto f_slice = makeslices(fci, f);
  const auto a_slice = makeslices(fci, a);

  // Only in 3D case with FCI do the metrics have parallel slices
  const bool metric_fci = fci and bout::build::use_metric_3d;
  const auto g23 = makeslices(metric_fci, coord->g23());
  const auto g_23 = makeslices(metric_fci, coord->g_23());
  const auto J = makeslices(metric_fci, coord->J());
  const auto dy = makeslices(metric_fci, coord->dy());
  const auto dz = makeslices(metric_fci, coord->dz());
  const auto Bxy = makeslices(metric_fci, coord->Bxy());

  const Field3D yzresult = divAGradPerpYZ(f_slice, a_slice, g23, g_23, J, dy, dz, Bxy,
                                          coord->g33(), y_derivatives, fci);

  // Check if we need to transform back
  if (fci) {
    result += yzresult;
  } else {
    result += fromFieldAligned(yzresult);
  }

  return result;
}

namespace {
template <class Metric>
Field3D divAGradPerpYZ(const Slices<Field3D>& f_slice, const Slices<Field3D>& a_slice,
                       const Slices<Metric>& g23, const Slices<Metric>& g_23,
                       const Slices<Metric>& J, const Slices<Metric>& dy,
                       const Slices<Metric>& dz, const Slices<Metric>& Bxy,
                       const Metric& g33, bool y_derivatives, bool fci) {
  // Result of the Y and Z fluxes
  Field3D yzresult(0.0, f_slice.c.getMesh());
  if (!fci) {
    yzresult.setDirectionY(YDirectionType::Aligned);
  }

  // Y flux
  if (y_derivatives) {
    BOUT_FOR(i, yzresult.getRegion("RGN_NOBNDRY")) {
      auto ikp = i.zp();
      auto ikm = i.zm();
      {
        const BoutReal coef = 0.5
                              * (g_23.c[i] / SQ(J.c[i] * Bxy.c[i])
                                 + g_23.up[i.yp()] / SQ(J.up[i.yp()] * Bxy.up[i.yp()]));

        // Calculate Z derivative at y boundary
        const BoutReal dfdz = 0.5
                              * (f_slice.c[ikp] - f_slice.c[ikm] + f_slice.up[ikp.yp()]
                                 - f_slice.up[ikm.yp()])
                              / (dz.c[i] + dz.up[i.yp()]);

        // Y derivative
        const BoutReal dfdy =
            2. * (f_slice.up[i.yp()] - f_slice.c[i]) / (dy.up[i.yp()] + dy.c[i]);

        const BoutReal fout = 0.25 * (a_slice.c[i] + a_slice.up[i.yp()])
                              * (J.c[i] * g23.c[i] + J.up[i.yp()] * g23.up[i.yp()])
                              * (dfdz - coef * dfdy);

        yzresult[i] += fout / (dy.c[i] * J.c[i]);
      }
      {
        // Calculate flux between j and j-1
        const BoutReal coef =
            0.5
            * (g_23.c[i] / SQ(J.c[i] * Bxy.c[i])
               + g_23.down[i.ym()] / SQ(J.down[i.ym()] * Bxy.down[i.ym()]));

        const BoutReal dfdz = 0.5
                              * (f_slice.c[ikp] - f_slice.c[ikm] + f_slice.down[ikp.ym()]
                                 - f_slice.down[ikm.ym()])
                              / (dz.c[i] + dz.down[i.ym()]);

        const BoutReal dfdy =
            2. * (f_slice.c[i] - f_slice.down[i.ym()]) / (dy.c[i] + dy.down[i.ym()]);

        const BoutReal fout = 0.25 * (a_slice.c[i] + a_slice.down[i.ym()])
                              * (J.c[i] * g23.c[i] + J.down[i.ym()] * g23.down[i.ym()])
                              * (dfdz - coef * dfdy);

        yzresult[i] -= fout / (dy.c[i] * J.c[i]);
      }
    }
  }

  // Z flux exists independently of Y guards or Y derivatives.
  BOUT_FOR(i, yzresult.getRegion("RGN_NOBNDRY")) {
    const auto ikm = i.zm();
    const auto ikp = i.zp();

    const BoutReal cell_area = J.c[i] * dz.c[i];
    const BoutReal coef =
        y_derivatives ? g_23.c[i] / (dy.up[i.yp()] + (2. * dy.c[i]) + dy.down[i.ym()])
                            / SQ(J.c[i] * Bxy.c[i])
                      : 0.0;
    const BoutReal f_slice_coeff =
        y_derivatives ? f_slice.up[i.yp()] - f_slice.down[i.ym()] : 0.0;

    {
      // Flux between k+1 and k
      const BoutReal y_correction =
          y_derivatives
              ? coef * (f_slice_coeff + f_slice.up[ikp.yp()] - f_slice.down[ikp.ym()])
              : 0.0;

      const BoutReal fout =
          0.25 * (a_slice.c[i] + a_slice.c[ikp])
          * ((J.c[i] * g33[i]) + (J.c[ikp] * g33[ikp]))
          * (((f_slice.c[ikp] - f_slice.c[i]) / dz.c[i]) - y_correction);

      yzresult[i] += fout / cell_area;
    }
    {
      // Flux between k and k-1
      const BoutReal y_correction =
          y_derivatives
              ? coef * (f_slice_coeff + f_slice.up[ikm.yp()] - f_slice.down[ikm.ym()])
              : 0.0;

      const BoutReal fout =
          0.25 * (a_slice.c[i] + a_slice.c[ikm])
          * ((J.c[i] * g33[i]) + (J.c[ikm] * g33[ikm]))
          * (((f_slice.c[i] - f_slice.c[ikm]) / dz.c[ikm]) - y_correction);

      yzresult[i] -= fout / cell_area;
    }
  }
  return yzresult;
}
} // namespace

Field3D Div_par_K_Grad_par(const Field3DParallel& Kin, const Field3DParallel& fin,
                           bool bndry_flux) {

  ASSERT2(Kin.getLocation() == fin.getLocation());

  const Mesh* mesh = Kin.getMesh();

  const bool use_parallel_slices = (Kin.hasParallelSlices() && fin.hasParallelSlices());

  const auto& K = use_parallel_slices ? Kin : toFieldAligned(Kin, "RGN_NOX");
  const auto& f = use_parallel_slices ? fin : toFieldAligned(fin, "RGN_NOX");

  Field3D result{zeroFrom(f)};

  // K and f fields in yup and ydown directions
  const auto& Kup = use_parallel_slices ? Kin.yup() : K;
  const auto& Kdown = use_parallel_slices ? Kin.ydown() : K;
  const auto& fup = use_parallel_slices ? fin.yup() : f;
  const auto& fdown = use_parallel_slices ? fin.ydown() : f;

  const Coordinates* coord = fin.getCoordinates();
  const auto& yboundary = coord->getYBoundary();

  BOUT_FOR(i, result.getRegion("RGN_NOBNDRY")) {
    // Calculate flux at upper surface

    if (bndry_flux
        || (not K.isFci()
            and (mesh->periodicY(i.x()) || !mesh->lastY(i.x()) || (i.y() != mesh->yend)))
        or (K.isFci() and yboundary.contains<+1>(i))) {
      const auto iyp = i.yp();
      const BoutReal c = 0.5 * (K[i] + Kup[iyp]); // K at the upper boundary
      const BoutReal J = 0.5 * (coord->J()[i] + coord->J()[iyp]); // Jacobian at boundary
      const BoutReal g_22 = 0.5 * (coord->g_22()[i] + coord->g_22()[iyp]);

      const BoutReal gradient =
          2. * (fup[iyp] - f[i]) / (coord->dy()[i] + coord->dy()[iyp]);

      const BoutReal flux = c * J * gradient / g_22;

      result[i] += flux / (coord->dy()[i] * coord->J()[i]);
    }

    // Calculate flux at lower surface
    if (bndry_flux
        || (not K.isFci()
            and (mesh->periodicY(i.x()) || !mesh->firstY(i.x())
                 || (i.y() != mesh->ystart)))
        or (K.isFci() and yboundary.contains<-1>(i))) {
      const auto iym = i.ym();
      const BoutReal c = 0.5 * (K[i] + Kdown[iym]); // K at the lower boundary
      const BoutReal J = 0.5 * (coord->J()[i] + coord->J()[iym]); // Jacobian at boundary

      const BoutReal g_22 = 0.5 * (coord->g_22()[i] + coord->g_22()[iym]);

      const BoutReal gradient =
          2. * (f[i] - fdown[iym]) / (coord->dy()[i] + coord->dy()[iym]);

      const BoutReal flux = c * J * gradient / g_22;

      result[i] -= flux / (coord->dy()[i] * coord->J()[i]);
    }
  }

  if (!use_parallel_slices) {
    // Shifted to field aligned coordinates, so need to shift back
    result = fromFieldAligned(result, "RGN_NOBNDRY");
  }

  return result;
}

Field3D D4DY4(const Field3D& d_in, const Field3D& f_in) {
  ASSERT1_FIELDS_COMPATIBLE(d_in, f_in);

  const Mesh* mesh = d_in.getMesh();

  Coordinates* coord = f_in.getCoordinates();

  ASSERT2(d_in.getDirectionY() == f_in.getDirectionY());
  const bool are_unaligned = ((d_in.getDirectionY() == YDirectionType::Standard)
                              and (f_in.getDirectionY() == YDirectionType::Standard));

  // Convert to field aligned coordinates
  Field3D d = are_unaligned ? toFieldAligned(d_in, "RGN_NOX") : d_in;
  Field3D f = are_unaligned ? toFieldAligned(f_in, "RGN_NOX") : f_in;

  Field3D result{zeroFrom(f)};

  for (int i = mesh->xstart; i <= mesh->xend; i++) {
    // Check for boundaries
    const bool yperiodic = mesh->periodicY(i);
    const bool has_upper_boundary = !yperiodic && mesh->lastY(i);
    const bool has_lower_boundary = !yperiodic && mesh->firstY(i);

    // Always calculate fluxes at upper Y cell boundary
    const int ystart =
        has_lower_boundary
            ? mesh->ystart
            : // Don't calculate flux from boundary mesh->ystart-1 into domain
            mesh->ystart - 1; // Calculate flux from last guard cell into domain

    const int yend = has_upper_boundary
                         ? mesh->yend - 1
                         : // Don't calculate flux from mesh->yend into boundary
                         mesh->yend;

    for (int j = ystart; j <= yend; j++) {
      for (int k = mesh->zstart; k <= mesh->zend; k++) {
        const BoutReal dy3 = SQ(coord->dy(i, j, k)) * coord->dy(i, j, k);
        // 3rd derivative at upper boundary

        const BoutReal d3fdy3 =
            (f(i, j + 2, k) - 3. * f(i, j + 1, k) + 3. * f(i, j, k) - f(i, j - 1, k))
            / dy3;

        const BoutReal flux = 0.5 * (d(i, j, k) + d(i, j + 1, k))
                              * (coord->J(i, j, k) + coord->J(i, j + 1, k)) * d3fdy3;

        result(i, j, k) += flux / (coord->J(i, j, k) * coord->dy(i, j, k));
        result(i, j + 1, k) -= flux / (coord->J(i, j + 1, k) * coord->dy(i, j + 1, k));
      }
    }
  }

  // Convert result back to non-aligned coordinates
  return are_unaligned ? fromFieldAligned(result, "RGN_NOBNDRY") : result;
}

Field3D D4DY4_Index(const Field3D& f_in, bool bndry_flux) {
  const Mesh* mesh = f_in.getMesh();

  // Convert to field aligned coordinates
  const bool is_unaligned = (f_in.getDirectionY() == YDirectionType::Standard);
  Field3D f = is_unaligned ? toFieldAligned(f_in, "RGN_NOX") : f_in;

  Field3D result{zeroFrom(f)};

  Coordinates* coord = f_in.getCoordinates();

  for (int i = mesh->xstart; i <= mesh->xend; i++) {
    const bool yperiodic = mesh->periodicY(i);

    const bool has_upper_boundary = !yperiodic && mesh->lastY(i);
    const bool has_lower_boundary = !yperiodic && mesh->firstY(i);

    for (int j = mesh->ystart; j <= mesh->yend; j++) {

      // Right boundary

      if (bndry_flux || (j != mesh->yend) || !has_upper_boundary) {
        // Calculate the fluxes

        if (j != mesh->yend || !has_upper_boundary) {

          for (int k = mesh->zstart; k <= mesh->zend; k++) {
            // Right boundary common factors
            const BoutReal common_factor = 0.25
                                           * (coord->dy(i, j, k) + coord->dy(i, j + 1, k))
                                           * (coord->J(i, j, j) + coord->J(i, j + 1, k));

            const BoutReal factor_rc =
                common_factor / (coord->J(i, j, k) * coord->dy(i, j, k));
            const BoutReal factor_rp =
                common_factor / (coord->J(i, j + 1, k) * coord->dy(i, j + 1, k));

            // Not on domain boundary
            // 3rd derivative at right cell boundary

            const BoutReal d3fdx3 = (f(i, j + 2, k) - (3. * f(i, j + 1, k))
                                     + (3. * f(i, j, k)) - f(i, j - 1, k));

            result(i, j, k) += d3fdx3 * factor_rc;
            result(i, j + 1, k) -= d3fdx3 * factor_rp;
          }
        } else {
          // At a domain boundary
          // Use a one-sided difference formula

          for (int k = mesh->zstart; k <= mesh->zend; k++) {
            // Right boundary common factors
            const BoutReal common_factor = 0.25
                                           * (coord->dy(i, j, k) + coord->dy(i, j + 1, k))
                                           * (coord->J(i, j, j) + coord->J(i, j + 1, k));

            const BoutReal factor_rc =
                common_factor / (coord->J(i, j, k) * coord->dy(i, j, k));
            const BoutReal factor_rp =
                common_factor / (coord->J(i, j + 1, k) * coord->dy(i, j + 1, k));

            const BoutReal d3fdx3 =
                -(((16. / 5) * 0.5 * (f(i, j + 1, k) + f(i, j, k))) // Boundary value f_b
                  - (6. * f(i, j, k))                               // f_0
                  + (4. * f(i, j - 1, k))                           // f_1
                  - ((6. / 5) * f(i, j - 2, k))                     // f_2
                );

            result(i, j, k) += d3fdx3 * factor_rc;
            result(i, j + 1, k) -= d3fdx3 * factor_rp;
          }
        }
      }

      // Left cell boundary

      if (bndry_flux || (j != mesh->ystart) || !has_lower_boundary) {
        // Calculate the fluxes

        if (j != mesh->ystart || !has_lower_boundary) {
          for (int k = mesh->zstart; k <= mesh->zend; k++) {
            const BoutReal common_factor = 0.25
                                           * (coord->dy(i, j, k) + coord->dy(i, j + 1, k))
                                           * (coord->J(i, j, k) + coord->J(i, j - 1, k));

            const BoutReal factor_lc =
                common_factor / (coord->J(i, j, k) * coord->dy(i, j, k));
            const BoutReal factor_lm =
                common_factor / (coord->J(i, j - 1, k) * coord->dy(i, j - 1, k));

            // Not on a domain boundary
            const BoutReal d3fdx3 = (f(i, j + 1, k) - (3. * f(i, j, k))
                                     + (3. * f(i, j - 1, k)) - f(i, j - 2, k));

            result(i, j, k) -= d3fdx3 * factor_lc;
            result(i, j - 1, k) += d3fdx3 * factor_lm;
          }
        } else {
          // On a domain (Y) boundary
          for (int k = mesh->zstart; k <= mesh->zend; k++) {
            const BoutReal common_factor = 0.25
                                           * (coord->dy(i, j, k) + coord->dy(i, j + 1, k))
                                           * (coord->J(i, j, k) + coord->J(i, j - 1, k));

            const BoutReal factor_lc =
                common_factor / (coord->J(i, j, k) * coord->dy(i, j, k));
            const BoutReal factor_lm =
                common_factor / (coord->J(i, j - 1, k) * coord->dy(i, j - 1, k));
            const BoutReal d3fdx3 =
                -((-(16. / 5) * 0.5 * (f(i, j - 1, k) + f(i, j, k))) // Boundary value f_b
                  + (6. * f(i, j, k))                                // f_0
                  - (4. * f(i, j + 1, k))                            // f_1
                  + ((6. / 5) * f(i, j + 2, k))                      // f_2
                );

            result(i, j, k) -= d3fdx3 * factor_lc;
            result(i, j - 1, k) += d3fdx3 * factor_lm;
          }
        }
      }
    }
  }

  // Convert result back to non-aligned coordinates
  return is_unaligned ? fromFieldAligned(result, "RGN_NOBNDRY") : result;
}

void communicateFluxes(Field3D& f) {
  Mesh* mesh = f.getMesh();

  // Use X=0 as temporary buffer
  if (mesh->xstart != 2) {
    throw BoutException("communicateFluxes: Sorry!");
  }

  const int size = mesh->LocalNy * mesh->LocalNz;
  comm_handle xin = nullptr;
  comm_handle xout = nullptr;
  // Cache results to silence spurious compiler warning about xin,
  // xout possibly being uninitialised when used
  const bool not_first = mesh->periodicX || !mesh->firstX();
  const bool not_last = mesh->periodicX || !mesh->lastX();

  if (not_first) {
    xin = mesh->irecvXIn(f(0, 0), size, 0);
  }
  if (not_last) {
    xout = mesh->irecvXOut(f(mesh->LocalNx - 1, 0), size, 1);
  }
  // Send X=1 values
  if (not_first) {
    mesh->sendXIn(f(1, 0), size, 1);
  }
  if (not_last) {
    mesh->sendXOut(f(mesh->LocalNx - 2, 0), size, 0);
  }
  // Wait
  if (not_first) {
    mesh->wait(xin);
    // Add to cells
    for (int y = mesh->ystart; y <= mesh->yend; y++) {
      for (int z = mesh->zstart; z <= mesh->zend; z++) {
        f(2, y, z) += f(0, y, z);
      }
    }
  }
  if (not_last) {
    mesh->wait(xout);
    // Add to cells
    for (int y = mesh->ystart; y <= mesh->yend; y++) {
      for (int z = mesh->zstart; z <= mesh->zend; z++) {
        f(mesh->LocalNx - 3, y, z) += f(mesh->LocalNx - 1, y, z);
      }
    }
  }
}

Field3D Div_Perp_Lap(const Field3D& a, const Field3D& f, CELL_LOC outloc) {

  Field3D result = 0.0;

  //////////////////////////////////////////
  // X-Z diffusion
  //
  //            Z
  //            |
  //
  //     o --- gU --- o
  //     |     nU     |
  //     |            |
  //    gL nL      nR gR    -> X
  //     |            |
  //     |     nD     |
  //     o --- gD --- o
  //
  Coordinates* coords = a.getCoordinates(outloc);
  const Mesh* mesh = f.getMesh();

  for (int i = mesh->xstart; i <= mesh->xend; i++) {
    for (int j = mesh->ystart; j <= mesh->yend; j++) {
      for (int k = 0; k < mesh->LocalNz; k++) {

        // wrap k-index around as Z is (currently) periodic.
        const int kp = (k + 1) % (mesh->LocalNz);
        const int km = (k - 1 + mesh->LocalNz) % (mesh->LocalNz);

        // Calculate gradients on cell faces -- assumes constant grid spacing

        const BoutReal gR =
            ((coords->g11(i, j, k) + coords->g11(i + 1, j, k))
             * (f(i + 1, j, k) - f(i, j, k))
             / (coords->dx(i + 1, j, k) + coords->dx(i, j, k)))
            + (0.5 * (coords->g13(i, j, k) + coords->g13(i + 1, j, k))
               * (f(i + 1, j, kp) - f(i + 1, j, km) + f(i, j, kp) - f(i, j, km))
               / (4. * coords->dz(i, j, k)));

        const BoutReal gL =
            ((coords->g11(i - 1, j, k) + coords->g11(i, j, k))
             * (f(i, j, k) - f(i - 1, j, k))
             / (coords->dx(i - 1, j, k) + coords->dx(i, j, k)))
            + (0.5 * (coords->g13(i - 1, j, k) + coords->g13(i, j, k))
               * (f(i - 1, j, kp) - f(i - 1, j, km) + f(i, j, kp) - f(i, j, km))
               / (4 * coords->dz(i, j, k)));

        const BoutReal gD =
            (coords->g13(i, j, k)
             * (f(i + 1, j, km) - f(i - 1, j, km) + f(i + 1, j, k) - f(i - 1, j, k))
             / (4. * coords->dx(i, j, k)))
            + (coords->g33(i, j, k) * (f(i, j, k) - f(i, j, km)) / coords->dz(i, j, k));

        const BoutReal gU =
            (coords->g13(i, j, k)
             * (f(i + 1, j, kp) - f(i - 1, j, kp) + f(i + 1, j, k) - f(i - 1, j, k))
             / (4. * coords->dx(i, j, k)))
            + (coords->g33(i, j, k) * (f(i, j, kp) - f(i, j, k)) / coords->dz(i, j, k));

        // Flow right
        BoutReal flux = gR * 0.25 * (coords->J(i + 1, j, k) + coords->J(i, j, k))
                        * (a(i + 1, j, k) + a(i, j, k));
        result(i, j, k) += flux / (coords->dx(i, j, k) * coords->J(i, j, k));

        // Flow left
        flux = gL * 0.25 * (coords->J(i - 1, j, k) + coords->J(i, j, k))
               * (a(i - 1, j, k) + a(i, j, k));
        result(i, j, k) -= flux / (coords->dx(i, j, k) * coords->J(i, j, k));

        // Flow up
        flux = gU * 0.25 * (coords->J(i, j, k) + coords->J(i, j, kp))
               * (a(i, j, k) + a(i, j, kp));
        result(i, j, k) += flux / (coords->dz(i, j, k) * coords->J(i, j, k));

        // Flow down
        flux = gD * 0.25 * (coords->J(i, j, km) + coords->J(i, j, k))
               * (a(i, j, km) + a(i, j, k));
        result(i, j, k) += flux / (coords->dz(i, j, k) * coords->J(i, j, k));
      }
    }
  }

  return result;
}

// Explicit instantiations of flux-limited finite volume methods
template Field3D Div_par_fvv<Upwind>(const Field3D& f_in, const Field3D& v_in,
                                     const Field3D& wave_speed_in, bool fixflux,
                                     bool reconstruct);
template Field3D Div_par<Upwind>(const Field3D& f_in, const Field3D& v_in,
                                 const Field3D& wave_speed_in, bool fixflux);
template Field3D Div_f_v<Upwind>(const Field3D& n_in, const Vector3D& v, bool bndry_flux);
template Field3D Div_par_mod<Upwind>(const Field3D& f_in, const Field3D& v_in,
                                     const Field3D& wave_speed_in, Field3D& flow_ylow,
                                     bool fixflux, bool dissipative, bool reconstruct);
template Field3D Div_par_fvv_heating<Upwind>(const Field3D& f_in, const Field3D& v_in,
                                             const Field3D& wave_speed_in,
                                             Field3D& flow_ylow, bool fixflux);
template Field3D Div_a_Grad_perp_limit<Upwind>(const Field3D& a, const Field3D& g,
                                               const Field3D& f);

template Field3D Div_par_fvv<Fromm>(const Field3D& f_in, const Field3D& v_in,
                                    const Field3D& wave_speed_in, bool fixflux,
                                    bool reconstruct);
template Field3D Div_par<Fromm>(const Field3D& f_in, const Field3D& v_in,
                                const Field3D& wave_speed_in, bool fixflux);
template Field3D Div_f_v<Fromm>(const Field3D& n_in, const Vector3D& v, bool bndry_flux);
template Field3D Div_par_mod<Fromm>(const Field3D& f_in, const Field3D& v_in,
                                    const Field3D& wave_speed_in, Field3D& flow_ylow,
                                    bool fixflux, bool dissipative, bool reconstruct);
template Field3D Div_par_fvv_heating<Fromm>(const Field3D& f_in, const Field3D& v_in,
                                            const Field3D& wave_speed_in,
                                            Field3D& flow_ylow, bool fixflux);
template Field3D Div_a_Grad_perp_limit<Fromm>(const Field3D& a, const Field3D& g,
                                              const Field3D& f);

template Field3D Div_par_fvv<MinMod>(const Field3D& f_in, const Field3D& v_in,
                                     const Field3D& wave_speed_in, bool fixflux,
                                     bool reconstruct);
template Field3D Div_par<MinMod>(const Field3D& f_in, const Field3D& v_in,
                                 const Field3D& wave_speed_in, bool fixflux);
template Field3D Div_f_v<MinMod>(const Field3D& n_in, const Vector3D& v, bool bndry_flux);
template Field3D Div_par_mod<MinMod>(const Field3D& f_in, const Field3D& v_in,
                                     const Field3D& wave_speed_in, Field3D& flow_ylow,
                                     bool fixflux, bool dissipative, bool reconstruct);
template Field3D Div_par_fvv_heating<MinMod>(const Field3D& f_in, const Field3D& v_in,
                                             const Field3D& wave_speed_in,
                                             Field3D& flow_ylow, bool fixflux);
template Field3D Div_a_Grad_perp_limit<MinMod>(const Field3D& a, const Field3D& g,
                                               const Field3D& f);

template Field3D Div_par_fvv<MC>(const Field3D& f_in, const Field3D& v_in,
                                 const Field3D& wave_speed_in, bool fixflux,
                                 bool reconstruct);
template Field3D Div_par<MC>(const Field3D& f_in, const Field3D& v_in,
                             const Field3D& wave_speed_in, bool fixflux);
template Field3D Div_f_v<MC>(const Field3D& n_in, const Vector3D& v, bool bndry_flux);
template Field3D Div_par_mod<MC>(const Field3D& f_in, const Field3D& v_in,
                                 const Field3D& wave_speed_in, Field3D& flow_ylow,
                                 bool fixflux, bool dissipative, bool reconstruct);
template Field3D Div_par_fvv_heating<MC>(const Field3D& f_in, const Field3D& v_in,
                                         const Field3D& wave_speed_in, Field3D& flow_ylow,
                                         bool fixflux);
template Field3D Div_a_Grad_perp_limit<MC>(const Field3D& a, const Field3D& g,
                                           const Field3D& f);

template Field3D Div_par_fvv<Superbee>(const Field3D& f_in, const Field3D& v_in,
                                       const Field3D& wave_speed_in, bool fixflux,
                                       bool reconstruct);
template Field3D Div_par<Superbee>(const Field3D& f_in, const Field3D& v_in,
                                   const Field3D& wave_speed_in, bool fixflux);
template Field3D Div_f_v<Superbee>(const Field3D& n_in, const Vector3D& v,
                                   bool bndry_flux);
template Field3D Div_par_mod<Superbee>(const Field3D& f_in, const Field3D& v_in,
                                       const Field3D& wave_speed_in, Field3D& flow_ylow,
                                       bool fixflux, bool dissipative, bool reconstruct);
template Field3D Div_par_fvv_heating<Superbee>(const Field3D& f_in, const Field3D& v_in,
                                               const Field3D& wave_speed_in,
                                               Field3D& flow_ylow, bool fixflux);
template Field3D Div_a_Grad_perp_limit<Superbee>(const Field3D& a, const Field3D& g,
                                                 const Field3D& f);

template Field3D Div_par_fvv<VanAlbada>(const Field3D& f_in, const Field3D& v_in,
                                        const Field3D& wave_speed_in, bool fixflux,
                                        bool reconstruct);
template Field3D Div_par<VanAlbada>(const Field3D& f_in, const Field3D& v_in,
                                    const Field3D& wave_speed_in, bool fixflux);
template Field3D Div_f_v<VanAlbada>(const Field3D& n_in, const Vector3D& v,
                                    bool bndry_flux);
template Field3D Div_par_mod<VanAlbada>(const Field3D& f_in, const Field3D& v_in,
                                        const Field3D& wave_speed_in, Field3D& flow_ylow,
                                        bool fixflux, bool dissipative, bool reconstruct);
template Field3D Div_par_fvv_heating<VanAlbada>(const Field3D& f_in, const Field3D& v_in,
                                                const Field3D& wave_speed_in,
                                                Field3D& flow_ylow, bool fixflux);
template Field3D Div_a_Grad_perp_limit<VanAlbada>(const Field3D& a, const Field3D& g,
                                                  const Field3D& f);

template Field3D Div_par_fvv<VanAlbadaSmooth>(const Field3D& f_in, const Field3D& v_in,
                                              const Field3D& wave_speed_in, bool fixflux,
                                              bool reconstruct);
template Field3D Div_par<VanAlbadaSmooth>(const Field3D& f_in, const Field3D& v_in,
                                          const Field3D& wave_speed_in, bool fixflux);
template Field3D Div_f_v<VanAlbadaSmooth>(const Field3D& n_in, const Vector3D& v,
                                          bool bndry_flux);
template Field3D Div_par_mod<VanAlbadaSmooth>(const Field3D& f_in, const Field3D& v_in,
                                              const Field3D& wave_speed_in,
                                              Field3D& flow_ylow, bool fixflux,
                                              bool dissipative, bool reconstruct);
template Field3D Div_par_fvv_heating<VanAlbadaSmooth>(const Field3D& f_in,
                                                      const Field3D& v_in,
                                                      const Field3D& wave_speed_in,
                                                      Field3D& flow_ylow, bool fixflux);
template Field3D Div_a_Grad_perp_limit<VanAlbadaSmooth>(const Field3D& a,
                                                        const Field3D& g,
                                                        const Field3D& f);

template Field3D Div_par_fvv<WENO3>(const Field3D& f_in, const Field3D& v_in,
                                    const Field3D& wave_speed_in, bool fixflux,
                                    bool reconstruct);
template Field3D Div_par<WENO3>(const Field3D& f_in, const Field3D& v_in,
                                const Field3D& wave_speed_in, bool fixflux);
template Field3D Div_f_v<WENO3>(const Field3D& n_in, const Vector3D& v, bool bndry_flux);
template Field3D Div_par_mod<WENO3>(const Field3D& f_in, const Field3D& v_in,
                                    const Field3D& wave_speed_in, Field3D& flow_ylow,
                                    bool fixflux, bool dissipative, bool reconstruct);
template Field3D Div_par_fvv_heating<WENO3>(const Field3D& f_in, const Field3D& v_in,
                                            const Field3D& wave_speed_in,
                                            Field3D& flow_ylow, bool fixflux);
template Field3D Div_a_Grad_perp_limit<WENO3>(const Field3D& a, const Field3D& g,
                                              const Field3D& f);

namespace {
/// Argument checks of Div_a_Grad_perp_FCI::apply; one fresh flow field per term
void prepareBatch(const std::vector<Div_a_Grad_perp_FCI::Term>& terms,
                  std::vector<Field3D>* flow_x, std::vector<Field3D>* flow_z) {
  if ((flow_x == nullptr) != (flow_z == nullptr)) {
    throw BoutException("Div_a_Grad_perp_FCI::apply: pass both flow vectors or none");
  }
  for (const auto& term : terms) {
    if (term.f == nullptr) {
      throw BoutException("Div_a_Grad_perp_FCI::apply: term without f");
    }
  }
  if (flow_x != nullptr) {
    flow_x->assign(terms.size(), Field3D{});
    flow_z->assign(terms.size(), Field3D{});
  }
}
} // namespace

std::vector<Field3D> Div_a_Grad_perp_FCI::apply(const std::vector<Term>& terms,
                                                std::vector<Field3D>* flow_x,
                                                std::vector<Field3D>* flow_z,
                                                bool upwinding) const {
  prepareBatch(terms, flow_x, flow_z);
  std::vector<Field3D> result;
  result.reserve(terms.size());
  for (std::size_t i = 0; i < terms.size(); ++i) {
    const auto& term = terms[i];
    if (flow_x != nullptr) {
      result.push_back((*this)(term.a, *term.f, (*flow_x)[i], (*flow_z)[i], upwinding));
    } else {
      result.push_back((*this)(term.a, *term.f, upwinding));
    }
  }
  return result;
}

std::map<Mesh*, std::weak_ptr<Div_a_Grad_perp_FCI>>
    Div_a_Grad_perp_FCI_structured::op_cache;
std::map<Mesh*, std::weak_ptr<Div_a_Grad_perp_FCI>>
    Div_a_Grad_perp_FCI_unstructured::op_cache;
std::map<Mesh*, std::weak_ptr<Div_a_Grad_perp_FCI>>
    Div_a_Grad_perp_FCI_shiftedmap::op_cache;

namespace {
const ShiftedMetricMap* radialMap(Mesh* mesh) {
  const auto* map = dynamic_cast<const ShiftedMetricMap*>(
      &mesh->getCoordinates()->getParallelTransform());
  return (map != nullptr and map->hasRadialNeighbours()) ? map : nullptr;
}
} // namespace

bool Div_a_Grad_perp_FCI_shiftedmap::available(Mesh* mesh) {
  return radialMap(mesh) != nullptr;
}

std::shared_ptr<Div_a_Grad_perp_FCI>
Div_a_Grad_perp_FCI_shiftedmap::create(Mesh* mesh, BoutReal rho_s0) {
  if (auto search = op_cache.find(mesh); search != op_cache.end()) {
    if (std::shared_ptr<Div_a_Grad_perp_FCI> spt = search->second.lock()) {
      return spt;
    }
  }
  auto dagp = std::make_shared<Div_a_Grad_perp_FCI_shiftedmap>(mesh, rho_s0);
  op_cache[mesh] = dagp;
  return dagp;
}

Div_a_Grad_perp_FCI_shiftedmap::Div_a_Grad_perp_FCI_shiftedmap(Mesh* mesh,
                                                               BoutReal rho_s0)
    : mesh(mesh) {
  const auto* map = radialMap(mesh);
  ASSERT0(map != nullptr);
  const Coordinates* coord = mesh->getCoordinates();
  if (mesh->sourceHasVar("xmap_inner_coef")) {
    // Cells of any shape: a transmissibility for each face [m per radian]
    for (const auto* side : {"inner", "outer", "forward", "backward"}) {
      Field2D coef{mesh};
      const std::string name = fmt::format("xmap_{}_coef", side);
      if (mesh->get(coef, name, 0.0, false) != 0) {
        throw BoutException("shiftedmap: the grid file has xmap_inner_coef but not {}",
                            name);
      }
      face_coefs.emplace_back(Field3D{coef} / rho_s0);
    }
    // Correction for skewed faces: the face's coefficient times the
    // difference of the field between the two ends of each face, from the
    // cells around them at the same z
    skew = std::make_unique<FaceEnds>(mesh, "w", false, 1.0 / rho_s0);
    if (skew->empty()) {
      skew.reset();
    } else {
      auto& options = Options::root()["mesh"]["paralleltransform"];
      skew_limit = options["skew_limit"]
                       .doc("Bound of the correction for skewed faces, relative to "
                            "the two-point flow. 0 switches the correction off")
                       .withDefault(1.0);
      skew_smooth = options["skew_smooth"]
                        .doc("Allowance of the bound for skewed faces where the "
                             "two-point flow is small, relative to the size of the "
                             "field (harmonic mean of |f| for positive fields)")
                        .withDefault(1.0);
      Field2D kind{mesh};
      mesh->get(kind, "xmap_boundary", 0.0, false);
      map->radialNeighbours(Field3D{kind}, to_boundary_inner, to_boundary_outer);
    }
    return;
  }
  Field3D unused;
  map->radialNeighbours(Field3D{coord->J() * coord->g11()}, Jg11_inner, Jg11_outer);
  map->radialNeighbours(Field3D{coord->dx()}, dx_inner, dx_outer);
  map->radialNeighbours(Field3D{coord->dy() * coord->dz()}, dydz_inner, unused);
  // The metric along the field: the neighbouring cells' own, by the map
  auto& transform = mesh->getCoordinates()->getParallelTransform();
  g23 = coord->g23();
  g_23 = coord->g_23();
  J = coord->J();
  dy = coord->dy();
  dz = coord->dz();
  Bxy = coord->Bxy();
  for (auto* metric : {&g23, &g_23, &J, &dy, &dz, &Bxy}) {
    transform.calcParallelSlices(*metric);
  }
}

Div_a_Grad_perp_FCI_shiftedmap::~Div_a_Grad_perp_FCI_shiftedmap() = default;

Field3D Div_a_Grad_perp_FCI_shiftedmap::operator()(const Field3D& a, const Field3D& f,
                                                   Field3D& flow_xlow, Field3D& flow_zlow,
                                                   bool upwinding) const {
  flow_xlow = zeroFrom(f);
  flow_zlow = zeroFrom(f);
  return apply(a, f, &flow_xlow, upwinding);
}

Field3D Div_a_Grad_perp_FCI_shiftedmap::operator()(const Field3D& a, const Field3D& f,
                                                   bool upwinding) const {
  return apply(a, f, nullptr, upwinding);
}

Field3D Div_a_Grad_perp_FCI_shiftedmap::operator()(const Field3D& a, const Field3D& f,
                                                   Field3D* flow_xlow, bool upwinding,
                                                   Scale scale) const {
  if (flow_xlow != nullptr) {
    *flow_xlow = zeroFrom(f);
  }
  return apply(a, f, flow_xlow, upwinding, scale);
}

Field3D Div_a_Grad_perp_FCI_shiftedmap::apply(const Field3D& a_in, const Field3D& f_in,
                                              Field3D* flow_xlow, bool upwinding,
                                              Scale scale) const {
  ASSERT1_FIELDS_COMPATIBLE(a_in, f_in);
  if (not face_coefs.empty()) {
    return applyFaces(a_in, f_in, flow_xlow, upwinding, scale);
  }
  const auto* map = radialMap(mesh);
  Coordinates* coord = f_in.getCoordinates();

  // Y and Z fluxes of the field-aligned operator, from parallel slices that
  // hold the cells' own values at the targets: no flux through them
  Field3D a{a_in};
  Field3D f{f_in};
  coord->getParallelTransform().calcParallelSlices(a);
  coord->getParallelTransform().calcParallelSlices(f);
  Field3D result{divAGradPerpYZ(
      makeslices(true, f), makeslices(true, a), makeslices(true, g23),
      makeslices(true, g_23), makeslices(true, J), makeslices(true, dy),
      makeslices(true, dz), makeslices(true, Bxy), Field3D{coord->g33()}, true, true)};

  // X flux of the field-aligned operator through the radial neighbours
  Field3D a_inner;
  Field3D a_outer;
  Field3D f_inner;
  Field3D f_outer;
  map->radialNeighbours(a_in, a_inner, a_outer);
  map->radialNeighbours(f_in, f_inner, f_outer);
  const auto& g11 = coord->g11();
  const auto& dx = coord->dx();
  BOUT_FOR(i, f_in.getRegion("RGN_NOBNDRY")) {
    // With upwinding a is taken from the side with the larger f, where the
    // diffusive flux comes from; else it is the mean of the two cells
    if (map->hasOuter(i.x(), i.y())) {
      const BoutReal gradient = (J[i] * g11[i] + Jg11_outer[i]) * (f_outer[i] - f_in[i])
                                / (dx[i] + dx_outer[i]);
      const BoutReal fout =
          upwinding ? gradient * ((gradient > 0) ? a_outer[i] : a_in[i])
                    : 0.5 * (a_in[i] + a_outer[i]) * (J[i] * g11[i] + Jg11_outer[i])
                          * (f_outer[i] - f_in[i]) / (dx[i] + dx_outer[i]);
      result[i] += fout / (dx[i] * J[i]);
    }
    if (map->hasInner(i.x(), i.y())) {
      const BoutReal gradient = (Jg11_inner[i] + J[i] * g11[i]) * (f_in[i] - f_inner[i])
                                / (dx_inner[i] + dx[i]);
      const BoutReal fin =
          upwinding ? gradient * ((gradient > 0) ? a_in[i] : a_inner[i])
                    : 0.5 * (a_inner[i] + a_in[i]) * (Jg11_inner[i] + J[i] * g11[i])
                          * (f_in[i] - f_inner[i]) / (dx_inner[i] + dx[i]);
      result[i] -= fin / (dx[i] * J[i]);
      if (flow_xlow != nullptr) {
        (*flow_xlow)[i] = -1.0 * fin * dydz_inner[i];
      }
    }
  }
  return result;
}

Field3D Div_a_Grad_perp_FCI_shiftedmap::applyFaces(const Field3D& a, const Field3D& f,
                                                   Field3D* flow_xlow, bool upwinding,
                                                   Scale scale) const {
  const auto* map = radialMap(mesh);
  const Coordinates* coord = f.getCoordinates();

  // The values in the four neighbours, at the same z
  std::vector<Field3D> a_side(4);
  std::vector<Field3D> f_side(4);
  map->radialNeighbours(a, a_side[0], a_side[1]);
  map->radialNeighbours(f, f_side[0], f_side[1]);
  a_side[2] = map->neighbourAlongField(a, 1);
  a_side[3] = map->neighbourAlongField(a, -1);
  f_side[2] = map->neighbourAlongField(f, 1);
  f_side[3] = map->neighbourAlongField(f, -1);

  // Correction for skewed faces, from the cells around each face at the same
  // z, bounded as in the flat-cell form: C M / sqrt(M^2 + C^2), with M =
  // skew_limit sqrt(A^2 + (skew_smooth h T)^2), A the two-point term, T the
  // face's coefficient and h the size of f in the two cells (see Scale)
  const bool corrected = skew and scale != Scale::none;
  std::array<Field3D, 4> correction;
  if (corrected) {
    correction = (*skew)(f);
    for (std::size_t side = 0; side < 4; ++side) {
      BOUT_FOR_SERIAL(i, f.getRegion("RGN_NOBNDRY")) {
        const BoutReal raw = correction[side][i];
        if (raw == 0.0) {
          continue;
        }
        // Towards a boundary cell (the core face) as the flat-cell form: the
        // value on the face, which is the mean of the two, and the whole
        // coefficient of the face, which is twice that to the boundary cell
        const bool to_boundary =
            side < 2
            and (side == 0 ? to_boundary_inner : to_boundary_outer)[i] > 0.5;
        const BoutReal own = f[i];
        const BoutReal other =
            to_boundary ? 0.5 * (own + f_side[side][i]) : f_side[side][i];
        const BoutReal coef = (to_boundary ? 2.0 : 1.0) * face_coefs[side][i];
        const BoutReal size =
            (scale == Scale::positive)
                ? 2.0 * std::abs(own) * std::abs(other)
                      / (std::abs(own) + std::abs(other) + 1e-300)
                : (scale == Scale::logarithm ? 1.0
                                             : std::sqrt(0.5 * (SQ(own) + SQ(other))));
        const BoutReal bound =
            skew_limit
            * std::sqrt(SQ(coef * (other - own)) + SQ(skew_smooth * size * coef));
        correction[side][i] = raw * bound / std::sqrt(SQ(bound) + SQ(raw) + 1e-300);
      }
    }
  }

  Field3D result{zeroFrom(f)};
  const auto& J = coord->J();
  const auto& dx = coord->dx();
  const auto& dy = coord->dy();
  const auto& dz = coord->dz();
  BOUT_FOR(i, f.getRegion("RGN_NOBNDRY")) {
    BoutReal flow = 0.0;
    for (std::size_t side = 0; side < 4; ++side) {
      // Into the cell. With upwinding a is taken from the side with the
      // larger f, where the diffusive flux comes from
      const BoutReal gradient = face_coefs[side][i] * (f_side[side][i] - f[i])
                                + (corrected ? correction[side][i] : 0.0);
      const BoutReal into = upwinding
                                ? gradient * ((gradient > 0) ? a_side[side][i] : a[i])
                                : 0.5 * (a[i] + a_side[side][i]) * gradient;
      flow += into;
      if (side == 0 and flow_xlow != nullptr) {
        (*flow_xlow)[i] = into * dz[i];
      }
    }
    // The volume per radian
    result[i] = flow / (J[i] * dx[i] * dy[i]);
  }
  if (mesh->LocalNz > 1) {
    // Across the field in toroidal angle: each cell keeps a whole periodic
    // line in z, so this is the z flux of the field-aligned operator
    const auto& g33 = coord->g33();
    BOUT_FOR(i, f.getRegion("RGN_NOBNDRY")) {
      BoutReal flow = 0.0;
      for (const auto& [k, sign] : {std::pair{i.zp(), 1.0}, std::pair{i.zm(), -1.0}}) {
        const BoutReal step = (sign > 0) ? dz[i] : dz[k];
        const BoutReal gradient =
            0.5 * (J[i] * g33[i] + J[k] * g33[k]) * (f[k] - f[i]) / step;
        const BoutReal a_face =
            upwinding ? ((gradient > 0) ? a[k] : a[i]) : 0.5 * (a[i] + a[k]);
        flow += a_face * gradient;
      }
      result[i] += flow / (J[i] * dz[i]);
    }
  }
  return result;
}

FaceEnds::FaceEnds(Mesh* mesh, const std::string& weights, bool along_field,
                   BoutReal scale)
    : mesh(mesh), along_field(along_field) {
  const std::array<std::string, 4> sides{"inner", "outer", "forward", "backward"};
  for (std::size_t side = 0; side < sides.size(); ++side) {
    for (int k = 0;; ++k) {
      const std::string prefix = fmt::format("xmap_{}_skew_{}_", sides[side], k);
      if (not mesh->sourceHasVar(prefix + (weights.empty() ? "x" : weights))) {
        break;
      }
      if (not gather) {
        gather = std::make_unique<GlobalField3DAccess>(mesh);
        for (auto& cells : entries) {
          cells.resize(mesh->LocalNx * mesh->LocalNy);
        }
      }
      Field2D x{mesh};
      Field2D y{mesh};
      Field2D w{mesh};
      Field2D angle{0.0, mesh};
      mesh->get(x, prefix + "x", -1.0, false);
      mesh->get(y, prefix + "y", 0.0, false);
      if (weights.empty()) {
        w = 1.0;
      } else {
        mesh->get(w, prefix + weights, 0.0, false);
      }
      if (along_field) {
        mesh->get(angle, prefix + "dzeta", 0.0, false);
      }
      BOUT_FOR_SERIAL(i, mesh->getRegion2D("RGN_NOBNDRY")) {
        const auto gx = static_cast<int>(std::lround(x[i]));
        if (w[i] == 0.0 or gx < mesh->xstart or gx >= mesh->GlobalNx - mesh->xstart) {
          continue;
        }
        // Global y index with guard cells, as GlobalField3DAccess expects.
        // The whole column of the cell
        const auto gy = static_cast<int>(std::lround(y[i])) + mesh->ystart;
        for (int z = 0; z < mesh->LocalNz; ++z) {
          gather->request(gather->xyzglobal(gx, gy, z));
        }
        entries[side][i.ind].push_back(
            {gather->xyzglobal(gx, gy, 0).ind, w[i] * scale, angle[i]});
      }
    }
  }
}

FaceEnds::~FaceEnds() = default;

std::vector<std::vector<BoutReal>> FaceEnds::stencilValues(const Field3D& f) const {
  std::vector<std::vector<BoutReal>> result(mesh->LocalNx * mesh->LocalNy);
  if (not gather) {
    return result;
  }
  const auto values = gather->communicate(f);
  for (const auto& side : entries) {
    for (std::size_t cell = 0; cell < side.size(); ++cell) {
      for (const auto& entry : side[cell]) {
        result[cell].push_back(values[IndG3D(entry.column)]);
      }
    }
  }
  return result;
}

std::array<Field3D, 4> FaceEnds::operator()(const Field3D& f) const {
  std::array<Field3D, 4> sums;
  for (auto& sum : sums) {
    sum = zeroFrom(f);
  }
  if (not gather) {
    return sums;
  }
  const auto values = gather->communicate(f);
  const int nz = mesh->LocalNz;
  if (not along_field or nz == 1) {
    for (std::size_t side = 0; side < 4; ++side) {
      BOUT_FOR_SERIAL(i, f.getRegion("RGN_NOBNDRY")) {
        for (const auto& entry : entries[side][i.ind / nz]) {
          sums[side][i] += entry.weight * values[IndG3D(entry.column + i.z())];
        }
      }
    }
    return sums;
  }
  // Each cell's column shifted to the angle along the field line, as the
  // parallel slices are: in Fourier space, each column transformed once
  const BoutReal kwave = TWOPI / getUniform(f.getCoordinates()->zlength());
  std::map<int, std::vector<dcomplex>> modes;
  std::vector<BoutReal> column(nz);
  std::vector<dcomplex> sum(nz / 2 + 1);
  for (std::size_t side = 0; side < 4; ++side) {
    BOUT_FOR_SERIAL(i, mesh->getRegion2D("RGN_NOBNDRY")) {
      if (entries[side][i.ind].empty()) {
        continue;
      }
      std::fill(sum.begin(), sum.end(), dcomplex{0.0, 0.0});
      for (const auto& entry : entries[side][i.ind]) {
        auto [at, added] = modes.try_emplace(entry.column);
        if (added) {
          for (int z = 0; z < nz; ++z) {
            column[z] = values[IndG3D(entry.column + z)];
          }
          at->second.resize(nz / 2 + 1);
          rfft(column.data(), nz, at->second.data());
        }
        for (int m = 0; m <= nz / 2; ++m) {
          const BoutReal turn = m * kwave * entry.angle;
          sum[m] +=
              entry.weight * dcomplex{std::cos(turn), std::sin(turn)} * at->second[m];
        }
      }
      irfft(sum.data(), nz, &sums[side](i.x(), i.y(), 0));
    }
  }
  return sums;
}

bool ExBAdvectionShiftedMap::available(Mesh* mesh) {
  return radialMap(mesh) != nullptr and mesh->sourceHasVar("xmap_inner_exb");
}

ExBAdvectionShiftedMap::ExBAdvectionShiftedMap(Mesh* mesh, BoutReal length_unit,
                                               BoutReal field_unit)
    : mesh(mesh) {
  const auto* map = radialMap(mesh);
  if (map == nullptr) {
    throw BoutException("ExBAdvectionShiftedMap needs a mesh with the shiftedmap "
                        "parallel transform and radial neighbours");
  }
  // Which cells are radial boundary cells, seen from their neighbours
  Field2D boundary{0.0, mesh};
  mesh->get(boundary, "xmap_boundary", 0.0, false);
  at_boundary.resize(2);
  map->radialNeighbours(Field3D{boundary}, at_boundary[0], at_boundary[1]);
  // Where the field line ends, the neighbour along the field is the cell
  Field3D number{0.0, mesh};
  BOUT_FOR(i, number.getRegion("RGN_NOBNDRY")) {
    number[i] = 1.0 + (mesh->getGlobalXIndex(i.x()) * mesh->GlobalNy)
                + mesh->getGlobalYIndex(i.y());
  }
  for (const int y_offset : {1, -1}) {
    ended.emplace_back(zeroFrom(number));
    const Field3D other = map->neighbourAlongField(number, y_offset);
    BOUT_FOR(i, number.getRegion("RGN_NOBNDRY")) {
      ended.back()[i] = (other[i] == number[i]) ? 1.0 : 0.0;
    }
  }
  // Is the cell the forward neighbour of its backward neighbour?
  const Field3D forward_of_backward =
      map->neighbourAlongField(map->neighbourAlongField(number, 1), -1);
  backward_paired = zeroFrom(number);
  BOUT_FOR(i, number.getRegion("RGN_NOBNDRY")) {
    backward_paired[i] =
        (ended[1][i] == 0.0 and forward_of_backward[i] == number[i]) ? 1.0 : 0.0;
  }

  for (const auto* side : {"inner", "outer", "forward", "backward"}) {
    Field2D coef{mesh};
    const std::string name = fmt::format("xmap_{}_exb", side);
    if (mesh->get(coef, name, 0.0, false) != 0) {
      throw BoutException("ExBAdvectionShiftedMap: {} is not in the grid file", name);
    }
    // [length / field] in the units of the grid file
    coefs.emplace_back(Field3D{coef} * (field_unit / length_unit));
  }
  has_poloidal = mesh->sourceHasVar("xmap_inner_exb_poloidal");
  for (const auto* side : {"inner", "outer", "forward", "backward"}) {
    Field2D face{mesh};
    mesh->get(face, fmt::format("xmap_{}_face", side), 0.5, false);
    faces.emplace_back(face);
    if (has_poloidal) {
      Field2D coef{mesh};
      const std::string name = fmt::format("xmap_{}_exb_poloidal", side);
      if (mesh->get(coef, name, 0.0, false) != 0) {
        throw BoutException("ExBAdvectionShiftedMap: {} is not in the grid file", name);
      }
      poloidal_coefs.emplace_back(Field3D{coef} * (field_unit / length_unit));
    }
  }

  // The poloidal flows from the cells around the ends of the faces, each at
  // the angle along the field line to it, where the grid has them
  if (has_poloidal) {
    exb_ends = std::make_unique<FaceEnds>(mesh, "exb", true, field_unit / length_unit);
  }
  if (exb_ends and exb_ends->empty()) {
    exb_ends.reset();
  }
  if (exb_ends) {
    // Does the neighbour on each side have the flow through the same face?
    std::vector<Field3D> here(4);
    for (std::size_t side = 0; side < 4; ++side) {
      here[side] = Field3D{0.0, mesh};
      BOUT_FOR(i, here[side].getRegion("RGN_NOBNDRY")) {
        here[side][i] = exb_ends->has(side, i.ind / mesh->LocalNz) ? 1.0 : 0.0;
      }
    }
    exb_ends_there.resize(4);
    Field3D unused;
    map->radialNeighbours(here[1], exb_ends_there[0], unused);
    map->radialNeighbours(here[0], unused, exb_ends_there[1]);
    exb_ends_there[2] = map->neighbourAlongField(here[3], 1);
    exb_ends_there[3] = map->neighbourAlongField(here[2], -1);
  }

  // The flux of curl(b / B) through the faces, [length / field] as well
  Field2D along_z{mesh};
  has_curvature = (mesh->get(along_z, "curl_z", 0.0, false) == 0);
  if (has_curvature) {
    curl_z = Field3D{along_z} * (field_unit / length_unit);
    for (const auto* side : {"inner", "outer", "forward", "backward"}) {
      Field2D flux{mesh};
      const std::string name = fmt::format("xmap_{}_curl", side);
      if (mesh->get(flux, name, 0.0, false) != 0) {
        throw BoutException("ExBAdvectionShiftedMap: {} is not in the grid file", name);
      }
      curls.emplace_back(Field3D{flux} * (field_unit / length_unit));
    }
  }
}

ExBAdvectionShiftedMap::~ExBAdvectionShiftedMap() = default;

Field3D ExBAdvectionShiftedMap::operator()(
    const Field3D& n_in, const Field3D& f_in, bool boundary_flux, bool poloidal,
    const std::function<void(Stencil1D&)>& limiter) const {
  ASSERT1_FIELDS_COMPATIBLE(n_in, f_in);
  const auto* map = radialMap(mesh);
  const Coordinates* coord = n_in.getCoordinates();
  const auto& region = n_in.getRegion("RGN_NOBNDRY");
  poloidal = poloidal and has_poloidal;

  // The neighbours of each cell on its four sides, those along the field at
  // the angle the field line reaches. A cell without a neighbour gets its
  // own values, also at a target, where the slices may hold a boundary value
  const auto neighbours = [&](Field3D f, bool across, bool along) {
    std::vector<Field3D> side(4);
    if (across) {
      map->radialNeighbours(f, side[0], side[1]);
    }
    if (along) {
      if (not f.hasParallelSlices()) {
        f.calcParallelSlices();
      }
      side[2] = emptyFrom(f);
      side[3] = emptyFrom(f);
      BOUT_FOR(i, region) {
        side[2][i] = (ended[0][i] != 0.0) ? f[i] : f.yup()[i.yp()];
        side[3][i] = (ended[1][i] != 0.0) ? f[i] : f.ydown()[i.ym()];
      }
    }
    return side;
  };
  const Field3D& n = n_in;
  const Field3D& f = f_in;
  const auto n_side = neighbours(n, true, true);
  const auto f_side = neighbours(f, true, true);

  // Half the difference of n between two opposite faces of a cell: towards
  // the outer neighbour, the forward neighbour and in z. The neighbours
  // count as if at twice the distance of the face on their side
  const bool second_order = static_cast<bool>(limiter);
  std::vector<Field3D> half(3);
  std::vector<std::vector<Field3D>> half_side(2);
  if (second_order) {
    for (auto& slope : half) {
      slope = emptyFrom(n);
    }
    BOUT_FOR(i, region) {
      const auto at = [&](std::size_t side) {
        return n[i] + (2.0 * faces[side][i] * (n_side[side][i] - n[i]));
      };
      Stencil1D across;
      across.c = n[i];
      across.m = at(0);
      across.p = at(1);
      limiter(across);
      half[0][i] = 0.5 * (across.R - across.L);
      Stencil1D along;
      along.c = n[i];
      along.m = at(3);
      along.p = at(2);
      limiter(along);
      half[1][i] = 0.5 * (along.R - along.L);
      Stencil1D around;
      around.c = n[i];
      around.m = n[i.zm()];
      around.p = n[i.zp()];
      limiter(around);
      half[2][i] = 0.5 * (around.R - around.L);
    }
    half_side[0] = neighbours(half[0], true, false);
    half_side[1] = neighbours(half[1], false, true);
  }

  // The difference of the potential between the two ends of a face: along
  // the field for the faces on flux surfaces, across the flux surfaces for
  // the faces the field crosses
  std::vector<Field3D> ends(2);
  std::vector<std::vector<Field3D>> ends_side(2);
  if (poloidal) {
    ends[0] = emptyFrom(f);
    ends[1] = emptyFrom(f);
    BOUT_FOR(i, region) {
      const auto on_face = [&](std::size_t side) {
        return f[i] + (faces[side][i] * (f_side[side][i] - f[i]));
      };
      ends[0][i] = on_face(2) - on_face(3);
      ends[1][i] = on_face(1) - on_face(0);
    }
    ends_side[0] = neighbours(ends[0], true, false);
    ends_side[1] = neighbours(ends[1], false, true);
  }

  // Where the grid has them, the poloidal flows from the cells around the
  // ends of the faces, each cell at the toroidal angle the field line from
  // this cell reaches. Those of the neighbour through the same face, with
  // the sign of the flow out of this cell
  const int nz = mesh->LocalNz;
  std::array<Field3D, 4> stencil;
  std::vector<Field3D> stencil_other(4);
  const bool stencils = poloidal and exb_ends;
  if (stencils) {
    stencil = (*exb_ends)(f);
    stencil_other[0] = -neighbours(stencil[1], true, false)[0];
    stencil_other[1] = -neighbours(stencil[0], true, false)[1];
    stencil_other[2] = -neighbours(stencil[3], false, true)[2];
    stencil_other[3] = -neighbours(stencil[2], false, true)[3];
  }

  // Outwards through each side: towards the outer and the forward neighbour
  // or against that direction
  const std::array<BoutReal, 4> towards{-1.0, 1.0, 1.0, -1.0};
  const auto& J = coord->J();
  const auto& dx = coord->dx();
  const auto& dy = coord->dy();
  const auto& dz = coord->dz();
  // Out of each cell through each side and in +z through its upper z face:
  // the flux of n and the flow of volume
  std::vector<Field3D> flux(4);
  std::vector<Field3D> flows(4);
  for (std::size_t side = 0; side < 4; ++side) {
    flux[side] = zeroFrom(n);
    flows[side] = zeroFrom(n);
  }
  Field3D flux_up{zeroFrom(n)};
  Field3D flow_up{zeroFrom(n)};
  Field3D curvature;
  if (has_curvature) {
    curvature = zeroFrom(n);
  }
  BOUT_FOR(i, region) {
    const auto zp = i.zp();
    const auto zm = i.zm();
    // The potential of the cell on its two z faces
    const BoutReal own_up = 0.5 * (f[i] + f[zp]);
    const BoutReal own_down = 0.5 * (f[i] + f[zm]);
    BoutReal up = 0.0;     // Flow in +z through the upper z face, per unit of n
    BoutReal up_all = 0.0; // The same with the radial boundary faces open
    for (std::size_t side = 0; side < 4; ++side) {
      const std::size_t direction = side / 2;
      const bool to_boundary = (side < 2) and (at_boundary[side][i] != 0.0);
      // No flux through a closed radial boundary face, but its flow counts
      // in the divergence of the flows below: otherwise the compression,
      // which has the face, would carry n through it
      const bool closed_face = to_boundary and not boundary_flux;
      const BoutReal coef = coefs[side][i];
      const BoutReal poloidal_coef = poloidal ? poloidal_coefs[side][i] : 0.0;
      const bool from_stencil = stencils and exb_ends->has(side, i.ind / nz);
      if (coef == 0.0 and poloidal_coef == 0.0 and not from_stencil) {
        continue;
      }
      const Field3D& fs = f_side[side];
      // The potential on the face at the two z faces
      const BoutReal face_up = 0.25 * (f[i] + f[zp] + fs[i] + fs[zp]);
      const BoutReal face_down = 0.25 * (f[i] + f[zm] + fs[i] + fs[zm]);
      BoutReal flow = coef * (face_up - face_down);
      if (from_stencil) {
        const BoutReal own = stencil[side][i];
        const BoutReal other =
            (exb_ends_there[side][i] > 0.5) ? stencil_other[side][i] : own;
        flow += dz[i] * 0.5 * (own + other);
      } else if (poloidal) {
        // A radial boundary cell has no neighbours along the field
        const BoutReal own = ends[direction][i];
        const BoutReal other = to_boundary ? own : ends_side[direction][side][i];
        flow += dz[i] * poloidal_coef * 0.5 * (own + other);
      }
      BoutReal mine = n[i];
      BoutReal theirs = n_side[side][i];
      if (second_order) {
        mine += towards[side] * half[direction][i];
        theirs -= towards[side] * half_side[direction][side][i];
      }
      flux[side][i] = closed_face ? 0.0 : flow * ((flow > 0.0) ? mine : theirs);
      flows[side][i] = flow;
      up_all -= coef * (face_up - own_up);
      if (not closed_face) {
        up -= coef * (face_up - own_up);
      }
    }
    flow_up[i] = up_all;
    if (second_order) {
      flux_up[i] = up * ((up > 0.0) ? n[i] + half[2][i] : n[zp] - half[2][zp]);
    } else {
      flux_up[i] = up * ((up > 0.0) ? n[i] : n[zp]);
    }
    if (has_curvature) {
      // curl(b / B) . Grad(f) from the flux of curl(b / B) through the faces:
      // on the faces at this z the mean of the two cells (a radial boundary
      // cell holds the value on the boundary), and through the z faces curl_z
      curvature[i] = curl_z[i] * (own_up - own_down);
      for (std::size_t side = 0; side < 4; ++side) {
        const BoutReal through = curls[side][i];
        if (through == 0.0) {
          continue;
        }
        curvature[i] += dz[i] * through * 0.5 * (f[i] + f_side[side][i]);
      }
    }
  }

  // Through the backward face, where the cell is its backward neighbour's
  // forward neighbour: that cell's flux and flow, shifted to this cell's angle
  const Field3D flux_backward = neighbours(flux[2], false, true)[3];
  const Field3D flow_backward = neighbours(flows[2], false, true)[3];
  Field3D result{zeroFrom(n)};
  BOUT_FOR(i, region) {
    const bool paired = backward_paired[i] != 0.0;
    BoutReal out = flux[0][i] + flux[1][i] + flux[2][i]
                   + (paired ? -flux_backward[i] : flux[3][i]) + flux_up[i]
                   - flux_up[i.zm()];
    if (has_curvature) {
      // The divergence of the flows is not that of the E x B velocity.
      // Take it out, and put in curl(b / B) . Grad(f)
      const BoutReal volume_out = flows[0][i] + flows[1][i] + flows[2][i]
                                  + (paired ? -flow_backward[i] : flows[3][i])
                                  + flow_up[i] - flow_up[i.zm()];
      out += n[i] * (curvature[i] - volume_out);
    }
    result[i] = out / (J[i] * dx[i] * dy[i] * dz[i]);
  }
  return result;
}

std::shared_ptr<Div_a_Grad_perp_FCI>
Div_a_Grad_perp_FCI_structured::create(Mesh* mesh, BoutReal rho_s0) {
  if (auto search = Div_a_Grad_perp_FCI_structured::op_cache.find(mesh);
      search != Div_a_Grad_perp_FCI_structured::op_cache.end()) {
    if (std::shared_ptr<Div_a_Grad_perp_FCI> spt = search->second.lock()) {
      return spt;
    }
    output_warn.write("\tPreformance Warning: DIV_A_GRAD_PERP needs to be re-created!\n");
  }
  auto dagp = std::make_shared<Div_a_Grad_perp_FCI_structured>(*mesh);
  dagp->volume /= rho_s0 * rho_s0;
  Div_a_Grad_perp_FCI_structured::op_cache[mesh] = dagp;
  return dagp;
}

Div_a_Grad_perp_FCI_structured::Div_a_Grad_perp_FCI_structured(Mesh& mesh)
    : fac_XX(&mesh), fac_XZ(&mesh), fac_ZX(&mesh), fac_ZZ(&mesh), volume(&mesh) {
  ASSERT0(mesh.get(fac_XX, "dagp_fv_XX", 0.0, false) == 0);
  ASSERT0(mesh.get(fac_XZ, "dagp_fv_XZ", 0.0, false) == 0);
  ASSERT0(mesh.get(fac_ZX, "dagp_fv_ZX", 0.0, false) == 0);
  ASSERT0(mesh.get(fac_ZZ, "dagp_fv_ZZ", 0.0, false) == 0);
  ASSERT0(volume.hasParallelSlices() == false);
  ASSERT0(mesh.get(volume, "dagp_fv_volume", 0.0, false) == 0);
  ASSERT0(volume.hasParallelSlices() == false);
  volume.setRegion("RGN_NOBNDRY");
  if (!mesh.hasRegion3D("RGN_dapg_fv_xbndry")) {
    mesh.addRegion("RGN_dapg_fv_xbndry",
                   Region<>(mesh.xstart - 1, mesh.xstart - 1, mesh.ystart, mesh.yend,
                            mesh.zstart, mesh.zend, mesh.LocalNy, mesh.LocalNz));
  }
}

Field3D Div_a_Grad_perp_FCI_structured::operator()(const Field3D& a, const Field3D& f,
                                                   Field3D& flow_xlow, Field3D& flow_zlow,
                                                   bool upwinding) const {
  if (upwinding) {
    return operator()<true, true>(a, f, &flow_xlow, &flow_zlow);
  }
  return operator()<true, false>(a, f, &flow_xlow, &flow_zlow);
}

Field3D Div_a_Grad_perp_FCI_structured::operator()(const Field3D& a, const Field3D& f,
                                                   bool upwinding) const {
  if (upwinding) {
    return operator()<false, true>(a, f, nullptr, nullptr);
  }
  return operator()<false, false>(a, f, nullptr, nullptr);
}

template <bool extra, bool upwinding>
Field3D Div_a_Grad_perp_FCI_structured::operator()(const Field3D& a, const Field3D& f,
                                                   Field3D* flow_xlow,
                                                   Field3D* flow_zlow) const {
  auto result{zeroFrom(f)};
  ASSERT1_FIELDS_COMPATIBLE(a, f);
#if BOUT_HAS_OPENMP
  bool parallel = omp_get_max_threads() > 1;
#else
  bool parallel = false;
#endif
  if constexpr (extra) {
    flow_xlow->allocate();
    flow_zlow->allocate();
  }
  Field3D xtmp, ztmp;
  if (parallel and not extra) {
    xtmp = emptyFrom(f);
    flow_xlow = &xtmp;
    ztmp = emptyFrom(f);
    flow_zlow = &ztmp;
  }
  if (not parallel) {
    BOUT_FOR(i, f.getRegion("RGN_dapg_fv_xbndry")) {
      const auto xf = xflux<upwinding>(a, f, i);
      result[i.xp()] = xf;
      if constexpr (extra) {
        (*flow_xlow)[i.xp()] = xf;
      }
    }
    BOUT_FOR(i, f.getRegion("RGN_NOBNDRY")) {
      const auto xf = xflux<upwinding>(a, f, i);
      result[i.xp()] = xf;
      result[i] -= xf;
      if constexpr (extra) {
        (*flow_xlow)[i.xp()] = xf;
      }
      const auto zf = zflux<upwinding>(a, f, i);
      result[i.zp()] += zf;
      result[i] -= zf;
      if constexpr (extra) {
        (*flow_zlow)[i.zp()] = zf;
      }
    }
  } else {
    BOUT_FOR(i, f.getRegion("RGN_dapg_fv_xbndry")) {
      (*flow_xlow)[i] = xflux<upwinding>(a, f, i.xm());
      ;
    }
    BOUT_FOR(i, f.getRegion("RGN_NOBNDRY")) {
      (*flow_xlow)[i] = xflux<upwinding>(a, f, i.xm());
      (*flow_zlow)[i] = zflux<upwinding>(a, f, i.zm());
    }
    BOUT_FOR(i, f.getRegion("RGN_NOBNDRY")) {
      result[i] =
          (*flow_xlow)[i] - (*flow_xlow)[i.xm()] + (*flow_zlow)[i] - (*flow_zlow)[i.zm()];
    }
  }
  result.setRegion("RGN_NOBNDRY");
  if constexpr (extra) {
    flow_xlow->setRegion("RGN_NOBNDRY");
    flow_zlow->setRegion("RGN_NOBNDRY");
    *flow_xlow /= volume;
    *flow_zlow /= volume;
  }
  return result / volume;
}

template <bool upwinding>
inline BoutReal Div_a_Grad_perp_FCI_structured::xflux(const Field3D& a, const Field3D& f,
                                                      const Ind3D& i) const {
  const auto ixp = i.xp();
  const auto dx = f[ixp] - f[i];
  BoutReal av = BoutNaN;
  if constexpr (upwinding) {
    av = dx > 0 ? a[ixp] : a[i];
  } else {
    av = 0.5 * (a[i] + a[ixp]);
  };
  const auto dz = 0.5 * (f[i.zp()] - f[i.zm()] + f[i.zp().xp()] - f[i.zm().xp()]);
  return -((fac_XX[i] * dx) + (fac_XZ[i] * dz)) * av;
}

template <bool upwinding>
inline BoutReal Div_a_Grad_perp_FCI_structured::zflux(const Field3D& a, const Field3D& f,
                                                      const Ind3D& i) const {
  const auto izp = i.zp();
  const auto dz = f[izp] - f[i];
  BoutReal av = BoutNaN;
  if constexpr (upwinding) {
    av = dz > 0 ? a[izp] : a[i];
  } else {
    av = 0.5 * (a[i] + a[izp]);
  }
  const auto dx = 0.5 * (f[i.xp()] - f[i.xm()] + f[izp.xp()] - f[izp.xm()]);
  return -((fac_ZX[i] * dx) + (fac_ZZ[i] * dz)) * av;
}

#if BOUT_HAS_PETSC
struct Div_a_Grad_perp_FCI_unstructured::Impl {
  /// Keeps the shared cell-space mapping alive
  std::shared_ptr<PetscOperators> ops;
  PetscCellToFacePointOperator grad;
  PetscCellToFacePointOperator value;
  PetscFacePointToCellOperator div;
  /// Optional (grids written by zoidberg.unstructured): the nodes on either
  /// side of each face point, for upwinding
  std::optional<PetscCellToFacePointOperator> left;
  std::optional<PetscCellToFacePointOperator> right;
  /// Optional: cell average of the flux vector -a grad f (R and Z components)
  std::optional<PetscFacePointToCellOperator> flowR;
  std::optional<PetscFacePointToCellOperator> flowZ;

  /// Work vectors reused between calls (no PETSc allocations per call)
  struct Work {
    PetscCellVector a_cells, f_cells, cells_out;
    PetscFacePointVector grad_face, a_face, a_right, flux;
  };
  mutable std::optional<Work> work;

  Field3D apply(const Field3D& a, const Field3D& f, bool upwinding, Field3D* flow_R,
                Field3D* flow_Z) const {
    gradient(f);
    return fromGradient(a, f, upwinding, flow_R, flow_Z);
  }
  /// Face gradient of f, into work->grad_face
  void gradient(const Field3D& f) const;
  /// Div(a Grad_perp(f)) from the face gradient of f in work->grad_face
  Field3D fromGradient(const Field3D& a, const Field3D& f, bool upwinding,
                       Field3D* flow_R, Field3D* flow_Z) const;

  /// Batch calls without upwinding use the own kernel (applySinglePass)
  bool single_pass{true};

  /// Ghosted input vectors of the own kernel, four values per cell or face
  /// point (one vector per matrix: its ghosts are the matrix's off-rank
  /// columns). The matrix arrays themselves are read from PETSc at every
  /// call. The matrices are not modified after the constructor, so the
  /// kernel is made once.
  struct Kernel {
    /// All matrices MPIAIJ, flows with the columns of div; otherwise the
    /// batch call uses the PETSc path
    bool usable{false};
    bout::petsc::UniqueVec grad_in, value_in, div_in;
    /// Face gradients (four per face point) and matrix output (four per cell)
    std::vector<PetscScalar> face, out;
  };
  mutable std::optional<Kernel> kernel{};
  /// The kernel for the current matrices (made on first use)
  const Kernel& currentKernel() const;
  /// Batch call in one pass over each matrix for up to four terms
  std::vector<Field3D> applySinglePass(const std::vector<Term>& terms,
                                       std::vector<Field3D>* flow_x,
                                       std::vector<Field3D>* flow_z) const;
};

namespace {
int meshGetInt(Mesh* mesh, const std::string& name) {
  if (not mesh->sourceHasVar(name)) {
    throw BoutException("Div_a_Grad_perp_FCI_unstructured requires integer '{}'", name);
  }
  int result{0};
  mesh->get(result, name);
  return result;
}

/// Pack the evolving cells of a field into an existing cell-space vector
void packCellsInto(const PetscCellMappingPtr& mapping, const Field3D& f,
                   PetscCellVector& out) {
  BOUT_DO_PETSC(VecSet(out.raw(), 0.0));
  PetscScalar* x{nullptr};
  BOUT_DO_PETSC(VecGetArray(out.raw(), &x));
  mapping->mapLocalField([&](PetscInt row, const Ind3D& i) { x[row] = f[i]; });
  BOUT_DO_PETSC(VecRestoreArray(out.raw(), &x));
}

/// Unpack a cell-space vector into a field without parallel slices
Field3D unpackCells(const PetscCellVector& vec, const Field3D& prototype) {
  const auto mapping = std::static_pointer_cast<const PetscCellMapping>(vec.getMapping());
  Field3D result{zeroFrom(prototype)};
  const PetscScalar* x{nullptr};
  BOUT_DO_PETSC(VecGetArrayRead(vec.raw(), &x));
  mapping->mapLocalField([&](PetscInt row, const Ind3D& i) { result[i] = x[row]; });
  BOUT_DO_PETSC(VecRestoreArrayRead(vec.raw(), &x));
  return result;
}

// Own kernel of the batch call. Vectors hold four interleaved values per
// cell or face point (value k of row i at 4 i + k).
constexpr int interleave = 4;

/// CSR arrays of an MPIAIJ matrix as PETSc stores them: the local block and
/// the off-rank block, whose columns are the ghosts (garray) of the input
struct Blocks {
  PetscInt n_rows{0}, n_cols{0};
  const PetscInt *local_i{nullptr}, *local_j{nullptr};
  const PetscInt *offrank_i{nullptr}, *offrank_j{nullptr};
  const PetscScalar *local_a{nullptr}, *offrank_a{nullptr};
  const PetscInt* garray{nullptr};
  PetscInt n_ghosts{0};
};

Blocks blocksOf(Mat mat) {
  Blocks b;
  Mat local{nullptr};
  Mat offrank{nullptr};
  BOUT_DO_PETSC(MatMPIAIJGetSeqAIJ(mat, &local, &offrank, &b.garray));
  BOUT_DO_PETSC(MatGetLocalSize(local, &b.n_rows, &b.n_cols));
  PetscInt rows{0};
  BOUT_DO_PETSC(MatGetLocalSize(offrank, &rows, &b.n_ghosts));
  PetscScalar* a{nullptr};
  PetscMemType mtype{};
  BOUT_DO_PETSC(MatSeqAIJGetCSRAndMemType(local, &b.local_i, &b.local_j, &a, &mtype));
  b.local_a = a;
  BOUT_DO_PETSC(
      MatSeqAIJGetCSRAndMemType(offrank, &b.offrank_i, &b.offrank_j, &a, &mtype));
  b.offrank_a = a;
  return b;
}

/// Ghosted vector over the columns of a matrix, four values per column
bout::petsc::UniqueVec ghostedInput(Mat mat) {
  const Blocks b = blocksOf(mat);
  bout::petsc::UniqueVec x{new Vec{nullptr}};
  BOUT_DO_PETSC(VecCreateGhostBlock(BoutComm::get(), interleave, interleave * b.n_cols,
                                    PETSC_DECIDE, b.n_ghosts, b.garray, x.get()));
  return x;
}

/// Same input layout (columns and ghosts)
bool sameGhosts(Mat a, Mat b) {
  const Blocks x = blocksOf(a);
  const Blocks y = blocksOf(b);
  return x.n_cols == y.n_cols and x.n_ghosts == y.n_ghosts
         and std::equal(x.garray, x.garray + x.n_ghosts, y.garray);
}

/// Y[4 i + k] = sum_j A_ij X[4 j + k] for k < K. Each sum runs over the
/// local block, then the off-rank block (whose X follow the owned part),
/// in stored order.
template <int K>
void multiply(const Blocks& A, const PetscScalar* X, PetscScalar* Y) {
  const PetscScalar* X_ghost = X + static_cast<std::ptrdiff_t>(interleave) * A.n_cols;
  for (PetscInt i = 0; i < A.n_rows; ++i) {
    std::array<PetscScalar, K> sum{};
    for (PetscInt j = A.local_i[i]; j < A.local_i[i + 1]; ++j) {
      const PetscScalar* x = X + static_cast<std::ptrdiff_t>(interleave) * A.local_j[j];
      for (int k = 0; k < K; ++k) {
        sum[k] += A.local_a[j] * x[k];
      }
    }
    for (PetscInt j = A.offrank_i[i]; j < A.offrank_i[i + 1]; ++j) {
      const PetscScalar* x =
          X_ghost + static_cast<std::ptrdiff_t>(interleave) * A.offrank_j[j];
      for (int k = 0; k < K; ++k) {
        sum[k] += A.offrank_a[j] * x[k];
      }
    }
    for (int k = 0; k < K; ++k) {
      Y[(static_cast<std::ptrdiff_t>(interleave) * i) + k] = sum[k];
    }
  }
}

void multiply(int n_vectors, Mat mat, Vec x, PetscScalar* Y) {
  const Blocks A = blocksOf(mat);
  Vec local{nullptr};
  BOUT_DO_PETSC(VecGhostGetLocalForm(x, &local));
  const PetscScalar* X{nullptr};
  BOUT_DO_PETSC(VecGetArrayRead(local, &X));
  switch (n_vectors) {
  case 1:
    multiply<1>(A, X, Y);
    break;
  case 2:
    multiply<2>(A, X, Y);
    break;
  case 3:
    multiply<3>(A, X, Y);
    break;
  default:
    multiply<interleave>(A, X, Y);
  }
  BOUT_DO_PETSC(VecRestoreArrayRead(local, &X));
  BOUT_DO_PETSC(VecGhostRestoreLocalForm(x, &local));
}

/// Owned part of a ghosted vector: f(x); then the ghosts are updated
template <typename F>
void fillGhosted(Vec x, F f) {
  PetscScalar* p{nullptr};
  BOUT_DO_PETSC(VecGetArray(x, &p));
  f(p);
  BOUT_DO_PETSC(VecRestoreArray(x, &p));
  BOUT_DO_PETSC(VecGhostUpdateBegin(x, INSERT_VALUES, SCATTER_FORWARD));
  BOUT_DO_PETSC(VecGhostUpdateEnd(x, INSERT_VALUES, SCATTER_FORWARD));
}

/// Pack up to four fields into a ghosted cell vector and update its ghosts
void packGhosted(const PetscCellMappingPtr& mapping,
                 const std::vector<const Field3D*>& fields, Vec x) {
  fillGhosted(x, [&](PetscScalar* p) {
    std::fill(p, p + (interleave * mapping->localSize()), 0.0);
    for (std::size_t k = 0; k < fields.size(); ++k) {
      const Field3D& f = *fields[k];
      mapping->mapLocalField([&](PetscInt row, const Ind3D& i) {
        p[(static_cast<std::ptrdiff_t>(interleave) * row) + k] = f[i];
      });
    }
  });
}

/// Value k of each cell of an interleaved cell array as a field
Field3D unpackInterleaved(const PetscCellMappingPtr& mapping, const PetscScalar* x, int k,
                          const Field3D& prototype) {
  Field3D result{zeroFrom(prototype)};
  mapping->mapLocalField([&](PetscInt row, const Ind3D& i) {
    result[i] = x[(static_cast<std::ptrdiff_t>(interleave) * row) + k];
  });
  result.setRegion("RGN_NOBNDRY");
  return result;
}
} // namespace
#else
struct Div_a_Grad_perp_FCI_unstructured::Impl {};
#endif

std::shared_ptr<Div_a_Grad_perp_FCI>
Div_a_Grad_perp_FCI_unstructured::create(Mesh* mesh, BoutReal rho_s0) {
  if (auto search = Div_a_Grad_perp_FCI_unstructured::op_cache.find(mesh);
      search != Div_a_Grad_perp_FCI_unstructured::op_cache.end()) {
    if (std::shared_ptr<Div_a_Grad_perp_FCI> spt = search->second.lock()) {
      return spt;
    }
    output_warn.write("\tPreformance Warning: DIV_A_GRAD_PERP needs to be re-created!\n");
  }
  auto dagp = std::make_shared<Div_a_Grad_perp_FCI_unstructured>(mesh, rho_s0);
  Div_a_Grad_perp_FCI_unstructured::op_cache[mesh] = dagp;
  return dagp;
}

Div_a_Grad_perp_FCI_unstructured::~Div_a_Grad_perp_FCI_unstructured() = default;

#if BOUT_HAS_PETSC
Div_a_Grad_perp_FCI_unstructured::Div_a_Grad_perp_FCI_unstructured(Mesh* mesh,
                                                                   BoutReal rho_s0,
                                                                   bool single_pass) {
  auto ops = PetscOperators::Cache::get(mesh);
  const auto& cells = ops->cellMapping();

  // Each face point belongs to the rank that owns its owner cell
  const int n_facepoints = meshGetInt(mesh, "dagp_us_n_facepoints");
  std::vector<int> local_facepoints;
  {
    const auto owner = bout::petsc::readGridArray<int>(mesh, "dagp_us_facepoint_owner");
    if (static_cast<int>(owner.size()) != n_facepoints) {
      throw BoutException("dagp_us_facepoint_owner has {} entries, expected {}",
                          owner.size(), n_facepoints);
    }
    for (int fp = 0; fp < n_facepoints; ++fp) {
      if (cells->ownsStored(owner[fp])) {
        local_facepoints.push_back(fp);
      }
    }
  }
  // Same inode setting as the cell space (see PetscIndexMapping::noInodes)
  const auto faces = std::make_shared<const PetscFacePointMapping>(
      n_facepoints, local_facepoints, cells->noInodes());

  // Columns of the cell-space matrices are stored cell numbers; grids may
  // omit the parallel-boundary virtual cells (numbered last), so ncols can
  // be smaller than the cell space. Face-point columns must match exactly.
  // Each matrix has a row for every face point or cell (assembleFromCSR
  // would leave rows beyond the rows array empty), is a consistent CSR
  // matrix, and has its columns in [0, ncols). Only the rows of this rank are
  // read (readLocalCSR); all ranks fail together.
  // The matrices are made one at a time, so that the rows of only one are in
  // memory.
  const int n_cells = static_cast<int>(cells->globalSize());
  const auto read = [&](const std::string& name, int max_ncols, bool exact, int n_rows,
                        const std::string& n_rows_name,
                        const PetscIndexMapping& row_mapping) {
    const int ncols = meshGetInt(mesh, name + "_ncols");
    if (ncols > max_ncols or (exact and ncols != max_ncols)) {
      throw BoutException("{}_ncols = {} does not match the grid ({})", name, ncols,
                          max_ncols);
    }
    return bout::petsc::readLocalCSR(
        mesh, bout::petsc::CSRSpec{name, n_rows, n_rows_name, ncols, name + "_ncols"},
        row_mapping.localStoredIndices());
  };
  // Cells of the matrix -> face points
  const auto face_rows = [&](const std::string& name, int max_ncols, bool exact) {
    return PetscCellToFacePointOperator(
        faces, cells,
        read(name, max_ncols, exact, n_facepoints, "dagp_us_n_facepoints", *faces));
  };
  // Face points -> cells
  const auto cell_rows = [&](const std::string& name, int max_ncols, bool exact) {
    return PetscFacePointToCellOperator(
        cells, faces, read(name, max_ncols, exact, n_cells, "total_cells", *cells));
  };

  // The grid data are in metres; convert to normalised units as the
  // structured operator does (its volume is divided by rho_s0^2)
  impl = std::make_unique<Impl>(
      Impl{ops, face_rows("dagp_us_gradp", n_cells, false),
           face_rows("dagp_us_value", n_cells, false),
           cell_rows("dagp_us_div", n_facepoints, true) * SQ(rho_s0), std::nullopt,
           std::nullopt, std::nullopt, std::nullopt, std::nullopt});
  impl->single_pass = single_pass;

  if (mesh->sourceHasVar("dagp_us_left_rows")) {
    impl->left.emplace(face_rows("dagp_us_left", n_cells, false));
    impl->right.emplace(face_rows("dagp_us_right", n_cells, false));
  }
  if (mesh->sourceHasVar("dagp_us_flowR_rows")) {
    // Flux vector in normalised units: one length scale (rho_s0) fewer
    // than the divergence
    impl->flowR.emplace(cell_rows("dagp_us_flowR", n_facepoints, true) * rho_s0);
    impl->flowZ.emplace(cell_rows("dagp_us_flowZ", n_facepoints, true) * rho_s0);
  }
}

void Div_a_Grad_perp_FCI_unstructured::Impl::gradient(const Field3D& f) const {
  const auto& cells = ops->cellMapping();
  if (not work) {
    const auto faces =
        std::static_pointer_cast<const PetscFacePointMapping>(grad.outMapping());
    work.emplace(Work{PetscCellVector(cells), PetscCellVector(cells),
                      PetscCellVector(cells), PetscFacePointVector(faces),
                      PetscFacePointVector(faces), PetscFacePointVector(faces),
                      PetscFacePointVector(faces)});
  }
  packCellsInto(cells, f, work->f_cells);
  grad.apply(work->f_cells, work->grad_face);
}

Field3D Div_a_Grad_perp_FCI_unstructured::Impl::fromGradient(const Field3D& a,
                                                             const Field3D& f,
                                                             bool upwinding,
                                                             Field3D* flow_R,
                                                             Field3D* flow_Z) const {
  ASSERT1_FIELDS_COMPATIBLE(a, f);
  auto& w = *work;
  packCellsInto(ops->cellMapping(), a, w.a_cells);
  const auto& a_cells = w.a_cells;
  const auto& grad_face = w.grad_face;

  auto& a_face = w.a_face;
  if (upwinding) {
    if (not(left and right)) {
      throw BoutException("Upwinding on unstructured meshes needs dagp_us_left/right "
                          "in the grid file (regenerate with zoidberg.unstructured)");
    }
    // As in the structured operator, take a from the side with the larger f
    // (where the diffusive flux comes from). The face gradient S.grad f is
    // positive if f increases towards the right node. The value is the
    // reconstruction from the upwind side stored in the grid file
    // (dagp_us_left/right).
    left->apply(a_cells, a_face);
    right->apply(a_cells, w.a_right);
    const auto& a_right = w.a_right;
    PetscScalar* av{nullptr};
    const PetscScalar* ar{nullptr};
    const PetscScalar* gf{nullptr};
    BOUT_DO_PETSC(VecGetArray(a_face.raw(), &av));
    BOUT_DO_PETSC(VecGetArrayRead(a_right.raw(), &ar));
    BOUT_DO_PETSC(VecGetArrayRead(grad_face.raw(), &gf));
    PetscInt n_local{0};
    BOUT_DO_PETSC(VecGetLocalSize(a_face.raw(), &n_local));
    for (PetscInt i = 0; i < n_local; ++i) {
      if (gf[i] > 0) {
        av[i] = ar[i];
      }
    }
    BOUT_DO_PETSC(VecRestoreArray(a_face.raw(), &av));
    BOUT_DO_PETSC(VecRestoreArrayRead(a_right.raw(), &ar));
    BOUT_DO_PETSC(VecRestoreArrayRead(grad_face.raw(), &gf));
  } else {
    value.apply(a_cells, a_face);
  }
  auto& flux = w.flux;
  BOUT_DO_PETSC(VecPointwiseMult(flux.raw(), a_face.raw(), grad_face.raw()));

  if (flow_R != nullptr) {
    if (flowR and flowZ) {
      flowR->apply(flux, w.cells_out);
      *flow_R = unpackCells(w.cells_out, f);
      flowZ->apply(flux, w.cells_out);
      *flow_Z = unpackCells(w.cells_out, f);
    } else {
      *flow_R = zeroFrom(f);
      *flow_Z = zeroFrom(f);
    }
    flow_R->setRegion("RGN_NOBNDRY");
    flow_Z->setRegion("RGN_NOBNDRY");
  }
  div.apply(flux, w.cells_out);
  auto result = unpackCells(w.cells_out, f);
  result.setRegion("RGN_NOBNDRY");
  return result;
}

Field3D Div_a_Grad_perp_FCI_unstructured::operator()(const Field3D& a, const Field3D& f,
                                                     bool upwinding) const {
  return impl->apply(a, f, upwinding, nullptr, nullptr);
}

Field3D Div_a_Grad_perp_FCI_unstructured::operator()(const Field3D& a, const Field3D& f,
                                                     Field3D& flow_xlow,
                                                     Field3D& flow_zlow,
                                                     bool upwinding) const {
  return impl->apply(a, f, upwinding, &flow_xlow, &flow_zlow);
}

PetscCellOperator Div_a_Grad_perp_FCI_unstructured::coupling() const {
  return impl->div * (impl->grad + impl->value);
}

std::vector<Field3D> Div_a_Grad_perp_FCI_unstructured::apply(
    const std::vector<Term>& terms, std::vector<Field3D>* flow_x,
    std::vector<Field3D>* flow_z, bool upwinding) const {
  prepareBatch(terms, flow_x, flow_z);
  if (impl->single_pass and not upwinding and impl->currentKernel().usable) {
    return impl->applySinglePass(terms, flow_x, flow_z);
  }
  const std::size_t n = terms.size();
  // One gradient per distinct f, then the terms that share it, with the same
  // PETSc calls as operator() (bitwise the same results)
  std::vector<Field3D> result(n);
  std::vector<bool> done(n, false);
  for (std::size_t i = 0; i < n; ++i) {
    if (done[i]) {
      continue;
    }
    impl->gradient(*terms[i].f);
    for (std::size_t j = i; j < n; ++j) {
      if (not done[j] and terms[j].f == terms[i].f) {
        result[j] = impl->fromGradient(terms[j].a, *terms[j].f, upwinding,
                                       flow_x != nullptr ? &(*flow_x)[j] : nullptr,
                                       flow_z != nullptr ? &(*flow_z)[j] : nullptr);
        done[j] = true;
      }
    }
  }
  return result;
}

const Div_a_Grad_perp_FCI_unstructured::Impl::Kernel&
Div_a_Grad_perp_FCI_unstructured::Impl::currentKernel() const {
  std::vector<Mat> mats{grad.raw(), value.raw(), div.raw()};
  if (flowR and flowZ) {
    mats.push_back(flowR->raw());
    mats.push_back(flowZ->raw());
  }
  if (kernel) {
    return *kernel;
  }
  kernel.emplace();
  kernel->usable = true;
  for (Mat mat : mats) {
    PetscBool is_mpiaij{PETSC_FALSE};
    BOUT_DO_PETSC(PetscObjectTypeCompare(reinterpret_cast<PetscObject>(mat), MATMPIAIJ,
                                         &is_mpiaij));
    kernel->usable = kernel->usable and is_mpiaij == PETSC_TRUE;
  }
  // The flows read the fluxes with the ghosts of div (zoidberg writes div,
  // flowR and flowZ with one pattern)
  int usable = kernel->usable ? 1 : 0;
  for (std::size_t m = 3; usable == 1 and m < mats.size(); ++m) {
    usable = sameGhosts(div.raw(), mats[m]) ? 1 : 0;
  }
  // The same path on every rank
  MPI_Allreduce(MPI_IN_PLACE, &usable, 1, MPI_INT, MPI_MIN, BoutComm::get());
  kernel->usable = usable == 1;
  if (kernel->usable) {
    kernel->grad_in = ghostedInput(grad.raw());
    kernel->value_in = ghostedInput(value.raw());
    kernel->div_in = ghostedInput(div.raw());
    PetscInt n_facepoints{0};
    PetscInt n_cells{0};
    BOUT_DO_PETSC(MatGetLocalSize(grad.raw(), &n_facepoints, &n_cells));
    kernel->face.resize(static_cast<std::size_t>(interleave) * n_facepoints);
    kernel->out.resize(static_cast<std::size_t>(interleave) * n_cells);
  }
  return *kernel;
}

std::vector<Field3D> Div_a_Grad_perp_FCI_unstructured::Impl::applySinglePass(
    const std::vector<Term>& terms, std::vector<Field3D>* flow_x,
    std::vector<Field3D>* flow_z) const {
  const auto& cells = ops->cellMapping();
  auto& k = *kernel;
  const bool flows = flow_x != nullptr and flowR and flowZ;
  std::vector<Field3D> result(terms.size());
  // Up to four terms at a time: their f (each distinct f once) and a
  for (std::size_t first = 0; first < terms.size(); first += interleave) {
    const std::size_t n = std::min<std::size_t>(interleave, terms.size() - first);
    std::vector<const Field3D*> fs;
    std::vector<const Field3D*> as;
    std::array<int, interleave> f_index{};
    for (std::size_t t = 0; t < n; ++t) {
      const auto& term = terms[first + t];
      ASSERT1_FIELDS_COMPATIBLE(term.a, *term.f);
      const auto found = std::find(fs.begin(), fs.end(), term.f);
      f_index[t] = static_cast<int>(found - fs.begin());
      if (found == fs.end()) {
        fs.push_back(term.f);
      }
      as.push_back(&term.a);
    }
    const int n_terms = static_cast<int>(n);

    // Face gradients of the f, face values of the a, fluxes
    packGhosted(cells, fs, *k.grad_in);
    multiply(static_cast<int>(fs.size()), grad.raw(), *k.grad_in, k.face.data());
    packGhosted(cells, as, *k.value_in);
    fillGhosted(*k.div_in, [&](PetscScalar* flux) {
      multiply(n_terms, value.raw(), *k.value_in, flux);
      for (std::size_t i = 0; i < k.face.size(); i += interleave) {
        for (int t = 0; t < n_terms; ++t) {
          flux[i + t] *= k.face[i + f_index[t]];
        }
      }
    });

    // Divergence and flows of the fluxes
    const auto unpack = [&](Mat mat, Vec x, std::vector<Field3D>& out) {
      multiply(n_terms, mat, x, k.out.data());
      for (int t = 0; t < n_terms; ++t) {
        out[first + t] = unpackInterleaved(cells, k.out.data(), t, *terms[first + t].f);
      }
    };
    unpack(div.raw(), *k.div_in, result);
    if (flows) {
      unpack(flowR->raw(), *k.div_in, *flow_x);
      unpack(flowZ->raw(), *k.div_in, *flow_z);
    }
  }
  if (flow_x != nullptr and not flows) {
    for (std::size_t t = 0; t < terms.size(); ++t) {
      (*flow_x)[t] = zeroFrom(*terms[t].f);
      (*flow_z)[t] = zeroFrom(*terms[t].f);
      (*flow_x)[t].setRegion("RGN_NOBNDRY");
      (*flow_z)[t].setRegion("RGN_NOBNDRY");
    }
  }
  return result;
}
#else
Div_a_Grad_perp_FCI_unstructured::Div_a_Grad_perp_FCI_unstructured(
    [[maybe_unused]] Mesh* mesh, [[maybe_unused]] BoutReal rho_s0,
    [[maybe_unused]] bool single_pass) {
  throw BoutException("Compile BOUT++ with PETSc to run on unstructured meshes!");
}

Field3D
Div_a_Grad_perp_FCI_unstructured::operator()([[maybe_unused]] const Field3D& a,
                                             [[maybe_unused]] const Field3D& f,
                                             [[maybe_unused]] bool upwinding) const {
  throw BoutException("Compile BOUT++ with PETSc to run on unstructured meshes!");
}

Field3D Div_a_Grad_perp_FCI_unstructured::operator()(
    [[maybe_unused]] const Field3D& a, [[maybe_unused]] const Field3D& f,
    [[maybe_unused]] Field3D& flow_xlow, [[maybe_unused]] Field3D& flow_zlow,
    [[maybe_unused]] bool upwinding) const {
  throw BoutException("Compile BOUT++ with PETSc to run on unstructured meshes!");
}

std::vector<Field3D>
Div_a_Grad_perp_FCI_unstructured::apply([[maybe_unused]] const std::vector<Term>& terms,
                                        [[maybe_unused]] std::vector<Field3D>* flow_x,
                                        [[maybe_unused]] std::vector<Field3D>* flow_z,
                                        [[maybe_unused]] bool upwinding) const {
  throw BoutException("Compile BOUT++ with PETSc to run on unstructured meshes!");
}
#endif

} // Namespace FV
