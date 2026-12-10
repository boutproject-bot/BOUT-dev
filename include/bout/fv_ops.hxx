/*
  Finite-volume discretisation methods. Flux-conservative form
 */

#ifndef BOUT_FV_OPS_H
#define BOUT_FV_OPS_H

#include "bout/bout_types.hxx"
#include "bout/build_defines.hxx"
#include "bout/field.hxx"
#include "bout/field3d.hxx"
#include "bout/mesh.hxx"
#include "bout/output_bout_types.hxx" // NOLINT(unused-includes, misc-include-cleaner)
#include "bout/region.hxx"
#include "bout/vector2d.hxx"

#include <array>
#include <functional>
#include <map>
#include <memory>
#include <utility>
#include <vector>

class GlobalField3DAccess;

#if BOUT_HAS_PETSC
// From bout/petsc_operators.hxx
struct CellSpaceTag;
template <typename Out, typename In>
class PetscOperator;
#endif

namespace FV {
/// Vorticity:
/// \f[
///   \nabla (a \cdot \nabla_\perp(f))
/// \f]
// Div ( a Grad_perp(f) ) -- ∇⊥ ( a ⋅ ∇⊥ f) -- Vorticity
Field3D Div_a_Grad_perp(const Field3D& a, const Field3D& f);

[[deprecated("Please use Div_a_Grad_perp instead")]] inline Field3D
Div_a_Laplace_perp(const Field3D& a, const Field3D& f) {
  return Div_a_Grad_perp(a, f);
}

/// Divergence of a parallel diffusion
/// \f[
///   \nabla_\parallel(k \cdot \nabla_\parallel(f) )
/// \f]
Field3D Div_par_K_Grad_par(const Field3DParallel& k, const Field3DParallel& f,
                           bool bndry_flux = true);

/// 4th-order derivative in Y, using derivatives
/// on cell boundaries.
///
/// A one-sided 3rd-order derivative, given a value
/// at a boundary is:
///
/// \f[
/// \frac{d^3f}{dx^3} \simeq \tfrac{16}{5} f_b - 6 f_0 + 4 f_1 - \tfrac{6}{5} f_2
/// \f]
///
/// where:
///
/// - \f$f_b\f$ is the value on the boundary,
/// - \f$f_0\f$ is the cell to the left of the boundary,
/// - \f$f_1\f$ to the left of \f$f_0\f$, and
/// - \f$f_2\f$ to the left of f_1:
///
/// .. code:: text
///    f_2 | f_1 | f_0 |
///                   f_b
///
/// NB: Uses to/from FieldAligned coordinates
///
/// No fluxes through domain boundaries

Field3D D4DY4(const Field3D& d, const Field3D& f);

/// 4th-order dissipation term
///
/// \f[
/// \frac{d^3f}{dx^3} \simeq \tfrac{16}{5} f_b - 6 f_0 + 4 f_1 - \tfrac{6}{5} f_2
/// \f]
///
/// where:
///
/// - \f$f_b\f$ is the value on the boundary,
/// - \f$f_0\f$ is the cell to the left of the boundary,
/// - \f$f_1\f$ to the left of \f$f_0\f$, and
/// - \f$f_2\f$ to the left of f_1:
///
/// .. code:: text
///    f_2 | f_1 | f_0 |
///                   f_b
Field3D D4DY4_Index(const Field3D& f, bool bndry_flux = true);

// Forward declarations of flux limiters
// If you want to use your own flux limiter, you need to
// #include <bout/fv_ops_impl.hxx> to instantiate the templates.
struct Stencil1D;
struct Upwind;
struct Fromm;
struct MinMod;
struct MC;
struct Superbee;
struct VanAlbada;
struct VanAlbadaSmooth;
struct WENO3;

/*!
   * Communicate fluxes between processors
   * Takes values in guard cells, and adds them to cells
   */
void communicateFluxes(Field3D& f);

/// Finite volume parallel divergence
///
/// Preserves the sum of f*J*dx*dy*dz over the domain
///
/// @param[in] f_in   The field being advected.
///                   This will be reconstructed at cell faces
///                   using the given CellEdges method
/// @param[in] v_in   The advection velocity.
///                   This will be interpolated to cell boundaries
///                   using linear interpolation
/// @param[in] wave_speed_in  Local maximum speed of all waves in the system at each
//                            point in space
/// @param[in] fixflux     Fix the flux at the boundary to be the value at the
///                        midpoint (for boundary conditions)
///
/// NB: Uses to/from FieldAligned coordinates
template <typename CellEdges = MC>
Field3D Div_par(const Field3D& f_in, const Field3D& v_in, const Field3D& wave_speed_in,
                bool fixflux = true);

/*!
   * Div ( n * v )  -- Magnetic drifts
   *
   * This uses the expression
   *
   * Div( A ) = 1/J * d/di ( J * A^i )
   *
   * Hence the input vector should be contravariant
   *
   * Note: Uses to/from FieldAligned
   *
   */
template <typename CellEdges = MC>
Field3D Div_f_v(const Field3D& n_in, const Vector3D& v, bool bndry_flux);

/*!
   * X-Z Finite Volume diffusion operator
   */
Field3D Div_Perp_Lap(const Field3D& a, const Field3D& f, CELL_LOC outloc = CELL_DEFAULT);

/// Finite volume parallel divergence
///
/// NOTE: Modified version, applies limiter to velocity and field
///       Performs better (smaller overshoots) than Div_par
///
/// Preserves the sum of f*J*dx*dy*dz over the domain
///
/// @param[in] f_in   The field being advected.
///                   This will be reconstructed at cell faces
///                   using the given CellEdges method
/// @param[in] v_in   The advection velocity.
///                   This will be interpolated to cell boundaries
///                   using linear interpolation
/// @param[in] wave_speed_in  Local maximum speed of all waves in the system at each
//                            point in space
/// @param[in] fixflux     Fix the flux at the boundary to be the value at the
///                        midpoint (for boundary conditions)
///
/// @param[out] flow_ylow    Flow at the lower Y cell boundary
///                          Already includes area factor * flux
///                          For FCI fields this diagnostic is currently set to zero.
/// @param[in] reconstruct   For FCI fields: use the fluxes of the field-aligned
///                          operator, with \p f_in and \p v_in reconstructed at
///                          the cell faces by CellEdges and split by the wave
///                          speed, instead of mid-point averages. The flag
///                          \p dissipative then has no effect.
template <typename CellEdges = MC>
Field3D Div_par_mod(const Field3D& f_in, const Field3D& v_in,
                    const Field3D& wave_speed_in, Field3D& flow_ylow, bool fixflux = true,
                    bool dissipative = false, bool reconstruct = false);

/// This operator calculates Div_par(f v v)
/// It is used primarily (only?) in the parallel momentum equation.
///
/// This operator is used rather than Div(f fv) so that the values of
/// f and v are consistent with other advection equations: The product
/// fv is not interpolated to cell boundaries.
///
/// @param[in] reconstruct   For FCI fields: use the fluxes of the field-aligned
///                          operator (see Div_par_mod)
template <typename CellEdges = MC>
Field3D Div_par_fvv(const Field3D& f_in, const Field3D& v_in,
                    const Field3D& wave_speed_in, bool fixflux = true,
                    bool reconstruct = false);

/// Calculates viscous heating due to numerical momentum fluxes
/// and flow of kinetic energy (in flow_ylow)
template <typename CellEdges = MC>
Field3D Div_par_fvv_heating(const Field3D& f_in, const Field3D& v_in,
                            const Field3D& wave_speed_in, Field3D& flow_ylow,
                            bool fixflux = true);

/// Div ( a g Grad_perp(f) )  -- Perpendicular gradient-driven advection
///
/// This version uses a slope limiter to calculate cell edge values of g in X,
/// the advects the upwind cell edge.
///
/// 1st order upwinding is used in Y.
template <typename CellEdges = MC>
Field3D Div_a_Grad_perp_limit(const Field3D& a, const Field3D& g, const Field3D& f);

/// Div ( a Grad_perp(f) )
///
/// This version uses pre-computed coefficient.  They are generated by
/// zoidberg during grid generation.

/// @param[in]  a            The diffusion coefficient
/// @param[in]  f            The field to diffuse
/// @param[out] flow_xlow    Flow at the lower X cell boundary
///                          Already includes area factor * flux
///                          This field is optional
/// @param[out] flow_zlow    Flow at the lower Z cell boundary
///                          Already includes area factor * flux
///                          This field is optional
/// @param[in]  upwinding    Use upwinding to to calculate the fluxes

class Div_a_Grad_perp_FCI {
public:
  virtual ~Div_a_Grad_perp_FCI() = default;
  virtual Field3D operator()(const Field3D& a, const Field3D& f, Field3D& low_xlow,
                             Field3D& flow_zlow, bool upwinding) const = 0;
  virtual Field3D operator()(const Field3D& a, const Field3D& f,
                             bool upwinding) const = 0;

  /// One term Div(a Grad_perp(f)) of a batch call. a is held by value (a
  /// copy shares the data), so it may be built from a temporary; f points to
  /// a field of the caller that outlives the call. The data of f must not
  /// change between building the term and the call: the call reads f then
  struct Term {
    Field3D a;
    const Field3D* f;
  };

  /// Several terms in one call: the same results as one operator() call per
  /// term, in the order of @p terms. Terms whose f points to the same object
  /// may share work (the unstructured operator computes the gradient of each
  /// distinct f once). Every rank must pass the same sequence of terms.
  /// @param[out] flow_x, flow_z  Flows of each term (see operator()), or
  ///                             nullptr (both) for none
  virtual std::vector<Field3D> apply(const std::vector<Term>& terms,
                                     std::vector<Field3D>* flow_x,
                                     std::vector<Field3D>* flow_z, bool upwinding) const;

  static std::shared_ptr<Div_a_Grad_perp_FCI> create(Mesh* mesh, BoutReal rho_s0);
};

class Div_a_Grad_perp_FCI_structured : public Div_a_Grad_perp_FCI {
public:
  Field3D operator()(const Field3D& a, const Field3D& f, Field3D& low_xlow,
                     Field3D& flow_zlow, bool upwinding) const override;
  Field3D operator()(const Field3D& a, const Field3D& f, bool upwinding) const override;
  Div_a_Grad_perp_FCI_structured(Mesh& mesh);

  static std::shared_ptr<Div_a_Grad_perp_FCI> create(Mesh* mesh, BoutReal rho_s0);

private:
  template <bool extra, bool upwinding>
  Field3D operator()(const Field3D& a, const Field3D& f, Field3D* low_xlow,
                     Field3D* flow_zlow) const;
  Field3D fac_XX;
  Field3D fac_XZ;
  Field3D fac_ZX;
  Field3D fac_ZZ;
  Field3D volume;

  template <bool upwinding>
  BoutReal xflux(const Field3D& a, const Field3D& f, const Ind3D& i) const;
  template <bool upwinding>
  BoutReal zflux(const Field3D& a, const Field3D& f, const Ind3D& i) const;
  static std::map<Mesh*, std::weak_ptr<Div_a_Grad_perp_FCI>> op_cache;
};

/// Div(a Grad_perp(f)) on unstructured FCI meshes (see Mesh::isUnstructured)
///
/// Node-centred finite volumes in the poloidal plane:
/// result = Div * ((Value * a) .* (Grad * f)), where Grad and Value map cell
/// values to quadrature points on the dual-cell faces, and Div sums the
/// face fluxes and divides by the cell volume. The three sparse matrices are
/// read from the grid file (zoidberg.unstructured) and applied with PETSc,
/// which handles the domain decomposition. Requires PETSc.
///
/// Upwinding takes a from the side with the larger f at each face point, as
/// the structured operator does, using an upwind reconstruction from the grid
/// file (zoidberg writes the order-4 fit around the upwind node, evaluated at
/// the face point; the structured operator uses the node value, which is
/// inconsistent on irregular meshes). The flows are not face fluxes (faces are not
/// aligned with x or z): flow_xlow and flow_zlow return the R and Z components
/// of the cell-averaged flux vector -a grad_perp f, in normalised units.
/// Upwinding and flows need the optional grid arrays dagp_us_left/right and
/// dagp_us_flowR/flowZ; without them upwinding throws and the flows are zero.
///
/// The batch call apply() without upwinding reads each matrix once for up to
/// four terms (own kernel on PETSc's CSR arrays); its results differ from
/// those of operator() at round-off. operator() and upwinding use PETSc's
/// MatMult.
class Div_a_Grad_perp_FCI_unstructured : public Div_a_Grad_perp_FCI {
public:
  Field3D operator()(const Field3D& a, const Field3D& f, Field3D& flow_xlow,
                     Field3D& flow_zlow, bool upwinding) const override;
  Field3D operator()(const Field3D& a, const Field3D& f, bool upwinding) const override;
  std::vector<Field3D> apply(const std::vector<Term>& terms, std::vector<Field3D>* flow_x,
                             std::vector<Field3D>* flow_z, bool upwinding) const override;
  /// @param single_pass  false: the batch call makes the PETSc calls of
  ///                      operator() for each term (bitwise the same
  ///                      results; for tests)
  Div_a_Grad_perp_FCI_unstructured(Mesh* mesh, BoutReal rho_s0, bool single_pass = true);
  ~Div_a_Grad_perp_FCI_unstructured() override;

  static std::shared_ptr<Div_a_Grad_perp_FCI> create(Mesh* mesh, BoutReal rho_s0);

#if BOUT_HAS_PETSC
  /// The cells that this operator couples, C <- C (the sparsity of
  /// div * (grad + value)), e.g. for Jacobian sparsity patterns
  PetscOperator<CellSpaceTag, CellSpaceTag> coupling() const;
#endif

private:
  static std::map<Mesh*, std::weak_ptr<Div_a_Grad_perp_FCI>> op_cache;
  struct Impl;
  std::unique_ptr<Impl> impl;
};

/// On meshes with the shiftedmap parallel transform whose cells come from a
/// list of faces: for each cell and side, a weighted sum of a field over the
/// cells around the two ends of the face, as zoidberg.shiftedmap.recast_faces
/// writes them (`xmap_<side>_skew_<k>_x`, `_y` and the weights
/// `xmap_<side>_skew_<k>_<weights>`). These give the corrections for skewed
/// faces and triangles. With \p along_field each cell's value is taken at
/// the toroidal angle along the field line to it (`_dzeta`), else at the
/// same z.
class FaceEnds {
public:
  /// @param[in] weights  Name of the weights; empty for every cell of the
  ///                     stencils with weight 1 (the cells the sums can reach)
  /// @param[in] scale  Factor of the weights
  FaceEnds(Mesh* mesh, const std::string& weights, bool along_field,
           BoutReal scale = 1.0);
  ~FaceEnds();
  /// Does the grid file have any such weights?
  bool empty() const { return gather == nullptr; }
  /// Does the cell (its index in the 2D region) have a sum on this side?
  bool has(std::size_t side, int cell) const {
    return gather != nullptr and not entries[side][cell].empty();
  }
  /// The sums for \p f towards the inner, outer, forward and backward
  /// neighbour; zero where a cell has none
  std::array<Field3D, 4> operator()(const Field3D& f) const;
  /// The values of \p f (at z = 0) in the cells of the sums of each cell of
  /// the 2D region, all sides together: with the cells' numbers, the cells
  /// that the sums couple
  std::vector<std::vector<BoutReal>> stencilValues(const Field3D& f) const;

private:
  struct Entry {
    int column; ///< Index of the cell's column at z = 0 in gather
    BoutReal weight;
    BoutReal angle;
  };
  Mesh* mesh;
  bool along_field;
  std::array<std::vector<std::vector<Entry>>, 4> entries;
  std::unique_ptr<GlobalField3DAccess> gather;
};

/// Div(a Grad_perp(f)) on meshes with the shiftedmap parallel transform
/// whose grid file gives each cell's neighbours across the flux surfaces
/// (ShiftedMetricMap, xmap_*): the operator of field-aligned meshes,
/// FV::Div_a_Grad_perp. Its X flux goes through those neighbours, with the
/// metric of the cells (so the grid file needs no operator data); its Y and
/// Z fluxes use the parallel slices of the fields and of the metric, which
/// are the neighbouring cells' own values. The slices of \p a and \p f are
/// calculated here without boundary conditions, so that there is no
/// perpendicular flux through the targets. flow_xlow is the flow through
/// each cell's inner face in x (as on field-aligned meshes, per dy dz of the
/// inner cell); flow_zlow is zero. Upwinding applies to the X flux only: a
/// is taken from the side with the larger f.
///
/// Cells of any shape: if the grid file has a coefficient for the flux
/// across the field through each face (xmap_inner_coef, xmap_outer_coef, xmap_forward_coef,
/// xmap_backward_coef; lengths per radian), the operator is the sum over the
/// faces of a coef (f_neighbour - f) divided by the cell volume per radian,
/// J dx dy, instead. The neighbours along the field are taken at the same z:
/// the faces lie in the poloidal plane.
class Div_a_Grad_perp_FCI_shiftedmap : public Div_a_Grad_perp_FCI {
public:
  Field3D operator()(const Field3D& a, const Field3D& f, Field3D& flow_xlow,
                     Field3D& flow_zlow, bool upwinding) const override;
  Field3D operator()(const Field3D& a, const Field3D& f, bool upwinding) const override;
  Div_a_Grad_perp_FCI_shiftedmap(Mesh* mesh, BoutReal rho_s0);
  ~Div_a_Grad_perp_FCI_shiftedmap() override;

  /// The size of f in the two cells beside a face that sets the floor of the
  /// bound on the correction for skewed faces, as in the flat-cell form: the
  /// harmonic mean of |f| (densities, temperatures, pressures), 1 (a
  /// logarithm), or the root mean square (velocities, potentials). `none`
  /// leaves the correction out: the two-point form
  enum class Scale { positive, logarithm, signed_, none };
  /// operator() with the scale of the bound; flow_xlow may be nullptr. The
  /// other forms use Scale::positive
  Field3D operator()(const Field3D& a, const Field3D& f, Field3D* flow_xlow,
                     bool upwinding, Scale scale) const;

  /// The mesh has the shiftedmap transform with radial neighbours
  static bool available(Mesh* mesh);
  static std::shared_ptr<Div_a_Grad_perp_FCI> create(Mesh* mesh, BoutReal rho_s0);

private:
  Field3D apply(const Field3D& a, const Field3D& f, Field3D* flow_xlow, bool upwinding,
                Scale scale = Scale::positive) const;
  Mesh* mesh;
  /// J g11, dx and dy dz in each cell's inner and outer radial neighbour
  Field3D Jg11_inner, Jg11_outer, dx_inner, dx_outer, dydz_inner;
  /// Metric components with their parallel slices
  Field3D g23, g_23, J, dy, dz, Bxy;
  /// Transmissibility of each face over the length unit, if the grid has
  /// them: towards the inner, outer, forward and backward neighbour
  std::vector<Field3D> face_coefs;
  /// Correction for skewed faces, if the grid has it: for each side and each
  /// cell, the face's coefficient times the difference of the field between
  /// the two ends of the face (`xmap_<side>_skew_<k>_w`)
  std::unique_ptr<FaceEnds> skew;
  BoutReal skew_limit{1.0};
  BoutReal skew_smooth{1.0};
  /// Is the inner (outer) neighbour a boundary cell (`xmap_boundary`)? Then
  /// the bound takes the value on the face, the mean of the two
  Field3D to_boundary_inner, to_boundary_outer;
  Field3D applyFaces(const Field3D& a, const Field3D& f, Field3D* flow_xlow,
                     bool upwinding, Scale scale) const;
  static std::map<Mesh*, std::weak_ptr<Div_a_Grad_perp_FCI>> op_cache;
};

inline std::shared_ptr<Div_a_Grad_perp_FCI> Div_a_Grad_perp_FCI::create(Mesh* mesh,
                                                                        BoutReal rho_s0) {
  if (mesh->isUnstructured()) {
    return Div_a_Grad_perp_FCI_unstructured::create(mesh, rho_s0);
  }
  if (Div_a_Grad_perp_FCI_shiftedmap::available(mesh)) {
    // The metric of the cells is in the units of the fields already; face
    // coefficients from the grid file are lengths
    return Div_a_Grad_perp_FCI_shiftedmap::create(mesh, rho_s0);
  }
  return Div_a_Grad_perp_FCI_structured::create(mesh, rho_s0);
}
/// E x B advection on a list of cells (`shiftedmap` parallel transform)
/// whose grid file gives every face a coefficient for it (`xmap_inner_exb`
/// and so on, see `ShiftedMetricMap`):
///
///     Div(n b x Grad(f) / B)
///
/// for a potential f that varies in z, in the approximation of field-aligned
/// turbulence codes: a step across the field within the flux surface is a
/// step in z. The flow out of a cell through a face, per unit of n, is the
/// coefficient of the face times the difference in z of f on the face (the
/// mean of the two cells at the face). The neighbours along the field are
/// taken at the toroidal angle the field line reaches (the parallel slices).
/// The flow through the two z faces of a cell follows from the same face
/// values, relative to the cell's own, so that a constant f gives no flow.
/// n is taken from the cell the flow leaves: its value there (first order),
/// or with a slope limiter its value on the face, from the cell and its two
/// neighbours in that direction. Where the grid has `xmap_inner_face` and so
/// on (where each face is between the two cell centres) the slopes allow for
/// neighbours of another size.
///
/// The flux of n through a face shared by two cells is opposite in the two
/// cells: radial neighbours have the same z, and a cell takes the flux
/// through its backward face from its backward neighbour, shifted to its
/// own angle. The shift keeps the sum over z, so the sum of n over the cells
/// changes only through the boundaries. No flow passes a wall or a target.
///
/// The potential at one z drives the rest of the E x B flow (`poloidal`),
/// all of it for a potential without variation in z: through the faces
/// towards the inner and outer neighbour from its difference along the
/// field, through the faces towards the neighbours along the field from its
/// difference across the flux surfaces. The grid gives the coefficients
/// (`xmap_inner_exb_poloidal` and so on); the differences are those between
/// the potential on two opposite faces of a cell, averaged over the two
/// cells at the face. Where the grid gives the potential at the ends of a
/// face as weighted sums over the cells around them
/// (`xmap_inner_skew_<k>_exb`, `_x`, `_y` and the toroidal angle along the
/// field line to each cell, `_dzeta`), the flow comes from these instead,
/// for each cell at the angle the field line reaches, averaged over the two
/// cells at the face: unlike the differences across a cell this is
/// consistent on triangles and skewed cells.
///
/// The divergence of these flows is not that of the E x B velocity. If the
/// grid file also has the flux of curl(b / B)
/// out of each cell through its faces (`xmap_inner_curl` and so on) and the
/// coefficient `curl_z` of the derivative in z, the operator takes the
/// divergence of the flows out and returns
///
///     v . Grad(n) + n curl(b / B) . Grad(f)
///
/// with curl(b / B) . Grad(f) = [sum over faces of flux * f on the face
/// + curl_z * df/dz] / volume, f on a face being the mean of the two cells
/// (the neighbour along the field at the angle the field line reaches). With
/// a uniform n this is curl(b / B) . Grad(f) alone, the divergence of
/// b x Grad(f) / B: of the diamagnetic current if f is the pressure. This
/// correction, n times the difference of the two divergences, is local to
/// the cell, not a flux: with it, the sum of n over the cells is not
/// conserved where n varies.
class ExBAdvectionShiftedMap {
public:
  /// @param[in] mesh         A mesh with the `shiftedmap` transform
  /// @param[in] length_unit  Unit of length of the model in that of the grid
  ///                         file's coefficients
  /// @param[in] field_unit   Unit of magnetic field of the model in that of
  ///                         the grid file's coefficients
  ExBAdvectionShiftedMap(Mesh* mesh, BoutReal length_unit, BoutReal field_unit);
  ~ExBAdvectionShiftedMap();

  /// Does the grid of \p mesh have the coefficients?
  static bool available(Mesh* mesh);

  /// @param[in] n              The advected field
  /// @param[in] f              The potential
  /// @param[in] boundary_flux  Is there flow through radial boundary faces?
  ///                           It carries the value of n in the boundary cell.
  ///                           Without it the flow through these faces still
  ///                           counts in the divergence of the flows, so the
  ///                           correction above does not depend on it and no
  ///                           n passes the boundary
  /// @param[in] poloidal       With the flow from the potential at one z, if
  ///                           the grid has its coefficients
  /// @param[in] limiter        Sets n on the two faces of a cell (L, R) from
  ///                           the cell and its neighbours (c, m, p), as the
  ///                           limiters of this file do. Empty: first order
  Field3D operator()(const Field3D& n, const Field3D& f, bool boundary_flux,
                     bool poloidal = false,
                     const std::function<void(Stencil1D&)>& limiter = nullptr) const;

private:
  Mesh* mesh;
  /// Coefficients of the flow from the potential at one z
  /// (`xmap_inner_exb_poloidal`, ...), if the grid has them
  bool has_poloidal{false};
  std::vector<Field3D> poloidal_coefs;
  /// The poloidal flow out of each cell through each side from the cells
  /// around the ends of the face (`xmap_inner_skew_<k>_exb`, ...), if the
  /// grid has them, and does the neighbour have that of the same face?
  std::unique_ptr<FaceEnds> exb_ends;
  std::vector<Field3D> exb_ends_there;
  /// Where each face is between the two cell centres (`xmap_inner_face`,
  /// ...): one half if the grid does not say
  std::vector<Field3D> faces;
  /// Is the inner, the outer neighbour a radial boundary cell?
  std::vector<Field3D> at_boundary;
  /// Does the field line end in the cell, forwards and backwards? Then the
  /// cell's own values stand for the neighbour's, whatever a parallel
  /// boundary condition has put into the parallel slices
  std::vector<Field3D> ended;
  /// Is the cell the forward neighbour of its backward neighbour? Then it
  /// takes the flux through the face between them from that cell
  Field3D backward_paired;
  /// Fluxes of curl(b / B) out through the same faces and the coefficient of
  /// the derivative in z (`xmap_inner_curl`, ..., `curl_z`), if the grid
  /// has them. Then the flows through the faces carry no compression of
  /// their own: operator() returns v.Grad(n) + n curl(b / B).Grad(f)
  bool has_curvature{false};
  std::vector<Field3D> curls;
  Field3D curl_z;
  /// Coefficient towards the inner, outer, forward and backward neighbour
  std::vector<Field3D> coefs;
};

} // namespace FV
#endif // BOUT_FV_OPS_H
