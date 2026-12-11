#pragma once

#ifndef BOUT_PETSC_OPERATORS
#define BOUT_PETSC_OPERATORS

#include "bout/build_defines.hxx"

#if BOUT_HAS_PETSC

#include "bout/array.hxx"
#include "bout/assert.hxx"
#include "bout/bout_types.hxx"
#include "bout/boutexception.hxx"
#include "bout/field3d.hxx"
#include "bout/mesh.hxx"
#include "bout/output_bout_types.hxx"
#include "bout/petsc_interface.hxx"
#include "bout/petsclib.hxx"
#include "bout/region.hxx"
#include "bout/utils.hxx"

#include <petscmat.h>
#include <petscvec.h>

#include <algorithm>
#include <exception>
#include <functional>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

/// @brief Tag type identifying the cell space C.
///
/// Used as a compile-time template parameter to distinguish vectors and operators
/// that live in the cell space from those in the forward or backward leg spaces.
/// Mismatched space tags produce a compile error rather than a runtime failure.
struct CellSpaceTag {};

/// @brief Tag type identifying the forward leg space L+.
///
/// Operators and vectors tagged with this type map to or from the forward (y+1)
/// leg space. See @ref BackwardLegSpaceTag and @ref CellSpaceTag.
struct ForwardLegSpaceTag {};

/// @brief Tag type identifying the backward leg space L-.
///
/// Operators and vectors tagged with this type map to or from the backward (y-1)
/// leg space. See @ref ForwardLegSpaceTag and @ref CellSpaceTag.
struct BackwardLegSpaceTag {};

/// @brief Tag type identifying the face-point space F.
///
/// Quadrature points on the faces of the dual cells of an unstructured
/// poloidal mesh, used by FV::Div_a_Grad_perp_FCI_unstructured.
struct FacePointSpaceTag {};

template <typename Out, typename In>
class PetscOperator;

/// Used to indicate whether forward or backward boundary 'legs' should be used
enum class BoundaryDirection { Forward, Backward, Both };

class PetscCellMapping;

/// @brief Shared-pointer alias for a const PetscCellMapping.
using PetscCellMappingPtr = std::shared_ptr<const PetscCellMapping>;

/// @brief Bidirectional index mapping between mesh-file stored numbering and PETSc
///        row ownership.
///
/// Every vector space (cell space, forward leg space, backward leg space) is defined
/// by a global stored numbering written to the mesh file by the Python weights module.
/// PETSc distributes rows contiguously across MPI ranks, so the local PETSc row range
/// [rowStart(), rowEnd()) does not in general coincide with the stored indices.
///
/// This class maintains:
/// - the list of stored indices owned by the local rank, in PETSc row order;
/// - a hash map for O(1) stored → PETSc lookup;
/// - a permutation matrix @c mat_stored_to_petsc (PETSc ordering → stored numbering)
///   and its transpose @c mat_petsc_to_stored (stored numbering → PETSc ordering),
///   used to translate operator column indices during matrix assembly.
///
/// Subclasses specialise the constructor to populate these structures for a particular
/// space from mesh metadata.
class PetscIndexMapping {
public:
  PetscIndexMapping() = default;
  virtual ~PetscIndexMapping();

  PetscIndexMapping(const PetscIndexMapping&) = delete;
  PetscIndexMapping& operator=(const PetscIndexMapping&) = delete;
  PetscIndexMapping(PetscIndexMapping&&) = delete;
  PetscIndexMapping& operator=(PetscIndexMapping&&) = delete;

  /// @brief Number of rows owned locally by this MPI rank.
  PetscInt localSize() const {
    return static_cast<PetscInt>(local_stored_indices.size());
  }

  /// @brief Total number of rows in this space across all MPI ranks.
  PetscInt globalSize() const { return global_size; }

  /// @brief Global PETSc index of the first row owned by this MPI rank.
  PetscInt rowStart() const { return row_start; }

  /// @brief Global PETSc index one past the last row owned by this MPI rank.
  ///
  /// The locally owned rows are the half-open interval [rowStart(), rowEnd()).
  PetscInt rowEnd() const { return row_end; }

  /// @brief Stored mesh-file indices owned locally, listed in PETSc row order.
  ///
  /// Entry @c i corresponds to global PETSc row <tt>rowStart() + i</tt>.
  const std::vector<int>& localStoredIndices() const { return local_stored_indices; }

  /// @brief Should operator matrices of this space not use the PETSc inode routines?
  ///
  /// Set for unstructured meshes, see @ref PetscOperator.
  bool noInodes() const { return unstructured; }

  /// @brief Convert a locally owned stored index to its global PETSc row index.
  ///
  /// @param stored_index A mesh-file stored index that must be owned by this rank.
  /// @returns The corresponding global PETSc row index.
  /// @throws BoutException if @p stored_index is not owned locally.
  PetscInt storedToPetsc(int stored_index) const;

  /// @brief Is @p stored_index owned by this rank?
  bool ownsStored(int stored_index) const {
    return local_stored_to_petsc.contains(stored_index);
  }

  /// @brief Return the permutation matrix that maps PETSc row ordering to stored
  ///        mesh-file numbering.
  ///
  /// This is the transpose of @c mat_stored_to_petsc and is used in
  /// @ref PetscOperator::assembleFromCSR to translate stored column indices into
  /// PETSc column indices via a post-multiplication.
  Mat getPetscToStored() const { return mat_petsc_to_stored; }

protected:
  /// @brief BOUT++ PETSc library handle; ensures PETSc is initialised.
  PetscLib lib;

  /// @brief Construct the permutation matrices and populate internal lookup structures.
  ///
  /// Assigns contiguous PETSc rows starting from the rank-local offset determined by
  /// PETSc's ownership partitioning. Each stored index in @p stored_indices maps to
  /// one PETSc row, in the order given.
  ///
  /// @param nlocal         Number of rows owned by this rank.
  /// @param nglobal        Total number of rows across all ranks.
  /// @param stored_indices Mesh-file stored indices for the locally owned rows, in
  ///                       the order they should appear in the PETSc vector.
  /// Unstructured meshes: checks that @p nglobal is not negative and that the
  /// stored indices of all ranks are a permutation of [0, nglobal) (collective).
  void buildPermutation(PetscInt nlocal, PetscInt nglobal,
                        const std::vector<int>& stored_indices);

  bool unstructured{false}; ///< Space of an unstructured mesh (noInodes, checks).
  PetscInt global_size{0}; ///< Total global row count.
  PetscInt row_start{0};   ///< First global PETSc row owned locally.
  PetscInt row_end{0};     ///< One-past-last global PETSc row owned locally.
  std::vector<int> local_stored_indices; ///< Stored indices in local PETSc row order.
  std::unordered_map<int, PetscInt> local_stored_to_petsc; ///< Stored → PETSc lookup.
  Mat mat_stored_to_petsc{nullptr}; ///< Permutation: stored numbering → PETSc ordering.
  Mat mat_petsc_to_stored{nullptr}; ///< Permutation: PETSc ordering → stored numbering.
};

/// @brief Cell-space index mapping that bridges stored cell numbers, PETSc row
///        ownership, and BOUT++ Field3D index arithmetic.
///
/// The cell space C contains five disjoint subsets of cells, appended in order:
///   1. Evolving interior cells (the primary unknowns).
///   2. Inner radial X-boundary cells: the inner x guard cells with a cell
///      number (structured meshes) or the inner Dirichlet wall nodes inside
///      the x range (unstructured meshes, wall_layout = 1).
///   3. Outer radial X-boundary cells (likewise).
///   4. Forward parallel boundary cells (one virtual cell per interior source cell
///      whose forward map intersects the radial boundary).
///   5. Backward parallel boundary cells (analogous for the backward map).
///
/// The local PETSc vector stores these in the same order. The @c mapLocal* methods
/// iterate over subsets 1–3 (interior + X-boundary) while @c mapLocalYup and
/// @c mapLocalYdown cover subsets 4 and 5 respectively.
///
/// @c mapOwnedInteriorCells iterates only the evolving interior cells (subset 1) and
/// provides global PETSc row indices, making it suitable for assembling matrices.
///
/// On unstructured meshes (grid variable @c wall_node, see Mesh::checkWallLayout) the
/// wall nodes inside the x range are subsets 2 and 3, not subset 1; their x
/// guard cells are padding (no cell number). A rank that holds only wall nodes
/// has no evolving cells (and no leg rows), but owns the rows of its wall cells.
class PetscCellMapping : public PetscIndexMapping {
public:
  /// @brief Construct the cell-space mapping from mesh metadata fields.
  ///
  /// Populates all five cell subsets and calls @ref buildPermutation with the
  /// concatenated list of stored indices.
  ///
  /// @param cell_number          Field3D of stored cell numbers for interior and
  ///                             X-boundary cells. Negative entries are skipped.
  /// @param forward_cell_number  Field3D of stored cell numbers for forward parallel
  ///                             boundary virtual cells. Negative entries are skipped.
  /// @param backward_cell_number Field3D of stored cell numbers for backward parallel
  ///                             boundary virtual cells. Negative entries are skipped.
  /// @param total_cells          Total number of cells in the global cell space,
  ///                             as computed by the Python weights module.
  /// @param unstructured         Mapping of an unstructured mesh: operators of this
  ///                             space do not use the PETSc inode routines, and the
  ///                             stored indices are checked (see buildPermutation).
  PetscCellMapping(const Field3D& cell_number, const Field3D& forward_cell_number,
                   const Field3D& backward_cell_number, int total_cells,
                   bool unstructured = false);

  /// @brief Build the region of evolving interior cells from a cell-number field.
  ///
  /// Iterates RGN_NOBNDRY and retains indices where @p cell_number is non-negative
  /// and, if @p wall_node is given, @p wall_node is 0 (no wall node).
  ///
  /// @param cell_number Field3D of stored cell numbers.
  /// @param wall_node   Optional grid variable wall_node (unstructured meshes).
  /// @returns Region containing the Ind3D indices of all valid interior cells.
  static Region<Ind3D> create_region(const Field3D& cell_number,
                                     const Field3D* wall_node = nullptr);

  /// @brief Build the region of inner radial X-boundary cells.
  ///
  /// Iterates RGN_INNER_X and retains indices where @p cell_number is non-negative,
  /// followed, if @p wall_node is given, by the cells of RGN_NOBNDRY with a cell
  /// number and @p wall_node == 1 (inner wall nodes inside the x range).
  ///
  /// @param cell_number Field3D of stored cell numbers.
  /// @param wall_node   Optional grid variable wall_node (unstructured meshes).
  /// @returns Region containing the Ind3D indices of valid inner-X boundary cells.
  static Region<Ind3D> create_region_xin(const Field3D& cell_number,
                                         const Field3D* wall_node = nullptr);

  /// @brief Build the region of outer radial X-boundary cells.
  ///
  /// Iterates RGN_OUTER_X and retains indices where @p cell_number is non-negative,
  /// followed, if @p wall_node is given, by the cells of RGN_NOBNDRY with a cell
  /// number and @p wall_node == 2 (outer wall nodes inside the x range).
  ///
  /// @param cell_number Field3D of stored cell numbers.
  /// @param wall_node   Optional grid variable wall_node (unstructured meshes).
  /// @returns Region containing the Ind3D indices of valid outer-X boundary cells.
  static Region<Ind3D> create_region_xout(const Field3D& cell_number,
                                          const Field3D* wall_node = nullptr);

  /// @brief Iterate over locally owned evolving interior cells, providing global
  ///        PETSc row indices.
  ///
  /// Calls @p func(petsc_row, field_index, stored_cell_number) for each cell in
  /// the evolving region that is owned by this MPI rank. @p petsc_row is the global
  /// PETSc index and is suitable for use as a row or column argument to MatSetValues.
  ///
  /// @tparam Function Callable with signature
  ///         <tt>(PetscInt row, Ind3D i, int stored) -> void</tt>.
  /// @param func Callback invoked for each owned interior cell.
  template <typename Function>
  void mapOwnedInteriorCells(Function func) const {
    PetscInt row = rowStart();
    BOUT_FOR_SERIAL(i, evolving_region) {
      func(row, i, ROUND(cell_number[i]));
      ++row;
    }
  }

  /// @brief Iterate over all locally stored field cells (interior + X-boundary),
  ///        providing local PETSc vector indices.
  ///
  /// Covers the evolving interior region, inner-X boundary, and outer-X boundary
  /// in that order. The local index starts at zero on each rank and increases
  /// contiguously. Use this to read from or write to a local PETSc Vec array
  /// obtained via VecGetArray.
  ///
  /// @tparam Function Callable with signature
  ///         <tt>(PetscInt local_row, Ind3D i) -> void</tt>.
  /// @param func Callback invoked for each locally stored field cell.
  template <typename Function>
  void mapLocalField(Function func) const {
    PetscInt row = 0;
    const std::vector<std::reference_wrapper<const Region<Ind3D>>> regions = {
        evolving_region, xin_region, xout_region};
    for (const auto& region : regions) {
      BOUT_FOR_SERIAL(i, region.get()) {
        func(row, i);
        ++row;
      }
    }
  }

  /// @brief Iterate over locally stored forward parallel boundary cells, providing
  ///        local PETSc vector indices.
  ///
  /// The local index starts immediately after the field cells covered by
  /// @ref mapLocalField. The Field3D index passed to @p func is the y+1 neighbour
  /// of the source cell (i.yp()), matching how field.yup() is indexed.
  ///
  /// @tparam Function Callable with signature
  ///         <tt>(PetscInt local_row, Ind3D i_yp) -> void</tt>.
  /// @param func Callback invoked for each locally stored forward boundary cell.
  template <typename Function>
  void mapLocalYup(Function func) const {
    PetscInt row = evolving_region.size() + xin_region.size() + xout_region.size();
    BOUT_FOR_SERIAL(i, yup_region) {
      func(row, i.yp());
      ++row;
    }
  }

  /// @brief Iterate over locally stored backward parallel boundary cells, providing
  ///        local PETSc vector indices.
  ///
  /// The local index starts immediately after the forward boundary cells covered by
  /// @ref mapLocalYup. The Field3D index passed to @p func is the y-1 neighbour
  /// of the source cell (i.ym()), matching how field.ydown() is indexed.
  ///
  /// @tparam Function Callable with signature
  ///         <tt>(PetscInt local_row, Ind3D i_ym) -> void</tt>.
  /// @param func Callback invoked for each locally stored backward boundary cell.
  template <typename Function>
  void mapLocalYdown(Function func) const {
    PetscInt row = evolving_region.size() + xin_region.size() + xout_region.size()
                   + yup_region.size();
    BOUT_FOR_SERIAL(i, ydown_region) {
      func(row, i.ym());
      ++row;
    }
  }

  /// @brief Create a PETSc IS containing the global PETSc indices of all
  ///        locally owned evolving interior cells, in the order that
  ///        mapOwnedInteriorCells visits them.
  ///
  /// The returned IS selects the evolving subset of the full cell space C,
  /// excluding inner/outer X-boundary cells and forward/backward parallel
  /// boundary virtual cells.  It is the correct IS to pass to
  /// MatCreateSubMatrix when restricting a PetscCellOperator to the degrees
  /// of freedom that the SNES solver actually integrates.
  ///
  /// The caller owns the returned IS and must call ISDestroy when finished.
  ///
  /// @returns A PETSc IS of local size equal to the number of locally owned
  ///          evolving cells, holding global PETSc row indices.
  IS makeEvolvingIS() const;

  /// @brief Extract the evolving-cell submatrix from a cell-to-cell operator.
  ///
  /// Restricts @p op to the rows and columns that correspond to evolving
  /// interior cells, discarding any rows or columns that belong to inner/outer
  /// X-boundary cells or forward/backward parallel boundary virtual cells.
  ///
  /// The returned Mat is an independent copy (MAT_INITIAL_MATRIX): subsequent
  /// modifications to @p op do not affect it.  The caller owns the returned
  /// Mat and must call MatDestroy when finished.
  ///
  /// @param op A cell-to-cell operator whose row and column space is the full
  ///           cell space C managed by this mapping.
  /// @returns  A square Mat of global size n_evolving × n_evolving.
  Mat extractEvolvingSubmatrix(const PetscOperator<CellSpaceTag, CellSpaceTag>& op) const;

  friend PetscOperator<CellSpaceTag, CellSpaceTag>
  makeNeumannOperator(const PetscCellMappingPtr& mapping, BoundaryDirection direction);

private:
  /// The grid variable wall_node if the mesh of @p cell_number is
  /// unstructured, otherwise none.
  static std::optional<Field3D> readWallNode(const Field3D& cell_number);

  Field3D cell_number; ///< Stored cell numbers for interior/X-boundary cells.
  Field3D
      forward_cell_number; ///< Stored cell numbers for forward boundary virtual cells.
  Field3D
      backward_cell_number; ///< Stored cell numbers for backward boundary virtual cells.
  Region<Ind3D> evolving_region;    ///< Interior evolving cells.
  Region<Ind3D> xin_region;         ///< Inner radial X-boundary cells.
  Region<Ind3D> xout_region;        ///< Outer radial X-boundary cells.
  Region<Ind3D> yup_region;         ///< Forward parallel boundary virtual cells.
  Region<Ind3D> ydown_region;       ///< Backward parallel boundary virtual cells.
};

/// @brief Index mapping for forward (L+) or backward (L-) leg spaces.
///
/// Each interior source cell contributes one or two leg rows depending on whether
/// its mapped sub-samples are entirely interior, entirely boundary, or mixed.
/// The leg indices are assigned by the Python weights module and stored in the mesh
/// file as Field3D arrays (e.g. forward_leg_interior_number).
///
/// On construction, duplicate indices are removed and the remaining indices are
/// sorted before being passed to @ref buildPermutation.
class PetscLegMapping : public PetscIndexMapping {
public:
  /// @brief Construct a leg-space mapping.
  ///
  /// @param total_legs        Global number of leg rows in this space.
  /// @param local_leg_indices Stored leg indices owned by this MPI rank. Duplicates
  ///                          are removed internally before building the permutation.
  /// @param unstructured      Mapping of an unstructured mesh: operators of this
  ///                          space do not use the PETSc inode routines, and the
  ///                          stored indices are checked (see buildPermutation).
  PetscLegMapping(int total_legs, std::vector<int> local_leg_indices,
                  bool unstructured = false);
};

/// @brief Shared-pointer alias for a const PetscLegMapping.
using PetscLegMappingPtr = std::shared_ptr<const PetscLegMapping>;

/// @brief Index mapping for the face-point space F of an unstructured mesh.
///
/// Each face point is owned by the rank that owns its owner cell (as given
/// by the grid file); the construction is the same as for leg spaces.
class PetscFacePointMapping : public PetscLegMapping {
public:
  using PetscLegMapping::PetscLegMapping;
};

/// @brief Type-safe wrapper around a PETSc Vec belonging to a particular vector space.
///
/// The compile-time @p SpaceTag (one of @ref CellSpaceTag, @ref ForwardLegSpaceTag,
/// @ref BackwardLegSpaceTag) prevents accidental arithmetic between vectors from
/// incompatible spaces. All binary operations assert that both operands share the
/// same mapping pointer, catching dimension mismatches at runtime.
///
/// Vectors are non-copyable but movable, matching the ownership semantics of the
/// underlying PETSc Vec.
///
/// @tparam SpaceTag One of CellSpaceTag, ForwardLegSpaceTag, BackwardLegSpaceTag.
template <typename SpaceTag>
class PetscSpaceVector {
  using UniqueVec = bout::petsc::UniqueVec;

public:
  /// @brief Default constructor; produces an empty (unusable) vector.
  PetscSpaceVector() = default;

  /// @brief Construct a zero-initialised vector for the given space.
  ///
  /// Allocates a PETSc MPI vector sized according to @p mapping->localSize() and
  /// @p mapping->globalSize().
  ///
  /// @param mapping Shared ownership of the space mapping.
  explicit PetscSpaceVector(std::shared_ptr<const PetscIndexMapping> mapping)
      : mapping(std::move(mapping)),
        vec(createVec(this->mapping->localSize(), this->mapping->globalSize())) {}

  /// @brief Construct from an existing mapping and a pre-built PETSc Vec.
  ///
  /// Takes ownership of @p vec.
  ///
  /// @param mapping Shared ownership of the space mapping.
  /// @param vec     An already-assembled PETSc Vec. Ownership is transferred.
  PetscSpaceVector(std::shared_ptr<const PetscIndexMapping> mapping, UniqueVec vec)
      : mapping(std::move(mapping)), vec(std::move(vec)) {}

  PetscSpaceVector(const PetscSpaceVector&) = delete;
  PetscSpaceVector& operator=(const PetscSpaceVector&) = delete;
  PetscSpaceVector(PetscSpaceVector&&) noexcept = default;
  PetscSpaceVector& operator=(PetscSpaceVector&&) noexcept = default;

  /// @brief Return the underlying PETSc Vec handle (non-owning).
  Vec raw() const { return *this->vec; }

  /// @brief Return the shared space mapping.
  const std::shared_ptr<const PetscIndexMapping>& getMapping() const { return mapping; }

  /// @brief Return a deep copy of this vector.
  ///
  /// Allocates a new PETSc Vec with the same size and mapping, then copies values.
  PetscSpaceVector copy() const {
    UniqueVec out{new Vec{nullptr}};
    BOUT_DO_PETSC(VecDuplicate(*this->vec, out.get()));
    BOUT_DO_PETSC(VecCopy(*this->vec, *out.get()));
    return PetscSpaceVector(this->mapping, std::move(out));
  }

  /// @brief Return a new vector equal to @c (*this) * @p scalar.
  ///
  /// @param scalar Scalar multiplier.
  PetscSpaceVector operator*(BoutReal scalar) const& {
    auto out = this->copy();
    BOUT_DO_PETSC(VecScale(out.raw(), scalar));
    return out;
  }

  /// Multiply by a scalar, modifying a temporary in-place
  PetscSpaceVector operator*(BoutReal scalar) && {
    BOUT_DO_PETSC(VecScale(this->raw(), scalar));
    return std::move(*this);
  }

  /// @brief Return a new vector equal to @c (*this) + @p rhs.
  ///
  /// @param rhs Must share the same mapping as @c *this.
  PetscSpaceVector operator+(const PetscSpaceVector& rhs) const& {
    ASSERT0(mapping == rhs.mapping);
    auto out = this->copy();
    BOUT_DO_PETSC(VecAXPY(out.raw(), 1.0, rhs.raw()));
    return out;
  }

  PetscSpaceVector operator+(const PetscSpaceVector& rhs) && {
    ASSERT0(mapping == rhs.mapping);
    BOUT_DO_PETSC(VecAXPY(this->raw(), 1.0, rhs.raw()));
    return std::move(*this);
  }

  /// @brief Return a new vector equal to @c (*this) - @p rhs.
  ///
  /// @param rhs Must share the same mapping as @c *this.
  PetscSpaceVector operator-(const PetscSpaceVector& rhs) const& {
    ASSERT0(mapping == rhs.mapping);
    auto out = this->copy();
    BOUT_DO_PETSC(VecAXPY(out.raw(), -1.0, rhs.raw()));
    return out;
  }

  PetscSpaceVector operator-(const PetscSpaceVector& rhs) && {
    ASSERT0(mapping == rhs.mapping);
    BOUT_DO_PETSC(VecAXPY(this->raw(), -1.0, rhs.raw()));
    return std::move(*this);
  }

  /// @brief Return a new vector whose entries are the element-wise product
  ///        @c lhs[i] * rhs[i].
  ///
  /// @param lhs Left operand; must share a mapping with @p rhs.
  /// @param rhs Right operand.
  static PetscSpaceVector pointwiseMultiply(const PetscSpaceVector& lhs,
                                            const PetscSpaceVector& rhs) {
    ASSERT0(lhs.mapping == rhs.mapping);
    auto out = lhs.copy();
    BOUT_DO_PETSC(VecPointwiseMult(out.raw(), lhs.raw(), rhs.raw()));
    return out;
  }

  /// @brief Return a new vector whose entries are @c 1 / in[i].
  ///
  /// @param in Input vector. No entry may be zero.
  static PetscSpaceVector reciprocal(const PetscSpaceVector& in) {
    auto out = in.copy();
    BOUT_DO_PETSC(VecReciprocal(out.raw()));
    return out;
  }

private:
  /// @brief Allocate a new zeroed PETSc MPI vector of the given size.
  ///
  /// @param local_size  Number of locally owned entries.
  /// @param global_size Total number of entries across all ranks.
  static UniqueVec createVec(PetscInt local_size, PetscInt global_size) {
    UniqueVec out{new Vec{nullptr}};
    BOUT_DO_PETSC(VecCreate(BoutComm::get(), out.get()));
    BOUT_DO_PETSC(VecSetType(*out, VECMPI));
    BOUT_DO_PETSC(VecSetSizes(*out, local_size, global_size));
    return out;
  }

  std::shared_ptr<const PetscIndexMapping> mapping; ///< Space mapping (shared ownership).
  UniqueVec vec;                                    ///< Underlying PETSc Vec (owned).
};

// Tagged vector aliases — these provide compile-time checks of compatible operations.
/// @brief PETSc vector in the cell space C.
using PetscCellVector = PetscSpaceVector<CellSpaceTag>;
/// @brief PETSc vector in the forward leg space L+.
using PetscForwardLegVector = PetscSpaceVector<ForwardLegSpaceTag>;
/// @brief PETSc vector in the backward leg space L-.
using PetscBackwardLegVector = PetscSpaceVector<BackwardLegSpaceTag>;
/// @brief PETSc vector in the face-point space F.
using PetscFacePointVector = PetscSpaceVector<FacePointSpaceTag>;

/// @brief Populate a PetscCellVector from a Field3D and its parallel slices.
///
/// The cell vector is filled in the order defined by @ref PetscCellMapping:
/// evolving interior cells (from @p field), inner/outer X-boundary cells
/// (from @p field), forward boundary virtual cells (from @p field.yup()), and
/// backward boundary virtual cells (from @p field.ydown()).
///
/// @param mapping Shared cell-space mapping.
/// @param field   Source field; must have parallel slices split and allocated.
/// @returns A fully assembled PetscCellVector.
PetscCellVector makePetscCellVector(const PetscCellMappingPtr& mapping,
                                    const Field3D& field);

/// @brief Extract a Field3D (with parallel slices) from a PetscCellVector.
///
/// Reverses @ref makePetscCellVector: interior and X-boundary values are written to
/// @c result, forward boundary values to @c result.yup(), and backward boundary
/// values to @c result.ydown(). Cells outside the mapping (guard cells, wall
/// nodes, padding) are zero in all three.
///
/// @param vec       Source vector; must use a PetscCellMapping.
/// @param prototype Field3D whose mesh, coordinates, and metadata are copied to
///                  initialise the result.
/// @returns A newly allocated Field3D with split parallel slices.
Field3D toField3D(const PetscCellVector& vec, const Field3D& prototype);

namespace bout::petsc {
/// @brief The rows of a CSR matrix that this rank owns, in stored numbering.
///
/// Row @c i of this structure is the row <tt>local_rows[i]</tt> of the matrix,
/// where @c local_rows is the list given to @ref bout::petsc::readLocalCSR, normally
/// @ref PetscIndexMapping::localStoredIndices. The entries of row @c i are
/// <tt>cols[ptr[i]] ... cols[ptr[i + 1] - 1]</tt> and the same range of @c weights.
struct LocalCSR {
  std::vector<int> ptr{0};       ///< Offsets of the rows; size = number of rows + 1
  std::vector<int> cols;         ///< Column numbers, stored numbering
  std::vector<BoutReal> weights; ///< Weights of the entries
};

/// @brief Names and sizes of a CSR matrix in the grid, for @ref bout::petsc::readLocalCSR
struct CSRSpec {
  /// The grid variables are @c name_rows, @c name_columns and @c name_weights
  std::string name;
  int n_rows;                              ///< Number of rows of the whole matrix
  std::string n_rows_name;                 ///< Name of that number, for the error message
  int n_cols;                              ///< Columns must be in [0, n_cols)
  std::string n_cols_name;                 ///< Name of that number, for the error message
  std::string column_kind{"column index"}; ///< What a column is, for the error message
};

/// @brief Read the rows of a CSR matrix in the grid that this rank owns.
///
/// Every rank reads the whole @c name_rows array, but only the entries of
/// @c name_columns and @c name_weights in the owned rows, into std::vector so
/// that the memory is returned after the matrix is assembled. Sources that cannot
/// tell the size of an array without reading it (e.g. GridFromOptions) are read
/// in full instead.
///
/// The checks are made so that all ranks fail together with the same error. The
/// structure (number of rows, offsets non-decreasing, @c rows[0] = 0, last offset =
/// number of entries, same number of columns and weights) is checked on the whole
/// rows array, which every rank has. The columns are checked only on the owned
/// entries, and the result is combined between the ranks (one MPI_Allgather on
/// BoutComm), so this function is collective.
///
/// @param mesh       Mesh with the grid source.
/// @param spec       The matrix
/// @param local_rows Stored indices of the rows owned by this rank. Rows outside
///                   [0, spec.n_rows) are empty.
/// @throws BoutException on every rank if a check fails or an array is missing.
LocalCSR readLocalCSR(Mesh* mesh, const CSRSpec& spec,
                      const std::vector<int>& local_rows);

/// @brief Read a whole 1D array of the grid into a std::vector (T is int).
///
/// Not into an Array, whose memory is not returned to the system when it is freed.
///
/// @throws BoutException if the array is not found.
template <typename T>
std::vector<T> readGridArray(Mesh* mesh, const std::string& name);

/// @brief Read the values of a 1D array of the grid at the given indices.
///
/// Only the ranges of the array that are needed are read, as in @ref bout::petsc::readLocalCSR.
///
/// @param mesh    Mesh with the grid source.
/// @param name    Name of the array
/// @param indices Indices in the array. Indices outside the array give 0.
/// @returns One value for each index.
std::vector<BoutReal> readLocalValues(Mesh* mesh, const std::string& name,
                                      const std::vector<int>& indices);
} // namespace bout::petsc

/// @brief Type-safe sparse linear operator mapping from one space to another.
///
/// Wraps a PETSc Mat and enforces compatible space pairings at compile time via
/// the @p OutSpaceTag and @p InSpaceTag template parameters. The underlying matrix
/// stores values in PETSc's internal ordering; translation from mesh-file stored
/// column indices to PETSc column indices is performed during construction via a
/// post-multiplication by @ref PetscIndexMapping::getPetscToStored.
///
/// Operators are non-copyable but movable. Binary operations (addition, subtraction,
/// scalar multiplication, composition) return new operators without modifying
/// their operands, unless the rvalue-qualified @c operator*(BoutReal) overload is
/// selected, which scales in place.
///
/// @tparam OutSpaceTag Tag for the output (row) space.
/// @tparam InSpaceTag  Tag for the input (column) space.
template <typename OutSpaceTag, typename InSpaceTag>
class PetscOperator {
  using UniqueMat = bout::petsc::UniqueMat;

public:
  /// @brief Default constructor; produces an empty (unusable) operator.
  PetscOperator() = default;
  ~PetscOperator() = default;

  /// @brief Construct an operator from a CSR-format sparse matrix stored in the mesh.
  ///
  /// Assembles the PETSc matrix from stored (non-PETSc) row and column indices by
  /// calling @ref assembleFromCSR.
  ///
  /// @param out_mapping Shared mapping for the output (row) space.
  /// @param in_mapping  Shared mapping for the input (column) space.
  /// @param rows        CSR row-pointer array (size = number_of_rows + 1).
  /// @param cols        CSR column-index array, using stored (mesh-file) indices.
  /// @param weights     CSR nonzero-value array.
  PetscOperator(std::shared_ptr<const PetscIndexMapping> out_mapping,
                std::shared_ptr<const PetscIndexMapping> in_mapping, Array<int> rows,
                Array<int> cols, Array<BoutReal> weights)
      : out_mapping(std::move(out_mapping)), in_mapping(std::move(in_mapping)) {
    assembleFromCSR(ownedRows(rows, cols, weights));
    disableInodes();
  }

  /// @brief Construct an operator from the owned rows of a CSR matrix.
  ///
  /// @param out_mapping Shared mapping for the output (row) space.
  /// @param in_mapping  Shared mapping for the input (column) space.
  /// @param local       The rows of this rank, in the order of
  ///                    @c out_mapping->localStoredIndices(), see @ref bout::petsc::readLocalCSR.
  PetscOperator(std::shared_ptr<const PetscIndexMapping> out_mapping,
                std::shared_ptr<const PetscIndexMapping> in_mapping,
                const bout::petsc::LocalCSR& local)
      : out_mapping(std::move(out_mapping)), in_mapping(std::move(in_mapping)) {
    assembleFromCSR(local);
    disableInodes();
  }

  /// @brief Construct an operator from an already-assembled PETSc Mat.
  ///
  /// Takes ownership of @p mat.
  ///
  /// @param out_mapping Shared mapping for the output (row) space.
  /// @param in_mapping  Shared mapping for the input (column) space.
  /// @param mat         Pre-assembled PETSc Mat. Ownership is transferred.
  PetscOperator(std::shared_ptr<const PetscIndexMapping> out_mapping,
                std::shared_ptr<const PetscIndexMapping> in_mapping, UniqueMat mat)
      : out_mapping(std::move(out_mapping)), in_mapping(std::move(in_mapping)),
        mat_operator(std::move(mat)) {
    disableInodes();
  }

  // Operators are non-copyable (PETSc matrices are expensive to copy) but movable.
  PetscOperator(const PetscOperator&) = delete;
  PetscOperator& operator=(const PetscOperator&) = delete;
  PetscOperator(PetscOperator&&) noexcept = default;
  PetscOperator& operator=(PetscOperator&&) noexcept = default;

  /// @brief Apply the operator to a typed vector: @c result = A * rhs.
  ///
  /// @param rhs Input vector; must share the same mapping as this operator's
  ///            input space.
  /// @returns A new output-space vector holding the result.
  PetscSpaceVector<OutSpaceTag>
  operator()(const PetscSpaceVector<InSpaceTag>& rhs) const {
    ASSERT0(in_mapping == rhs.getMapping());
    PetscSpaceVector<OutSpaceTag> result(out_mapping);
    BOUT_DO_PETSC(MatMult(*this->mat_operator, rhs.raw(), result.raw()));
    return result;
  }

  /// @brief Apply the operator into an existing vector: @c result = A * rhs.
  ///
  /// Avoids allocating a new vector, e.g. for work vectors reused between calls.
  void apply(const PetscSpaceVector<InSpaceTag>& rhs,
             PetscSpaceVector<OutSpaceTag>& result) const {
    ASSERT0(in_mapping == rhs.getMapping());
    ASSERT0(out_mapping == result.getMapping());
    BOUT_DO_PETSC(MatMult(*this->mat_operator, rhs.raw(), result.raw()));
  }

  /// Output-space mapping (for allocating vectors to use with apply)
  const std::shared_ptr<const PetscIndexMapping>& outMapping() const {
    return out_mapping;
  }

  /// @brief Apply the operator to a Field3D: converts to a cell vector then applies.
  ///
  /// Only available when @p InSpaceTag is @ref CellSpaceTag and @p OutSpaceTag is
  /// not @ref CellSpaceTag. The Field3D is packed into a PetscCellVector via
  /// @ref makePetscCellVector before applying the matrix.
  ///
  /// @param rhs Source field; must have parallel slices split and allocated.
  /// @returns A new output-space vector holding the result.
  template <typename T = InSpaceTag, typename U = OutSpaceTag,
            typename = std::enable_if_t<std::is_same_v<T, CellSpaceTag>
                                        && !std::is_same_v<U, CellSpaceTag>>>
  PetscSpaceVector<OutSpaceTag> operator()(const Field3D& rhs) const {
    auto in = makePetscCellVector(
        std::static_pointer_cast<const PetscCellMapping>(in_mapping), rhs);
    return (*this)(in);
  }

  /// Apply operator to a Field3D, returning a Field3D.
  /// Enable if both input and output mapppings are in Cell Space
  template <typename T = InSpaceTag, typename U = OutSpaceTag,
            typename = std::enable_if_t<std::is_same_v<T, CellSpaceTag>
                                        && std::is_same_v<U, CellSpaceTag>>>
  Field3D operator()(const Field3D& rhs) const {
    auto in = makePetscCellVector(
        std::static_pointer_cast<const PetscCellMapping>(in_mapping), rhs);
    return toField3D((*this)(in), rhs);
  }

  /// @brief Return the transpose operator mapping from OutSpaceTag to InSpaceTag.
  ///
  /// Allocates a new PETSc Mat via MatTranspose (MAT_INITIAL_MATRIX). The mappings
  /// are swapped: the transposed operator's input mapping is this operator's output
  /// mapping, and vice versa.
  PetscOperator<InSpaceTag, OutSpaceTag> transpose() const {
    UniqueMat out{new Mat{nullptr}};
    BOUT_DO_PETSC(MatTranspose(*mat_operator, MAT_INITIAL_MATRIX, out.get()));
    return PetscOperator<InSpaceTag, OutSpaceTag>(in_mapping, out_mapping,
                                                  std::move(out));
  }

  /// @brief Return a new operator equal to @c (*this) + @p rhs.
  ///
  /// Both operands must share the same input and output mappings. Uses
  /// UNKNOWN_NONZERO_PATTERN, so the sparsity structure of the result may differ
  /// from either operand.
  ///
  /// @param rhs Operator to add; must have the same in/out mappings.
  PetscOperator operator+(const PetscOperator& rhs) const {
    ASSERT0(out_mapping == rhs.out_mapping);
    ASSERT0(in_mapping == rhs.in_mapping);
    UniqueMat out{new Mat{nullptr}};
    BOUT_DO_PETSC(MatDuplicate(*this->mat_operator, MAT_COPY_VALUES, out.get()));
    BOUT_DO_PETSC(MatAXPY(*out, 1.0, *rhs.mat_operator, UNKNOWN_NONZERO_PATTERN));
    return PetscOperator(out_mapping, in_mapping, std::move(out));
  }

  /// @brief Return a new operator equal to @c (*this) - @p rhs.
  ///
  /// Both operands must share the same input and output mappings. Uses
  /// UNKNOWN_NONZERO_PATTERN; see @ref operator+.
  ///
  /// @param rhs Operator to subtract; must have the same in/out mappings.
  PetscOperator operator-(const PetscOperator& rhs) const {
    ASSERT0(out_mapping == rhs.out_mapping);
    ASSERT0(in_mapping == rhs.in_mapping);
    UniqueMat out{new Mat{nullptr}};
    BOUT_DO_PETSC(MatDuplicate(*this->mat_operator, MAT_COPY_VALUES, out.get()));
    BOUT_DO_PETSC(MatAXPY(*out, -1.0, *rhs.mat_operator, UNKNOWN_NONZERO_PATTERN));
    return PetscOperator(out_mapping, in_mapping, std::move(out));
  }

  /// @brief Return a new operator equal to @c (*this) * @p scalar (lvalue overload).
  ///
  /// Duplicates the matrix before scaling, leaving @c *this unchanged.
  ///
  /// @param scalar Scalar multiplier.
  PetscOperator operator*(BoutReal scalar) const& {
    UniqueMat out{new Mat{nullptr}};
    BOUT_DO_PETSC(MatDuplicate(*this->mat_operator, MAT_COPY_VALUES, out.get()));
    BOUT_DO_PETSC(MatScale(*out, scalar));
    return PetscOperator(out_mapping, in_mapping, std::move(out));
  }

  /// @brief Scale this operator in place and return it (rvalue overload).
  ///
  /// More efficient than the lvalue overload when @c *this is a temporary,
  /// as no matrix duplication is needed.
  ///
  /// @param scalar Scalar multiplier.
  PetscOperator operator*(BoutReal scalar) && {
    BOUT_DO_PETSC(MatScale(*this->mat_operator, scalar));
    return std::move(*this);
  }

  /// @brief Return the underlying PETSc Mat handle (non-owning).
  ///
  /// Intended for use by the free @c operator* (matrix composition) and other
  /// low-level callers that need direct PETSc access.
  Mat raw() const { return *this->mat_operator; }

  /// @brief Return the shared mapping for the operator's output (row) space.
  const std::shared_ptr<const PetscIndexMapping>& getOutMapping() const {
    return out_mapping;
  }

  /// @brief Return the shared mapping for the operator's input (column) space.
  const std::shared_ptr<const PetscIndexMapping>& getInMapping() const {
    return in_mapping;
  }

  /// @brief Construct a diagonal operator from a vector of diagonal entries.
  ///
  /// Only available when @p OutSpaceTag == @p InSpaceTag (square, same-space
  /// operator). Builds an MPIAIJ matrix with one nonzero per row via
  /// MatDiagonalSet.
  ///
  /// @param mapping Shared mapping for both the row and column space.
  /// @param diag    Vector of diagonal values; must share @p mapping.
  /// @returns A new diagonal operator.
  static PetscOperator diagonal(std::shared_ptr<const PetscIndexMapping> mapping,
                                const PetscSpaceVector<OutSpaceTag>& diag) {
    static_assert(std::is_same_v<OutSpaceTag, InSpaceTag>,
                  "Diagonal operators require the same input and output space");
    UniqueMat out{new Mat{nullptr}};
    BOUT_DO_PETSC(MatCreate(BoutComm::get(), out.get()));
    BOUT_DO_PETSC(MatSetType(*out, MATMPIAIJ));
    BOUT_DO_PETSC(MatSetSizes(*out, mapping->localSize(), mapping->localSize(),
                              mapping->globalSize(), mapping->globalSize()));
    // Note: Off-diagonal blocks are empty because this is a square matrix
    BOUT_DO_PETSC(MatMPIAIJSetPreallocation(*out, 1, nullptr, 0, nullptr));
    BOUT_DO_PETSC(MatDiagonalSet(*out, diag.raw(), INSERT_VALUES));
    BOUT_DO_PETSC(MatAssemblyBegin(*out, MAT_FINAL_ASSEMBLY));
    BOUT_DO_PETSC(MatAssemblyEnd(*out, MAT_FINAL_ASSEMBLY));
    return PetscOperator(mapping, mapping, std::move(out));
  }

private:
  /// @brief Do not use the PETSc inode routines for this matrix.
  ///
  /// Local blocks of these matrices can contain runs of empty rows, which makes
  /// PETSc use its inode kernel, several times slower than the plain AIJ kernel.
  /// Only for the spaces of unstructured meshes (@ref PetscIndexMapping::noInodes),
  /// structured meshes keep PETSc's default.
  /// The matrix is already assembled, so it is assembled again to drop the
  /// inode data that PETSc created.
  void disableInodes() {
    if (!out_mapping->noInodes() and !in_mapping->noInodes()) {
      return;
    }
    BOUT_DO_PETSC(MatSetOption(*mat_operator, MAT_USE_INODES, PETSC_FALSE));
    BOUT_DO_PETSC(MatAssemblyBegin(*mat_operator, MAT_FINAL_ASSEMBLY));
    BOUT_DO_PETSC(MatAssemblyEnd(*mat_operator, MAT_FINAL_ASSEMBLY));
  }

  /// @brief The owned rows of a CSR matrix that is held in full.
  ///
  /// Rows beyond the end of @p rows are empty.
  ///
  /// @param rows    CSR row-pointer array (size = total_stored_rows + 1).
  /// @param cols    CSR column-index array in stored (mesh-file) numbering.
  /// @param weights CSR nonzero-value array.
  bout::petsc::LocalCSR ownedRows(const Array<int>& rows, const Array<int>& cols,
                                  const Array<BoutReal>& weights) const {
    bout::petsc::LocalCSR local;
    for (const int stored_row : out_mapping->localStoredIndices()) {
      if (stored_row >= 0 && stored_row + 1 < static_cast<int>(rows.size())) {
        for (int index = rows[stored_row]; index < rows[stored_row + 1]; ++index) {
          local.cols.push_back(cols[index]);
          local.weights.push_back(weights[index]);
        }
      }
      local.ptr.push_back(static_cast<int>(local.cols.size()));
    }
    return local;
  }

  /// @brief Assemble the operator matrix from the owned rows of a CSR matrix.
  ///
  /// Iterates over the locally owned output rows (@c out_mapping->localStoredIndices()),
  /// and inserts the nonzeros of each row using global PETSc row indices. Column
  /// indices are given in stored (mesh-file) numbering; the final matrix is obtained
  /// by post-multiplying the assembled temporary by
  /// @c in_mapping->getPetscToStored() to convert to PETSc column ordering.
  ///
  /// @param local The rows of this rank, one for each local row. See @ref bout::petsc::LocalCSR.
  void assembleFromCSR(const bout::petsc::LocalCSR& local) {
    const UniqueMat temp{new Mat{nullptr}};
    BOUT_DO_PETSC(MatCreate(BoutComm::get(), temp.get()));
    BOUT_DO_PETSC(MatSetType(*temp, MATMPIAIJ));
    BOUT_DO_PETSC(MatSetSizes(*temp, out_mapping->localSize(), in_mapping->localSize(),
                              out_mapping->globalSize(), in_mapping->globalSize()));

    PetscInt col_start{0};
    PetscInt col_end{0};
    BOUT_DO_PETSC(MatGetOwnershipRangeColumn(*temp, &col_start, &col_end));

    const PetscInt n_local = out_mapping->localSize();
    ASSERT1(static_cast<PetscInt>(local.ptr.size()) == n_local + 1);
    std::vector<PetscInt> d_nnz(n_local, 0);
    std::vector<PetscInt> o_nnz(n_local, 0);
    for (PetscInt local_row = 0; local_row < n_local; ++local_row) {
      for (int index = local.ptr[local_row]; index < local.ptr[local_row + 1]; ++index) {
        const PetscInt stored_col = local.cols[index];
        if (col_start <= stored_col && stored_col < col_end) {
          ++d_nnz[local_row];
        } else {
          ++o_nnz[local_row];
        }
      }
    }
    BOUT_DO_PETSC(MatMPIAIJSetPreallocation(*temp, 0,
                                            d_nnz.empty() ? nullptr : d_nnz.data(), 0,
                                            o_nnz.empty() ? nullptr : o_nnz.data()));

    for (PetscInt local_row = 0; local_row < n_local; ++local_row) {
      const int start = local.ptr[local_row];
      const int end = local.ptr[local_row + 1];
      if (end <= start) {
        continue;
      }
      const PetscInt petsc_row = out_mapping->rowStart() + local_row;
      BOUT_DO_PETSC(MatSetValues(*temp, 1, &petsc_row, end - start, &local.cols[start],
                                 &local.weights[start], INSERT_VALUES));
    }
    BOUT_DO_PETSC(MatAssemblyBegin(*temp, MAT_FINAL_ASSEMBLY));
    BOUT_DO_PETSC(MatAssemblyEnd(*temp, MAT_FINAL_ASSEMBLY));

    // Post-multiply by the stored→PETSc permutation to convert column numbering.
    UniqueMat out{new Mat{nullptr}};
    BOUT_DO_PETSC(MatMatMult(*temp, in_mapping->getPetscToStored(), MAT_INITIAL_MATRIX,
                             PETSC_DETERMINE, out.get()));
    mat_operator = std::move(out);
  }

  std::shared_ptr<const PetscIndexMapping> out_mapping; ///< Row-space mapping.
  std::shared_ptr<const PetscIndexMapping> in_mapping;  ///< Column-space mapping.
  UniqueMat mat_operator{new Mat{nullptr}};             ///< Underlying PETSc Mat.

  template <typename O, typename M, typename I>
  friend PetscOperator<O, I> operator*(const PetscOperator<O, M>& lhs,
                                       const PetscOperator<M, I>& rhs);
};

/// @brief Compose two compatible operators: @c result = lhs * rhs.
///
/// The output space of @p rhs must match the input space of @p lhs, enforced at
/// compile time by the @p MidSpaceTag parameter. The resulting operator maps from
/// @p rhs's input space to @p lhs's output space.
///
/// @tparam OutSpaceTag Output space of @p lhs and of the result.
/// @tparam MidSpaceTag Input space of @p lhs and output space of @p rhs.
/// @tparam InSpaceTag  Input space of @p rhs and of the result.
/// @param lhs Left (outer) operator.
/// @param rhs Right (inner) operator.
/// @returns A new operator representing the composition.
template <typename OutSpaceTag, typename MidSpaceTag, typename InSpaceTag>
PetscOperator<OutSpaceTag, InSpaceTag>
operator*(const PetscOperator<OutSpaceTag, MidSpaceTag>& lhs,
          const PetscOperator<MidSpaceTag, InSpaceTag>& rhs) {
  ASSERT0(lhs.in_mapping == rhs.out_mapping);
  typename PetscOperator<OutSpaceTag, InSpaceTag>::UniqueMat out{new Mat{nullptr}};
  BOUT_DO_PETSC(
      MatMatMult(lhs.raw(), rhs.raw(), MAT_INITIAL_MATRIX, PETSC_DETERMINE, out.get()));
  return PetscOperator<OutSpaceTag, InSpaceTag>(lhs.out_mapping, rhs.in_mapping,
                                                std::move(out));
}

/// @brief Operator mapping from cell space C to forward leg space L+.
using PetscForwardOperator = PetscOperator<ForwardLegSpaceTag, CellSpaceTag>;
/// @brief Operator mapping from cell space C to backward leg space L-.
using PetscBackwardOperator = PetscOperator<BackwardLegSpaceTag, CellSpaceTag>;
/// @brief Operator mapping from forward leg space L+ to cell space C.
using PetscForwardToCellOperator = PetscOperator<CellSpaceTag, ForwardLegSpaceTag>;
/// @brief Operator mapping from backward leg space L- to cell space C.
using PetscBackwardToCellOperator = PetscOperator<CellSpaceTag, BackwardLegSpaceTag>;
/// @brief Operator mapping within the cell space C.
using PetscCellOperator = PetscOperator<CellSpaceTag, CellSpaceTag>;
/// @brief Operator mapping within the forward leg space L+.
using PetscForwardLegOperator = PetscOperator<ForwardLegSpaceTag, ForwardLegSpaceTag>;
/// @brief Operator mapping within the backward leg space L-.
using PetscBackwardLegOperator = PetscOperator<BackwardLegSpaceTag, BackwardLegSpaceTag>;
/// @brief Operator mapping from cell space C to face-point space F.
using PetscCellToFacePointOperator = PetscOperator<FacePointSpaceTag, CellSpaceTag>;
/// @brief Operator mapping from face-point space F to cell space C.
using PetscFacePointToCellOperator = PetscOperator<CellSpaceTag, FacePointSpaceTag>;

/// @brief Factory that constructs cell-space and leg-space operators from mesh metadata.
///
/// On construction, reads all required fields and integer scalars from the mesh and
/// sets up the @ref PetscCellMapping, forward @ref PetscLegMapping, and backward
/// @ref PetscLegMapping. Individual primitive operators (interpolation, injection,
/// leg weights) are constructed on demand. The high-level set of parallel operators
/// needed for Support-Operator-Method diffusion is assembled by @ref getParallel.
class PetscOperators {
public:
  /// @brief Construct the operator factory from a BOUT++ mesh.
  ///
  /// Reads the following fields from @p mesh:
  ///   - @c cell_number, @c forward_cell_number, @c backward_cell_number (Field3D)
  ///   - @c total_cells, @c n_forward_legs, @c n_backward_legs (int)
  ///   - @c forward_leg_interior_number, @c forward_leg_boundary_number (Field3D)
  ///   - @c backward_leg_interior_number, @c backward_leg_boundary_number (Field3D)
  ///
  /// @param mesh Non-owning pointer to the BOUT++ mesh. Must outlive this object.
  /// @throws BoutException if any required field or scalar is missing from the mesh.
  explicit PetscOperators(Mesh* mesh);

  /// @brief The cell-space mapping C shared by all operators on this mesh.
  const PetscCellMappingPtr& cellMapping() const { return cell_mapping; }

  /// @brief Build the forward interpolation operator F: L+ ← C.
  ///
  /// Maps cell-space values to forward leg space using the CSR arrays stored in the
  /// mesh (@c forward_rows, @c forward_columns, @c forward_weights).
  PetscForwardOperator forward() const;

  /// @brief Build the backward interpolation operator B: L- ← C.
  ///
  /// Maps cell-space values to backward leg space using the CSR arrays stored in the
  /// mesh (@c backward_rows, @c backward_columns, @c backward_weights).
  PetscBackwardOperator backward() const;

  /// @brief Build the forward injection operator I+: L+ ← C.
  ///
  /// Places the value of each interior source cell into its corresponding forward leg
  /// row(s), with weight 1. Boundary leg rows point to the virtual boundary cell in C.
  PetscForwardOperator injectForward() const;

  /// @brief Build the backward injection operator I-: L- ← C.
  ///
  /// Analogous to @ref injectForward for the backward leg space.
  PetscBackwardOperator injectBackward() const;

  /// @brief Load the forward leg-weight vector w+: L+.
  ///
  /// Each entry holds the quadrature weight of the corresponding forward leg row,
  /// equal to the interior or boundary fraction of that leg's sub-sample integral.
  PetscForwardLegVector forwardLegWeights() const;

  /// @brief Load the backward leg-weight vector w-: L-.
  ///
  /// Analogous to @ref forwardLegWeights for the backward leg space.
  PetscBackwardLegVector backwardLegWeights() const;

  /// @brief Build a diagonal cell-space operator from a Field3D of values.
  ///
  /// @param f Field3D of diagonal entries; must have parallel slices allocated.
  /// @returns A diagonal PetscCellOperator.
  PetscCellOperator diagonal(const Field3D& f) const;

  /// @brief Build a diagonal forward-leg-space operator from a leg vector.
  ///
  /// @param v Forward leg vector of diagonal entries.
  /// @returns A diagonal PetscForwardLegOperator.
  PetscForwardLegOperator diagonal(const PetscForwardLegVector& v) const;

  /// @brief Build a diagonal backward-leg-space operator from a leg vector.
  ///
  /// @param v Backward leg vector of diagonal entries.
  /// @returns A diagonal PetscBackwardLegOperator.
  PetscBackwardLegOperator diagonal(const PetscBackwardLegVector& v) const;

  /// @brief Compute the forward (y+1) parallel slice using the same
  ///        interpolation weights used by the SOM parallel operators.
  ///
  /// Requires f.yup() to already hold valid values for the small subset of
  /// cells whose forward map lies entirely outside the domain (boundary
  /// virtual cells) -- these are inputs (e.g. from a physics boundary
  /// condition), not computed here.
  ///
  /// @param f Field whose yup() slice should be (re)computed. Must have
  ///          parallel slices allocated.
  /// @returns A Field3D containing the forward-interpolated values, indexed
  ///          the same way as f.yup() (i.e. at i.yp()). Points without an
  ///          interior forward leg are NaN on structured meshes and 0 on
  ///          unstructured meshes.
  Field3D computeYup(const Field3D& f) const;

  /// @brief Compute the backward parallel slice using the SOM weights.
  ///
  /// @param f Field whose ydown() slice should be (re)computed. Must have
  ///          parallel slices allocated.
  /// @returns A Field3D containing the backward-interpolated values, indexed
  ///          the same way as f.ydown() (i.e. at i.ym()). Points without an
  ///          interior backward leg are NaN on structured meshes and 0 on
  ///          unstructured meshes.
  Field3D computeYdown(const Field3D& f) const;

  /// @brief Collection of parallel differential operators assembled for the
  ///        Support Operator Method (SOM).
  ///
  /// All operators are constructed together in @ref getParallel so that intermediate
  /// quantities (leg weights, interpolated dl, dV) are shared correctly.
  ///
  /// Naming convention: the subscript on Grad/Div/Restrict refers to which side of
  /// the cell face the operator acts on, not the leg space it lives in.
  ///   - @c Grad_plus / @c Div_plus: forward-side half-step operators (C to L+).
  ///   - @c Grad_minus / @c Div_minus: backward-side half-step operators (C to L-).
  ///   - @c Restrict_minus = I+^T * W+: weighted restriction from L+ back to C,
  ///     paired with the minus-side gradient.
  ///   - @c Restrict_plus  = I-^T * W-: weighted restriction from L- back to C,
  ///     paired with the plus-side gradient.
  struct Parallel {
    /// Central parallel gradient: C ← C.
    PetscCellOperator Grad_par;
    /// Support-operator parallel divergence paired with Grad_par: C ← C.
    PetscCellOperator Div_par;
    /// Combined SOM parallel Laplacian (Div_par ∘ Grad_par): C ← C.
    PetscCellOperator Div_par_Grad_par;
    /// Cell volume J * dx * dy * dz (dy * dagp_us_volume on unstructured grids).
    Field3D dV;

    /// Half-step gradient on the backward (y-1) side: L- ← C.
    PetscBackwardOperator Grad_minus;
    /// Half-step gradient on the forward (y+1) side: L+ ← C.
    PetscForwardOperator Grad_plus;
    /// SOM divergence paired with Grad_plus: C ← L+.
    PetscForwardToCellOperator Div_minus;
    /// SOM divergence paired with Grad_minus: C ← L-.
    PetscBackwardToCellOperator Div_plus;

    /// Raw backward interpolation operator B: L- ← C.
    PetscBackwardOperator Backward;
    /// Raw forward interpolation operator F: L+ ← C.
    PetscForwardOperator Forward;

    /// Injection operator into backward leg space I-: L- ← C.
    PetscBackwardOperator Inject_minus;
    /// Injection operator into forward leg space I+: L+ ← C.
    PetscForwardOperator Inject_plus;

    /// Average interpolation to backward leg positions: L- ← C.
    PetscBackwardOperator Interp_minus;
    /// Average interpolation to forward leg positions: L+ ← C.
    PetscForwardOperator Interp_plus;

    /// Weighted restriction from L+ to C: I+^T * W+.
    PetscForwardToCellOperator Restrict_minus;
    /// Weighted restriction from L- to C: I-^T * W-.
    PetscBackwardToCellOperator Restrict_plus;

    /// 1 on interior legs, 0 on legs that end at a parallel boundary (L+)
    PetscForwardLegVector Interior_plus;
    /// 1 on interior legs, 0 on legs that end at a parallel boundary (L-)
    PetscBackwardLegVector Interior_minus;

    /// @brief Compute the SOM parallel diffusion Div_par(K * Grad_par(f)).
    ///
    /// Evaluates the half-step fluxes separately on each side, multiplies by the
    /// interpolated diffusion coefficient K, and averages the two divergence
    /// contributions.
    ///
    /// @param K Diffusion coefficient field; must have parallel slices allocated.
    /// @param f Field to differentiate; must have parallel slices allocated.
    /// @param bndry_flux If false, the flux through parallel boundaries (legs
    ///        ending at a boundary virtual cell) is set to zero, as in the
    ///        original method with bndry_flux = false (e.g. when a sheath
    ///        boundary condition removes the boundary heat flux separately).
    ///        If true, the flux through the boundary faces is included: on
    ///        unstructured meshes the full flux (boundary legs are weighted 2
    ///        in their half-operator), on structured meshes with weight 1 on
    ///        the boundary legs, as on the interior legs.
    /// @returns Field3D containing Div_par(K * Grad_par(f)) at interior cells.
    Field3D Div_par_K_Grad_par(const Field3D& K, const Field3D& f,
                               bool bndry_flux = true) const;

    /// Flux-reconstructed conservative divergence ("K2"), C ← L+:
    /// drop-in replacement for Div_minus (same sign and scaling, boundary
    /// legs included). Read from the grid file (k2_forward_rows/columns/
    /// weights) on first use, i.e. by the first call of @ref hasK2 or of a
    /// K2 operator; empty before that and if the grid has no K2 matrices.
    mutable std::optional<PetscForwardToCellOperator> Div_minus_k2;
    /// K2 divergence C ← L-, replacing Div_plus (k2_backward_*).
    mutable std::optional<PetscBackwardToCellOperator> Div_plus_k2;

    /// Leg quantities of this mesh needed to read the K2 matrices, kept by
    /// @ref getParallel if the grid has them until they are read
    struct K2Source {
      /// The operators that assembled this Parallel. Lifetime requirement:
      /// they must not be destroyed or moved before the first hasK2 / K2
      /// operator call of this Parallel (as in Cache, which releases Parallel
      /// first); otherwise this pointer dangles.
      const PetscOperators* operators;
      /// dV_leg / dl on the legs (scale of the conservation check)
      PetscForwardLegVector scale_plus;
      PetscBackwardLegVector scale_minus;
      /// 1 / dl of this mesh on the legs
      PetscForwardLegVector inv_dl_plus;
      PetscBackwardLegVector inv_dl_minus;
    };
    /// Set while the K2 matrices of the grid are not yet read; null if the
    /// grid has none or they have been read
    mutable std::shared_ptr<const K2Source> k2_source;
    /// Error of a failed K2 load: later uses rethrow it without reading
    /// the matrices again. Null if there was no error.
    mutable std::exception_ptr k2_error;

    /// True if the grid provides the K2 divergence matrices. Reads them and
    /// checks their consistency with this grid on the first call, so that
    /// grids whose K2 matrices are not used never read them. Collective (PETSc
    /// matrix assembly): call on all processors, as the K2 operators.
    /// A failed load is remembered: later calls rethrow the same error
    /// without reading again, and Div_minus_k2 / Div_plus_k2 stay unset.
    /// Not thread-safe (mutates members): call outside OpenMP regions.
    /// The PetscOperators that produced this Parallel must outlive the
    /// first call (see K2Source::operators, getParallel).
    /// @throws BoutException if the matrices are inconsistent with the grid
    bool hasK2() const;

    /// @brief Parallel diffusion Div_par(K * Grad_par(f)) with the K2
    /// divergence: as @ref Div_par_K_Grad_par (same leg fluxes, boundary
    /// treatment and bndry_flux option) with Div_minus / Div_plus replaced by
    /// Div_minus_k2 / Div_plus_k2. Conservative in the volume dV; the error of
    /// the divergence converges with the reconstruction order of the grid
    /// generator also on irregular meshes.
    ///
    /// @throws BoutException if the grid has no K2 matrices.
    Field3D Div_par_K_Grad_par_k2(const Field3D& K, const Field3D& f,
                                  bool bndry_flux = true) const;
  };

  /// @brief Assemble and return the full set of parallel SOM operators.
  ///
  /// Constructs all primitive operators (Forward, Backward, Inject_plus,
  /// Inject_minus, leg weights), derives the interpolation, gradient, restriction,
  /// and divergence operators, and returns them packaged in a @ref Parallel struct.
  /// Intermediate Field3D quantities (dl, dV) are computed from the mesh
  /// coordinates and boundary conditions are applied before use.
  ///
  /// @note If the grid has K2 matrices, the returned Parallel keeps a pointer
  /// to this PetscOperators until the K2 matrices are loaded (first
  /// Parallel::hasK2 or K2 operator call): this object must not be destroyed
  /// or moved before then.
  /// @returns A @ref Parallel struct containing all assembled operators.
  Parallel getParallel() const;

  /// Per-mesh cache of the operators, so that they are assembled once.
  ///
  /// The cache holds a shared_ptr to the operators; callers such as
  /// Div_par_K_Grad_par_mod hold them only for one call. The entries of a
  /// mesh are released when the mesh is destroyed (Mesh::~Mesh), and all
  /// entries in BoutFinalise before PetscFinalize. A caller that keeps its
  /// own copy beyond that would keep PETSc objects alive after PetscFinalize.
  class Cache {
  public:
    static std::shared_ptr<PetscOperators> get(Mesh* mesh);
    static std::shared_ptr<PetscOperators::Parallel> getParallel(Mesh* mesh);
    /// Release the operators of @p mesh (called by Mesh::~Mesh)
    static void release(Mesh* mesh);
    /// Release all cached operators (called by BoutFinalise)
    static void cleanup();

  private:
    static std::map<Mesh*, std::shared_ptr<PetscOperators>> petscOp;
    static std::map<Mesh*, std::shared_ptr<PetscOperators::Parallel>> parOp;
  };

private:
  /// Read the K2 divergence matrices of the grid into @p par and check
  /// their conservation (called by Parallel::hasK2 on first use). The 1/dl
  /// in the stored weights (lengths of the grid file metric) are converted
  /// to this mesh: dl_file / dl_mesh per leg.
  void loadK2(const Parallel& par, const Parallel::K2Source& source) const;

  mutable std::optional<PetscForwardOperator> cache_forward;
  mutable std::optional<PetscBackwardOperator> cache_backward;
  /// @brief Read a Field3D from the mesh, throwing if the field is absent.
  ///
  /// @param mesh Non-owning mesh pointer.
  /// @param name Field name as stored in the mesh file.
  /// @returns The requested Field3D.
  /// @throws BoutException if the field is not found.
  static Field3D meshGetField3D(Mesh* mesh, const std::string& name);

  /// @brief Read a 1D array from the mesh, throwing if absent.
  ///
  /// @tparam T   Element type (e.g. int or BoutReal).
  /// @param name Array name as stored in the mesh file.
  /// @returns The requested Array<T>.
  /// @throws BoutException if the array is not found.
  template <typename T>
  Array<T> meshGetArray(const std::string& name) const {
    Array<T> result;
    if (mesh->get(result, name) != 0) {
      throw BoutException("PetscOperators requires array '{}'", name);
    }
    return result;
  }

  /// @brief Read a scalar integer from the mesh, throwing if absent.
  ///
  /// @param name Scalar name as stored in the mesh file.
  /// @returns The requested integer value.
  /// @throws BoutException if the scalar is not found.
  int meshGetInt(const std::string& name) const;

  /// @brief Build a leg-space injection operator for the given direction.
  ///
  /// Iterates owned interior cells and inserts a unit entry for each interior or
  /// boundary leg row, mapping to the corresponding cell-space column. Column
  /// indices come from @p interior_leg_number and @p boundary_leg_number.
  ///
  /// @tparam LegTag     @ref ForwardLegSpaceTag or @ref BackwardLegSpaceTag.
  /// @param interior_leg_number Field3D of stored interior leg row numbers.
  /// @param boundary_leg_number Field3D of stored boundary leg row numbers.
  /// @param leg_mapping         Shared mapping for the leg space.
  /// @returns The assembled injection operator LegTag ← CellSpaceTag.
  template <typename LegTag>
  PetscOperator<LegTag, CellSpaceTag>
  buildInjection(const Field3D& interior_leg_number, const Field3D& boundary_leg_number,
                 std::shared_ptr<const PetscLegMapping> leg_mapping) const;

  /// @brief Load a leg-weight vector from a named mesh array.
  ///
  /// Reads the values of the flat array @p name from the mesh that this rank owns
  /// (see @ref bout::petsc::readLocalValues), and puts them into the local PETSc vector in the
  /// order of the mapping's stored index list. Stored indices that are out of range
  /// are assigned weight 0.
  ///
  /// @tparam LegVector  @ref PetscForwardLegVector or @ref PetscBackwardLegVector.
  /// @param name    Array name in the mesh file (e.g. "forward_leg_weights").
  /// @param mapping Shared mapping for the leg space.
  /// @returns A fully populated leg-weight vector.
  template <typename LegVector>
  LegVector loadLegWeights(const std::string& name,
                           std::shared_ptr<const PetscLegMapping> mapping) const {
    const auto values =
        bout::petsc::readLocalValues(mesh, name, mapping->localStoredIndices());
    LegVector out(mapping);
    PetscScalar* x{nullptr};
    BOUT_DO_PETSC(VecGetArray(out.raw(), &x));
    std::copy(values.begin(), values.end(), x);
    BOUT_DO_PETSC(VecRestoreArray(out.raw(), &x));
    return out;
  }

  /// @brief Mask over a leg space: 1 for interior legs, 0 for boundary legs.
  template <typename LegVector>
  LegVector interiorLegMask(const Field3D& boundary_leg_number,
                            std::shared_ptr<const PetscLegMapping> mapping) const {
    return legValues<LegVector>(boundary_leg_number, std::move(mapping), 1.0, 0.0);
  }

  /// @brief Vector over a leg space with @p interior on interior legs and
  /// @p boundary on legs that end at a parallel boundary.
  template <typename LegVector>
  LegVector legValues(const Field3D& boundary_leg_number,
                      std::shared_ptr<const PetscLegMapping> mapping, BoutReal interior,
                      BoutReal boundary) const {
    std::set<int> boundary_legs;
    cell_mapping->mapOwnedInteriorCells([&](PetscInt, const Ind3D& i, int) {
      const int leg = ROUND(boundary_leg_number[i]);
      if (leg >= 0) {
        boundary_legs.insert(leg);
      }
    });
    LegVector out(mapping);
    PetscScalar* x{nullptr};
    BOUT_DO_PETSC(VecGetArray(out.raw(), &x));
    const auto& local = mapping->localStoredIndices();
    for (PetscInt i = 0; i < static_cast<PetscInt>(local.size()); ++i) {
      x[i] = (boundary_legs.count(local[i]) != 0) ? boundary : interior;
    }
    BOUT_DO_PETSC(VecRestoreArray(out.raw(), &x));
    return out;
  }

  Mesh* mesh{nullptr};                     ///< Non-owning pointer to the BOUT++ mesh.
  PetscCellMappingPtr cell_mapping;        ///< Cell-space index mapping.
  PetscLegMappingPtr forward_leg_mapping;  ///< Forward leg-space index mapping.
  PetscLegMappingPtr backward_leg_mapping; ///< Backward leg-space index mapping.
  Field3D forward_leg_interior_number;     ///< Stored interior leg numbers for L+.
  Field3D forward_leg_boundary_number;     ///< Stored boundary leg numbers for L+.
  Field3D backward_leg_interior_number;    ///< Stored interior leg numbers for L-.
  Field3D backward_leg_boundary_number;    ///< Stored boundary leg numbers for L-.
};

/// @brief Build the Neumann boundary operator N : C → C.
///
/// For each cell that has a forward or backward boundary virtual cell,
/// copies the adjacent interior cell value into the virtual cell row.
/// All other rows are identity. Used to ensure Restrict_minus has non-zero
/// rows for boundary cells so that boundary conditions propagate into
/// Grad_par and Div_par.
///
/// @param direction   Which Y boundary cells will be set
///
/// @returns A PetscCellOperator representing the Neumann boundary mapping.
PetscCellOperator makeNeumannOperator(const PetscCellMappingPtr& mapping,
                                      BoundaryDirection direction);

#else

#warning PETSc not available. No PetscOperators.

#endif // BOUT_HAS_PETSC

#endif // BOUT_PETSC_OPERATORS
