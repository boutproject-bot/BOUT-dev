.. _sec-parallel-transforms:

Parallel Transforms
===================

In most BOUT++ simulations the Y coordinate is parallel to the
magnetic field. In particular if the magnetic field :math:`\mathbf{B}`
can be expressed as

.. math::
   \mathbf{B} = \nabla z \times \nabla x

then the Clebsch operators can be used. See section :ref:`sec-diffops`
for more details.

The structure of the magnetic field can be simple, as in a slab
geometry, but in many cases it is quite complicated. In a tokamak, for
example, the magnetic shear causes deformation of grid cells and
numerical issues. One way to overcome this is to transform between
local coordinate systems, interpolating in the toroidal (Z) direction
when calculating gradients along the magnetic field. This is called
the *shifted metric* method. In more general geometries such as
stellarators, the magnetic field can have a 3D structure and
stochastic regions. In this case the interpolation becomes 2D (in X
and Z), and is known as the Flux Coordinate Independent (FCI) method.

To handle these different cases in the same code, the BOUT++ mesh
implements different `ParallelTransform` classes. Each `Field3D` class
contains a pointer to the values up and down in the Y direction,
called yup and ydown.  These values are calculated during
communication (unless explicitly disabled, see
:ref:`sec-aligned-transform`)::

   Field3D f(0.0);  // f allocated, set to zero
   f.yup();    // error: f.yup not allocated

   mesh->communicate(f);
   f.yup(); // ok

   f.ydown()(0,1,0); // ok


In the case of slab geometry, yup and ydown point to the original
field (f).  For this reason the value of f along the magnetic field
from f(x,y,z) is given by f.ydown(x,y-1,z) and f.yup(x,y+1,z). To take
a centred difference along Y using the Field3D iterators (section
:ref:`sec-iterating`)::

   Field3D result;
   result.allocate(); // Need to allocate before indexing

   for(const auto &i : result.region(RGN_NOBNDRY)) {
     result[i] = f.yup()[i.yp()] - f.ydown()[i.ym()];
   }

Note the use of yp() and ym() to increase and decrease the Y index.

Parallel derivatives or interpolations can also be calculated by
transforming to a globally field aligned grid,
:ref:`sec-aligned-transform`. This method is also used as a fallback
when the input does not have parallel slices calculated when using
:ref:`sec-shifted-metric`.

Field-aligned grid
------------------

The default `ParallelTransform` is the identity transform, which sets
yup() and ydown() to point to the same field. In the input options the
setting is

.. code-block:: cfg

   [mesh:paralleltransform]
   type = identity


This then uses the `ParallelTransformIdentity` class to calculate the
yup and ydown fields.

This is mostly useful for slab geometries, where for a straight magnetic field
the grid is either periodic in the y-direction or ends on a y-boundary. By
setting the global option ``TwistShift = true`` and providing a ``ShiftAngle``
in the gridfile or ``[mesh]`` options a branch cut can be introduced between
the beginning and end of the y-domain.

`ParallelTransformIdentity` can also be used in non-slab geometries. Then
``TwistShift = true`` should be set so that a twist-shift boundary condition is
applied on closed field lines, as field-line following coordinates are not
periodic in poloidal angle. Note that it is not recommended to use
`ParallelTransformIdentity` with toroidal geometries, as magnetic shear will
make the radial derivatives inaccurate away from the outboard midplane (which
is normall chosen as the zero point for the integrated shear).

.. _sec-shifted-metric:

Shifted metric
--------------

The shifted metric method is selected using:

.. code-block:: cfg

   [mesh:paralleltransform]
   type = shifted

so that mesh uses the `ShiftedMetric` class to calculate parallel
transforms.  During initialisation, this class reads a quantity zShift
from the input or grid file. If zShift is not found then qinty is read
instead. If qinty is not found then the angle is zero, and this method
becomes the same as the identity transform.  For each X and Z index,
the zShift variable should contain the toroidal angle of a magnetic
field line at :math:`z=0` starting at :math:`\phi=0` at a reference
location :math:`\theta_0`:

.. math::

   \mathtt{zShift} = \int_{\theta_0}^\theta \frac{B_\phi h_\theta}{B_\theta R} d\theta

Note that here :math:`\theta_0` does not need to be constant in X
(radius), since it is only the relative shifts between Y locations
which matters.

When BOUT++ is built with CUDA, the shifted-metric implementation also
has a GPU path for the ``shiftZ`` work used to calculate parallel
slices during communication. This is most useful in the standard
shifted-metric workflow with

.. code-block:: cfg

   [mesh:paralleltransform]
   type = shifted
   calcParallelSlices_on_communicate = true

If ``calcParallelSlices_on_communicate = false`` is used, BOUT++ is in
the aligned-transform mode described below, so those precomputed
parallel slices are not generated on communicate.

Special handling is needed for parallel boundary conditions, see
:ref:`sec-parallel-bc-shifted-metric`.

.. _sec-aligned-transform:

Aligned transform
-----------------

The aligned transform method is a variation of shifted metric.
Parallel derivatives are calculated by transforming their argument to
a globally field aligned mesh, by toroidal interpolation using zShift,
calculating the derivative or interpolation on the globally aligned
grid, and then transforming the result back to the standard toroidal
grid.

The aligned transform scheme is implemented using the
``ShiftedMetric`` class for parallel transforms, by disabling the
calculation of parallel slices. Select it by using:

.. code-block:: cfg

   [mesh:paralleltransform]
   type = shifted
   calcParallelSlices_on_communicate = false

With these settings, inputs to parallel derivative or interpolation
operators will be implicitly transformed to the globally aligned grid,
and the results transformed back.

Using implicit transformations can result in more interpolations than
absolutely necessary being done. For example, when using y-staggered
grids, most variables will need both a parallel interpolation between
``CELL_CENTRE`` and ``CELL_YLOW`` and also at least one parallel
derivative. To optimise such cases, the field aligned version of a
variable can be calculated and stored in a separate object. BOUT++
operators return their result on the same grid as the input argument,
so if the result of an operation on a field aligned variable is needed
on the toroidal grid, it must be transformed explicitly. For example,
parallel diffusion of a variable ``f`` in this scheme might look
something like::

    f_aligned = toFieldAligned(f);

    ddt(f) = D_par * fromFieldAligned(Grad2_par2(f_aligned));

Special handling is needed for parallel boundary conditions, see
:ref:`sec-parallel-bc-aligned-transform`.

.. _sec-shifted-metric-map:

Shifted metric with a map
-------------------------

For meshes whose cells are not stored in field-line order along Y, for
example meshes that are unstructured in X and Y but structured in Z,
the neighbour of each cell along the magnetic field can be given by a
map in the grid file instead:

.. code-block:: cfg

   [mesh:paralleltransform]
   type = shiftedmap

For ``forward`` and ``backward``, the grid file contains 2D variables
``pmap_forward_x`` and ``pmap_forward_y`` (the global X index, counting
guard cells, and the Y index of the neighbour) and ``pmap_forward_dzeta``,
the toroidal angle by which the field line advances from the cell to
the neighbour. Where the field line crosses a branch cut this angle
includes the twist-shift, so ``ShiftAngle`` is not used. The
`ShiftedMetricMap` class then calculates the
parallel slices by shifting the neighbour's values in Z with FFTs, as
the shifted metric method does for the neighbour at Y+1. On a mesh
stored in field-line order the two methods give the same slices.

Where a field line ends on a target, ``pmap_forward_x`` is below the
interior (``-1``) or beyond it (``nx``), as ``forward_xt_prime`` on FCI
grids. The cell then gets a point half a cell away in the inner or
outer parallel boundary region, and parallel boundary conditions
(:ref:`sec-parallel-bc-fci`) set its slice there; until then the slice
holds the cell's own values. As on FCI meshes, the default Y boundary
iterator visits only the outer regions, so targets are normally marked
with ``nx``.

With two Y guard cells (``MYG = 2``) each field also gets the slices two
steps along the field, from the neighbours' neighbours: the map is applied
twice and the angles are added. A field line that ends after its first
step gets a boundary point with offset 2, as on FCI meshes, and the
parallel boundary conditions set the second slice to the first slice of
the cell at the target, shifted in z to where the field line reaches that
cell. BOUT++ needs at least as many cells in Y as Y guard cells, so the
grid must then store its cells in at least two rows.

Transport across the flux surfaces needs each cell's neighbours in that
direction too. They are optional grid variables: ``xmap_inner_x``,
``xmap_inner_y``, ``xmap_outer_x`` and ``xmap_outer_y`` give the neighbour
at ``x - 1`` and at ``x + 1`` of the structured grid the cells came from
(indices as for ``pmap``, ``-1`` if there is none), at the same z. With
them ``FV::Div_a_Grad_perp_FCI`` is the perpendicular diffusion operator
of field-aligned meshes, ``FV::Div_a_Grad_perp``: its X flux goes through
these neighbours with the metric of the two cells, and its Y and Z fluxes
use the parallel slices, so the grid file needs no operator data.

The x guard cells of the structured grid can be stored as cells of the
list, marked in ``xmap_boundary`` (1 ``core``, 2 ``pf``, 3 ``sol``; 0 for
the cells of the domain). Each must be stored one row above the cell it
bounds (same x, ``y + 1``). They become boundary regions of these names,
so the boundary conditions of the structured grid, for example
``bndry_core = dirichlet(1.2)`` and ``bndry_all = neumann``, set them as
they set a guard cell. They are not evolved by the time solver, have no
neighbours along the field and are not targets.
``zoidberg.shiftedmap.recast(..., radial=True)`` writes all of this.

Cells need not come from a structured grid. A mesh of flux-tube cells of
any shape in the poloidal plane, for example one that follows the wall,
has no metric tensor to take the flux across the field from. Its grid file
gives a coefficient for each face instead (in the unit of length of the
grid file, per radian):

- ``xmap_inner_coef``, ``xmap_outer_coef``: towards the radial neighbours;
- ``xmap_forward_coef``, ``xmap_backward_coef``: towards the neighbours
  along the field, whose faces are in general not normal to the flux
  surfaces and so also carry a flux across the field;
- ``xmap_forward_radial_coef``, ``xmap_backward_radial_coef``: the part of
  the latter two that belongs to the gradient across the flux surfaces.

With these ``FV::Div_a_Grad_perp`` is the sum over a cell's four faces of
``a * coef * (f_neighbour - f)`` divided by ``J dx dy``, the volume of the
cell per radian, with the neighbours at the same z: the operator for
fields that do not vary in z. A cell of the list that only fills the
array is marked 4 in ``xmap_boundary``.

Two values per face are not enough where the line between the two cell
centres does not cross the face at right angles: the flux then does not
converge as the cells get smaller. For such skewed faces the grid file can
give, for each side and k = 0, 1, ..., a cell ``xmap_<side>_skew_<k>_x``,
``xmap_<side>_skew_<k>_y`` and a weight ``xmap_<side>_skew_<k>_w``. Their
weighted sum is a correction ``C`` that the operator adds to
``coef * (f_neighbour - f)``. Usually ``C`` is the difference of ``f``
between the two ends of the face, each end interpolated from the cells
around it. The correction is bounded,
``C M / sqrt(M^2 + C^2)`` with ``M = skew_limit * sqrt(A^2 + (skew_smooth * h * coef)^2)``,
where ``A`` is the two-point term and ``h`` the harmonic mean of ``|f|``
in the two cells; ``mesh:paralleltransform:skew_limit`` (default 1, 0
switches the correction off) and ``skew_smooth`` (default 1) set the
bound. The correction is taken from the average of ``f`` over z;
variations in z keep the two-point flux.
``zoidberg.shiftedmap.recast_faces`` writes such a grid, and the
``shiftedmap`` Laplacian inversion (:ref:`sec-laplacian`) solves on it.

For the E x B advection of fields that vary in z the grid file gives a
further coefficient per face, ``xmap_inner_exb`` and so on: the length of
the face along the flux surface over the poloidal field, with the sign of
the face's outward normal. ``FV::ExBAdvectionShiftedMap`` takes the flow
out of a cell through a face, per unit of the advected field, as this
coefficient times the difference in z of the potential on the face, and
the advected field from the cell the flow leaves. This is the
approximation of field-aligned turbulence codes: a step across the field
within the flux surface is a step in z. The neighbours along the field are
taken from the parallel slices.

The potential at one z drives the rest of the flow, which is all of it for
a potential that does not vary in z. Each face has two edges in the
toroidal direction, one at each end, and the flow through the face is
R Bt / B^2 times the difference of the potential between them
(``xmap_inner_exb_poloidal`` and so on, with a sign that goes around the
cell). For a face towards the inner or outer neighbour that is the
difference along the field; for a face towards the neighbours along the
field it is the difference across the flux surfaces, which gives the flow
within the flux surface from the radial electric field. The operator takes
these differences between the potential on two opposite faces of a cell,
averaged over the two cells at the face, when called with ``poloidal``.
The potential on a face is ``cell + face * (neighbour - cell)`` with
``xmap_inner_face`` and so on from the grid file: where the face is between
the two cell centres, one half if the grid does not say.

Called with a slope limiter (any of the limiters of ``fv_ops.hxx``), the
operator takes the advected field on each face from the cell the flow
leaves and its two neighbours in that direction instead of the value of
the cell: second order where the field is smooth. The same positions of
the faces enter, so that the slope is right next to a neighbour of another
size. A cell where the field line ends, or without a radial neighbour,
uses its own value in place of the missing neighbour's; parallel boundary
values in the slices are not read.

The divergence of these flows is not that of the E x B velocity. If the
grid file also
has the flux of curl(b / B) out of each cell through its faces
(``xmap_inner_curl`` and so on) and the coefficient ``curl_z`` of the
derivative in z, the operator removes the divergence of the flows and adds
the advected field times curl(b / B) . Grad(potential), which is the
divergence of b x Grad(potential) / B, from those fluxes. With a uniform
advected field it returns that term alone: the divergence of the
diamagnetic current if the "potential" is the pressure.

As with the FCI method, fields cannot be transformed to a field-aligned
grid, and with 3D metrics the metric at the neighbours is read from the
grid file (``forward_g_22`` etc., and ``forward_g_22_2`` etc. for the
second slices; these may be 2D), as are
the Y faces (``g_22_cell_ylow``, ``By``, ``By_cell_ylow`` etc.). The area
of a Y face is taken from the cell on one side, so a cell and its
neighbours along the field must have the same ``dx``, as on a
field-aligned mesh; this is checked when the transform is created.
``zoidberg.shiftedmap`` writes such grids from structured tokamak grids.

.. _sec-fci:

FCI method
----------

To use the FCI method for parallel transforms, set

.. code-block:: cfg

   [mesh:paralleltransform]
   type = fci

which causes the `FCITransform` class to be used for parallel
transforms.  This reads four variables (3D fields) from the input
grid: `forward_xt_prime`, `forward_zt_prime`, `backward_xt_prime`, and
`backward_zt_prime`. These give the cell indices, not in general
integers, in the forward (yup) and backward (ydown) directions. These
are arranged so that forward_xt_prime(x,y,z) is the x index at
y+1. Hence f.yup()(x,y+1,z) is calculated using
forward_xt_prime(x,y,z) and forward_zt_prime(x,y,z), whilst
f.ydown()(x,y-1,z) is calculated using backward_xt_prime(x,y,z) and
backward_zt_prime(x,y,z).

Tools for calculating these mappings include Zoidberg, a Python tool
which carries out field-line tracing and generates FCI inputs.

For PETSc-based support-operator discretisations built from these FCI mappings,
see :ref:`sec-parallel-operators-petsc-fci`.

Special handling is needed for parallel boundary conditions, see
:ref:`sec-parallel-bc-fci`.

.. _sec-fci-unstructured:

Unstructured poloidal meshes
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

FCI can also be used when every poloidal plane is an unstructured
triangle mesh. Such grids are generated by the ``zoidberg.unstructured``
Python module, whose docstring describes the grid-file contract in full.
In brief:

- The nodes of each poloidal plane are stored along x, and ``nz = 1``
  (``nx = n_nodes + 2*MXG``, ``MXG = 1``, ``MYG = 1``; grids with another
  ``nz`` are refused when the mesh is loaded, and ``MYG`` other than 1
  when the FCI maps are made). The x guard
  cells are padding, not used by any unstructured operator; Dirichlet
  wall nodes, if any, are inside the x range (see below). Index
  neighbours in
  x and z are therefore *not* geometric neighbours, so operators that use
  x/z index stencils (e.g. ``DDX``, ``Delp2``, Laplacian inversions) are
  not valid on these meshes.
- The grid integer ``unstructured = 1`` marks the mesh
  (`Mesh::isUnstructured`).
- Parallel slices are computed with precomputed interpolation weights,
  using the support-operator data read by `PetscOperators`. This requires
  PETSc and

  .. code-block:: cfg

     [mesh:paralleltransform:xzinterpolation]
     type = precomputed

  (other interpolation types are refused).
  ``integrateParallelSlices`` is not supported and stops with an error.

- ``forward/backward_xt_prime`` only classify points: ``MXG + k`` if the
  field line from node ``k`` stays in the domain, ``-1`` or ``nx`` if it
  hits an inner or outer wall. Parallel boundary points use the node
  position as the intersection, so function-valued parallel boundary
  conditions are evaluated there. Points below ``xstart`` (inner wall
  hits) go into the inner parallel boundary regions (``xin``), the others
  (outer wall hits, and with zoidberg also the ends of field lines that
  leave a domain that is not periodic in y) into the outer ones
  (``xout``).
- The parallel boundary of `Coordinates::getYBoundary` (``YBoundary``,
  used for example by the Hermes-3 sheath boundary conditions) is chosen on
  FCI meshes with the options ``mesh:outer_x`` (default ``true``: the
  outer regions, in both directions along the field) and ``mesh:inner_x``
  (default ``false``: the inner regions). So by default ``YBoundary``
  takes the outer wall hits only; set ``mesh:inner_x = true`` to include
  the inner wall hits. ``mesh:lower_y`` and ``mesh:upper_y`` are only read
  on meshes that are not FCI.
- `FV::Div_a_Grad_perp_FCI_unstructured::create` returns the perpendicular
  diffusion operator of unstructured meshes (`FV::Div_a_Grad_perp_FCI` is
  for structured meshes only), which applies
  sparse matrices from the grid file (node-centred finite volumes in the
  poloidal plane). Upwinding uses a reconstruction of ``a`` from the side
  with the larger value (zoidberg writes the order-4 fit around that node,
  evaluated at the face point), and the flow diagnostics are the R and Z
  components of the cell-averaged flux vector; both need the optional
  ``dagp_us_left/right`` and ``dagp_us_flowR/flowZ`` matrices, which
  zoidberg writes only on request (``build_grid_data(..., upwinding=True,
  flows=True)``). They are read on the first call that uses them; such a
  call on a grid without them throws.

- The grid integer ``wall_layout`` must be 1: grids without it, or with
  another value (written by older zoidberg versions, which stored the wall
  nodes in the x guard cells), are refused when the mesh is loaded;
  regenerate them with the current zoidberg.
- Perpendicular Dirichlet walls: grids generated with
  ``dirichlet_walls=True`` keep the wall nodes in ``xstart..xend``, at any
  x (zoidberg spreads them evenly along x between the evolving nodes, so
  that every processor holds about the same number of evolving and of
  wall nodes), so ``NXPE`` only has to divide the number of nodes. The
  walls can have any shape, for example flux surfaces or the boundary of
  a gmsh mesh. The grid variable ``wall_node`` marks them (0 evolving
  node, 1 inner wall, 2 outer wall; the same at every z). They form the
  boundary regions ``wall_in`` and
  ``wall_out`` (locations ``xin`` and ``xout``, so ``bndry_xin`` and
  ``bndry_xout``, or ``bndry_wall_in`` and ``bndry_wall_out``, set them)
  and the region ``RGN_WALL_NODES``; ``RGN_EVOLVING`` is ``RGN_NOBNDRY``
  without them (3D regions only: evolving a ``Field2D`` or ``Vector2D`` on
  an unstructured mesh is refused). Wall nodes are not evolved; set them with the
  ``dirichlet_node`` boundary condition, which evaluates the value at each
  wall node (``dirichlet`` would place the boundary half way to the
  neighbouring x index, which is not a geometric neighbour here). Any
  other x boundary condition read from the input for a wall region,
  including the default ``dirichlet`` and modifiers around
  ``dirichlet_node``, stops with an error. The wall nodes are part of the
  solver state, but their time derivatives are set to zero after the
  right-hand side in ``Solver::run_rhs`` (used by CVODE and PVODE) and in
  ``run_convective``, also after the MMS sources, and their MMS error is
  not counted; the diffusive path of split-operator solvers
  (``run_diffusive``, e.g. ARKODE implicit, imex-bdf2, split-rk) is not
  covered. Their parallel slices are their own values, and they are never
  parallel boundary points. The PETSc cell mapping (``PetscCellMapping``)
  treats them as the inner and outer x boundary cells, so its evolving
  cells are those of ``RGN_EVOLVING``; a processor may hold only wall
  nodes (then it has no evolving cells). Norms and sums over the evolving
  cells should use ``RGN_EVOLVING`` rather than ``RGN_NOBNDRY``, and
  post-processing should select the wall nodes by ``wall_node``, not by
  their x index.
- The grid integer ``wall_placement`` records where the wall nodes are
  along x: 1 if zoidberg spread them, 0 if they are at the two x ends or
  no node was moved (grids without walls); grids written before it existed
  have none, which counts as 0. Both describe the same mesh, with the
  nodes at other x indices. Dump and restart files are indexed by x, so a
  restart file from a run on a grid with the other placement would be read
  with its values at the wrong nodes: BOUT++ writes ``wall_placement`` to
  the dump and restart files and refuses to restart from a file whose
  ``wall_placement`` differs from the grid's (absent counts as 0 on both
  sides). Restart with the grid the restart file was written with; a
  regenerated grid of the same mesh may have the other placement.
  A restart file written without ``wall_placement`` (by BOUT++ before
  this variable was written, or by a tool such as ``boutdata.restart.create``
  that does not copy scalars) counts as 0: if it came from a grid with
  ``wall_placement = 1``, add the integer ``wall_placement = 1`` to the
  restart files by hand.

Because x and z are index coordinates, input expressions should use the
grid geometry instead (an expression in x or z for a field stops with an
error unless ``input:allow_index_coordinates = true``; in boundary-condition
values it only gives a warning), for example

.. code-block:: cfg

   [input:grid_variables]
   R = field3d
   Z = field3d

and then ``gridvar:R`` and ``gridvar:Z`` in expressions. See
``tests/MMS/spatial/fci-unstructured`` for an example.
