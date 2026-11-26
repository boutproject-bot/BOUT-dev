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

As with the FCI method, fields cannot be transformed to a field-aligned
grid, ``MYG = 1``, and with 3D metrics the metric at the neighbours is
read from the grid file (``forward_g_22`` etc.; these may be 2D), as are
the Y faces (``g_22_cell_ylow``, ``By``, ``By_cell_ylow`` etc.). The area
of a Y face is taken from the cell on one side, so a cell and its
neighbours along the field must have the same ``dx``, as on a
field-aligned mesh; this is checked when the transform is created.
``zoidberg.shiftedmap`` writes such grids from structured tokamak grids.

If the cells are those of an unstructured poloidal mesh
(:ref:`sec-fci-unstructured`) and ``nz > 1``, the stored perpendicular
operator (``FV::Div_a_Grad_perp_FCI``) acts on each Z plane in turn: the
cell numbers and matrices in the grid file describe one plane and do
not grow with ``nz``. FCI itself needs ``nz = 1`` on unstructured
meshes.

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
  (``nx = n_nodes + 2*MXG``, ``MYG = 1``). Without perpendicular walls
  ``MXG = 1`` and the x guard cells are padding, not used by any
  unstructured operator; with Dirichlet walls they hold the wall nodes
  (see below). Index neighbours in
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

  The sparse products exchange the data they need between processors, so
  ``mesh->communicate`` does not exchange the y guard cells on these
  meshes. With a single poloidal plane per processor the y guard cells are
  as large as the plane itself.

- ``forward/backward_xt_prime`` only classify points: ``MXG + k`` if the
  field line from node ``k`` stays in the domain, ``-1`` or ``nx`` if it
  hits an inner or outer wall. Parallel boundary points use the node
  position as the intersection, so function-valued parallel boundary
  conditions are evaluated there.
- `FV::Div_a_Grad_perp_FCI::create` returns an implementation that applies
  sparse matrices from the grid file (node-centred finite volumes in the
  poloidal plane). Upwinding uses a reconstruction of ``a`` from the side
  with the larger value (zoidberg writes the order-4 fit around that node,
  evaluated at the face point), and the flow diagnostics are the R and Z
  components of the cell-averaged flux vector; both need the optional
  ``dagp_us_left/right`` and ``dagp_us_flowR/flowZ`` matrices (older grids
  without them throw on upwinding and return zero flows).

- Perpendicular Dirichlet walls: grids generated with
  ``dirichlet_walls=True`` store the wall nodes in the x guard cells
  (``MXG`` = number of wall nodes per side). The walls can have any shape,
  for example flux surfaces or the boundary of a gmsh mesh. Wall nodes are
  not evolved; set them with the ``dirichlet_node`` boundary condition,
  which evaluates the value at each guard cell (``dirichlet`` would place
  the boundary half way to the neighbouring x index, which is not a
  geometric neighbour here). Any other x boundary condition read from the
  input for such a region, including the default ``dirichlet`` and
  modifiers around ``dirichlet_node``, stops with an error.
  Because ``MXG`` guard cells are exchanged
  between processors, ``NXPE > 1`` needs at least ``MXG`` evolving nodes
  per processor: the automatic processor split respects this, and an
  explicit ``NXPE`` that violates it stops at start-up and names an upper
  bound for ``NXPE``.
- Wall nodes inside the x range: grids with the grid integer
  ``wall_layout = 1`` (zoidberg ``wall_layout=1``) keep the wall nodes in
  ``xstart..xend`` (inner walls, evolving nodes, outer walls) with
  ``MXG = 1``, so ``NXPE`` only has to divide the number of nodes. The
  grid variable ``wall_node`` marks them (0 evolving node, 1 inner wall, 2
  outer wall; the same at every z). They form the boundary regions
  ``wall_in`` and ``wall_out`` (locations ``xin`` and ``xout``, so
  ``bndry_xin`` and ``bndry_xout``, or ``bndry_wall_in`` and
  ``bndry_wall_out``, set them, with the same ``dirichlet_node`` rule) and
  the region ``RGN_WALL_NODES``; ``RGN_EVOLVING`` is ``RGN_NOBNDRY``
  without them. They are part of the solver state, but their time
  derivatives are set to zero after the right-hand side in
  ``Solver::run_rhs`` (used by CVODE and PVODE) and in ``run_convective``,
  also after the MMS sources, and their MMS error is not counted; the
  diffusive path of split-operator solvers (``run_diffusive``, e.g. ARKODE
  implicit, imex-bdf2, split-rk) is not covered. Their parallel slices are
  their own values, and they are never parallel boundary points. Cell numbers and matrices are the same as for the default
  layout (``wall_layout`` absent or 0); restart files of the two layouts
  are not interchangeable (``nx`` differs). Other values of
  ``wall_layout`` stop with an error.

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
