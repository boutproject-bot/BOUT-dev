#!/usr/bin/env python3
#
# ShiftedMetricMap (paralleltransform type = shiftedmap): the neighbour of
# each cell along the magnetic field comes from a map in the grid file and
# the toroidal shift to it is applied with FFTs in z.
#
# A sheared slab with closed field lines (4 x 8 cells, nz = 16, zShift
# varying in x and y, with a twist-shift at the branch cut) is run with
# ShiftedMetric, and the same cells are stored in a shuffled order along x
# (y of size 1) with the map and run with ShiftedMetricMap, on one and on
# two processors. For every cell the forward and backward parallel slices
# and Grad_par must agree to round-off, and the slices must match the field
# evaluated at the shifted points. The shift, and the twist at the cut,
# each change the slices by order one.
#
# Open field lines: the same cells with targets after the last and before
# the first y (marked as outer going forward, as inner going backward) and
# one cell with targets on both sides. A parallel Dirichlet condition of
# third order sets the slices at the targets; they must match the
# extrapolation through the boundary value half a cell away, of second
# order for the cell with two targets, and the target points must be in
# the expected boundary regions.
#
# Single null: a tokamak-like grid with a core (closed field lines, twist
# at the branch cut), a private flux region below the X-point and a scrape
# off layer, recast as above with the neighbours of BOUT++'s single-null
# topology and both targets marked as outer. ShiftedMetric on the
# structured grid and the map must both match the field at the shifted
# points, and the map the boundary condition at the targets.
#
# Two y guard cells (MYG = 2): the slices two steps along the field are the
# neighbours' neighbours. On the closed slab they must agree with
# ShiftedMetric's and with the field at the twice-shifted points. On the
# single null, a field line that ends after its first step has a boundary
# point with offset 2, and after the boundary condition the second slice of
# its cell must equal the first slice of the cell at the target, shifted in
# z to where the field line reaches that cell. BOUT++
# needs at least as many cells in y as y guard cells, so these grids store
# the cells in two rows. The finite-volume fluxes with limited face values
# are compared on grids whose shifts are whole z cells, where they must be
# those of the field-aligned operators on the closed slab, and on the
# single null those found with one y guard cell, targets included.
#
# Transport across the flux surfaces: a closed slab and a single null with
# x guard cells and a metric that varies in x and y are recast by
# zoidberg.shiftedmap.recast(radial=True), which adds each cell's neighbours
# in x and stores the guard cells as boundary cells. Div(a Grad_perp g) on
# the map (FV::Div_a_Grad_perp_FCI) must equal FV::Div_a_Grad_perp on the
# structured grid to round-off, with the same boundary conditions (Dirichlet
# at the core and the outer edge, Neumann elsewhere) applied to the
# boundary cells by name; with upwinding the X flux must be the upwind one.
# The conduction along the field (Div_par_K_Grad_par_mod) must also equal
# the field-aligned one: the recast grid has g_22 at its y faces chosen so.

import pathlib
import shutil

import numpy as np
import pytest
from boutdata.collect import collect
from boututils.run_wrapper import build_and_log, launch, launch_safe
from netCDF4 import Dataset
from zoidberg import shiftedmap

NX, NY, NZ = 4, 8, 16
TOLERANCE = 1e-12
DY = 2 * np.pi / NY
TARGET_VALUE = 0.3  # parallel_dirichlet_o3(0.3) in test_shiftedmap.cxx
TWO_TARGETS = (1, 3)  # (x, y) of the cell with targets on both sides
COUNTS = ("points_xin_fwd", "points_xin_bwd", "points_xout_fwd", "points_xout_bwd")
COUNTS += ("ybndry_up", "ybndry_down")
FLUXES = ("fv_mod", "fv_fvv")  # finite-volume divergences of f v and f v v


def field(x, y, z):
    """Band-limited in z (modes 2 and 5 of 8), so that FFT shifts are exact"""
    return np.sin(2 * z + 0.9 * y + x) + 0.4 * np.cos(5 * z - 2 * y + 0.3 * x)


def q(x):
    """Toroidal turns of a field line per poloidal turn"""
    return 0.3 + 0.1 * x


def zshift(x, y):
    """Sheared, and not periodic: it grows by 2 pi q(x) per poloidal turn"""
    return q(x) * y + 0.7 * (x + 1) * np.sin(y)


# Cell indices; along a field line y continues past the branch cut
X, J = np.meshgrid(np.arange(NX), np.arange(NY), indexing="ij")
Z = np.arange(NZ) * 2 * np.pi / NZ
F = field(X[..., None], J[..., None] * DY, Z)


def write(name, nx, ny, values, shift_angle, topology=None):
    with Dataset(name, "w") as d:
        d.createDimension("x", nx)
        d.createDimension("y", ny)
        d.createDimension("z", NZ)
        integers = {"nx": nx, "ny": ny, "nz": NZ} | (topology or {})
        for var, value in integers.items():
            d.createVariable(var, "i4")[...] = value
        d.createVariable("ShiftAngle", "f8", ("x",))[...] = shift_angle
        for var, value in values.items():
            dims = ("x", "y", "z")[: np.ndim(value)]
            d.createVariable(var, "f8", dims)[...] = value


def shuffle(ny, seed):
    """A random order of the NX * ny cells along x: cell number x * ny + y
    is stored at position[x * ny + y], and xs, ys are the structured
    indices of the stored cells"""
    order = np.random.default_rng(seed).permutation(NX * ny)
    xs, ys = np.divmod(order, ny)
    return np.argsort(order), xs, ys


def uniform_metric(ncells, dy):
    """A uniform metric for cells stored along x, with y of size 1. With an
    FCI-like transform BOUT++ also reads the metric in the parallel slices
    (the neighbours' values). Everything is 2D (x, y): the grid file stays
    the size of an axisymmetric one"""
    uniform = {"dx": 1, "d2x": 0, "d2y": 0, "g_11": 1, "g_22": 1, "g_33": 1}
    uniform |= {"g_13": 0, "g11": 1, "g22": 1, "g33": 1, "g13": 0, "Bxy": 1}
    uniform |= {"dy": dy}
    # The y faces, which BOUT++ reads from the grid on FCI-like meshes for
    # the finite-volume operators
    faces = ("By", "By_cell_ylow", "By_cell_yhigh", "g_22_cell_ylow", "g_22_cell_yhigh")
    values = {var: np.ones((ncells, 1)) for var in faces}
    for var, value in uniform.items():
        values[var] = np.full((ncells, 1), float(value))
        if var not in ("dx", "d2x", "d2y"):
            for name in ("forward", "backward"):
                values[f"{name}_{var}"] = values[var]
                # Read with two y guard cells: the metric two steps along
                values[f"{name}_{var}_2"] = values[var]
    return values


def make_grids():
    # Structured: cell (x, y), neighbour (x, y +- 1); zShift jumps by
    # ShiftAngle at the branch cut
    write(
        "structured.nc",
        NX,
        NY,
        {
            "dx": np.ones((NX, NY, NZ)),
            "dy": np.full((NX, NY, NZ), DY),
            # Uniform spacing (else BOUT++ differentiates dx, which needs x guards)
            "d2x": np.zeros((NX, NY, NZ)),
            "d2y": np.zeros((NX, NY, NZ)),
            "zShift": zshift(X, J * DY),
            "f_test": F,
        },
        2 * np.pi * q(np.arange(NX)),
    )
    # The same cells, shuffled along x with y of size 1
    position, xs, ys = shuffle(NY, seed=3)
    values = uniform_metric(NX * NY, DY) | {"f_test": F[xs, ys][:, None, :]}
    for name, step in (("forward", 1), ("backward", -1)):
        values[f"pmap_{name}_x"] = position[xs * NY + (ys + step) % NY][:, None]
        values[f"pmap_{name}_y"] = np.zeros((NX * NY, 1))
        # Toroidal angle by which the field line advances to the neighbour,
        # along the line: across the branch cut it includes the twist-shift
        dzeta = zshift(xs, (ys + step) * DY) - zshift(xs, ys * DY)
        values[f"pmap_{name}_dzeta"] = dzeta[:, None]
    # No branch cut in y here: the twist is part of the map
    write("mapped.nc", NX * NY, 1, values, np.zeros(NX * NY))

    # Open field lines: targets beyond the last and the first y, marked as
    # outer (nx) going forward and as inner (-1) going backward
    two_targets = (xs == TWO_TARGETS[0]) & (ys == TWO_TARGETS[1])
    for name, step, mark in (("forward", 1, NX * NY), ("backward", -1, -1)):
        ends = (ys + step < 0) | (ys + step >= NY) | two_targets
        pmap = values[f"pmap_{name}_x"]
        values[f"pmap_{name}_x"] = np.where(ends[:, None], mark, pmap)
    write("mapped_open.nc", NX * NY, 1, values, np.zeros(NX * NY))
    return xs, ys


def run(name, nproc, args):
    path = pathlib.Path(name)
    path.mkdir(exist_ok=True)
    shutil.copy("data/BOUT.inp", path)
    status, out = launch_safe(
        f"./test_shiftedmap -d {name} {args}", nproc=nproc, pipe=True
    )
    path.joinpath("run.log").write_text(out)
    assert status == 0, out
    result = {
        var: collect(var, path=name, info=False, xguards=False, yguards=False)
        for var in (*("f_up", "f_down", "grad_par", "f_up2", "f_down2"), *FLUXES)
    }
    counts = (*COUNTS, "ybndry_second")
    return result | {var: int(collect(var, path=name, info=False)) for var in counts}


def open_field_lines(closed):
    """Expected slices on open field lines, from those on closed ones"""
    ends = {1: J == NY - 1, -1: J == 0}
    two_targets = (X == TWO_TARGETS[0]) & (J == TWO_TARGETS[1])
    result = {}
    for var, other, step in (("f_up", "f_down", 1), ("f_down", "f_up", -1)):
        # Quadratic through the target value half a cell away, the cell, and
        # the cell's other neighbour; linear without that neighbour
        o3 = 8 / 3 * TARGET_VALUE - 2 * F + closed[other] / 3
        o2 = 2 * TARGET_VALUE - F
        result[var] = np.where(ends[step][..., None], o3, closed[var])
        result[var] = np.where(two_targets[..., None], o2, result[var])
    # The cells next to the cell with two targets still see it
    result["grad_par"] = (result["f_up"] - result["f_down"]) / (2 * DY)
    return result


def slice_at(step, dzeta):
    """The field in the cell at y + step, at z + dzeta"""
    yn = ((J + step) % NY) * DY
    return field(X[..., None], yn[..., None], Z + dzeta[..., None])


def test_shiftedmap():
    xs, ys = make_grids()
    build_and_log("ShiftedMetricMap")

    structured = run("structured", 1, "mesh:file=structured.nc")
    # Expected slices: the field at the neighbour, at the z the field line reaches
    expected = {}
    for var, step in (("f_up", 1), ("f_down", -1)):
        expected[var] = slice_at(step, zshift(X, (J + step) * DY) - zshift(X, J * DY))

    failures = []
    for var in ("f_up", "f_down"):
        error = np.max(np.abs(structured[var] - expected[var]))
        if error > TOLERANCE:
            failures.append(
                f"ShiftedMetric {var} differs from the field by {error:.2e}"
            )
    # Neither the shift nor the twist at the cut is small
    unshifted = slice_at(1, np.zeros((NX, NY)))
    untwisted = slice_at(1, zshift(X, ((J + 1) % NY) * DY) - zshift(X, J * DY))
    for name, other in (("shift", unshifted), ("twist", untwisted)):
        size = np.max(np.abs(expected["f_up"] - other))
        print(f"the {name} changes the slices by up to {size:.2f}")
        if size < 0.1:
            failures.append(f"the {name} is too small to test ({size:.2e})")

    # Target points: none on closed field lines. On open ones NZ per target
    # cell, forward ones outer and backward ones inner; the default y
    # boundary iterator visits the outer ones
    none = dict.fromkeys(COUNTS, 0)
    targets = (NX + 1) * NZ
    open_points = none | {"points_xout_fwd": targets, "points_xin_bwd": targets}
    open_points |= {"ybndry_up": targets}
    expected_open = open_field_lines(expected)
    size = np.max(np.abs(expected_open["f_up"] - expected["f_up"]))
    print(f"the targets change the slices by up to {size:.2f}")
    if size < 0.1:
        failures.append(f"the targets are too small to test ({size:.2e})")

    def check_points(label, result, expected_points):
        points = {var: result[var] for var in COUNTS}
        if points != expected_points:
            failures.append(f"{label}: target points {points}, not {expected_points}")

    check_points("ShiftedMetric", structured, none)
    for nproc, args in ((1, "NXPE=1"), (2, "NXPE=2")):
        for grid, reference, points in (
            ("mapped", structured, none),
            ("mapped_open", expected_open, open_points),
        ):
            mapped = run(
                f"{grid}_np{nproc}",
                nproc,
                f"{args} mesh:file={grid}.nc mesh:paralleltransform:type=shiftedmap",
            )
            label = f"{grid}, {nproc} rank(s)"
            for var in ("f_up", "f_down", "grad_par"):
                # Back to the structured layout: mapped cell u is (xs[u], ys[u])
                error = np.max(np.abs(mapped[var][:, 0, :] - reference[var][xs, ys]))
                print(f"{label}: {var} differs by {error:.2e}")
                if error > TOLERANCE:
                    failures.append(f"{label}: {var} differs by {error:.2e}")
            check_points(label, mapped, points)

    # The area of a y face is taken from the cell on one side, so a cell
    # whose dx differs from its neighbours' must be refused
    shutil.copy("mapped.nc", "mapped_bad_dx.nc")
    with Dataset("mapped_bad_dx.nc", "a") as d:
        d["dx"][0, 0] = 1.5 * d["dx"][0, 0]
    path = pathlib.Path("mapped_bad_dx")
    path.mkdir(exist_ok=True)
    shutil.copy("data/BOUT.inp", path)
    status, out = launch(
        f"./test_shiftedmap -d {path} mesh:file=mapped_bad_dx.nc "
        "mesh:paralleltransform:type=shiftedmap",
        nproc=1,
        pipe=True,
    )
    if status == 0 or "the y faces need the same dx" not in out:
        failures.append("a dx that differs between neighbours was not refused")
    assert not failures, failures


# Single null, 4 x 12 cells: inside the separatrix (x < IXSEPS1) the inner
# leg (y <= JYSEPS1_1) and the outer leg (y > JYSEPS2_2) form the private
# flux region below the X-point, and the core in between is closed, with a
# twist at its branch cut. BOUT++ connects these regions only at processor
# boundaries in y, so ShiftedMetric runs on SN_NYPE processors in y.
SN_NY, SN_NYPE = 12, 3
IXSEPS1, JYSEPS1_1, JYSEPS2_2 = 2, 3, 7
SN_DY = 2 * np.pi / SN_NY


def sn_zshift(x, j):
    return 0.4 * (x + 1) * j + 0.7 * np.sin(j * SN_DY + x)


def single_null_neighbours(step):
    """For each cell (x, y): the y of its neighbour along y + step in
    BOUT++'s single-null topology (-1 at a target), and the toroidal angle
    the field line advances to it"""
    x, j = np.meshgrid(np.arange(NX), np.arange(SN_NY), indexing="ij")
    inside = x < IXSEPS1
    core = inside & (j > JYSEPS1_1) & (j <= JYSEPS2_2)
    yn = j + step
    if step == 1:
        cut = core & (j == JYSEPS2_2)
        yn[cut] = JYSEPS1_1 + 1
        yn[inside & (j == JYSEPS1_1)] = JYSEPS2_2 + 1  # inner leg to outer leg
    else:
        cut = core & (j == JYSEPS1_1 + 1)
        yn[cut] = JYSEPS2_2
        yn[inside & (j == JYSEPS2_2 + 1)] = JYSEPS1_1  # outer leg to inner leg
    target = (yn < 0) | (yn >= SN_NY)
    yn = np.where(target, -1, yn)
    twist = np.where(cut, step * 2 * np.pi * q(x), 0.0)
    dzeta = sn_zshift(x, yn) - sn_zshift(x, j) + twist
    return yn, np.where(target, 0.0, dzeta)


def make_single_null():
    x, j = np.meshgrid(np.arange(NX), np.arange(SN_NY), indexing="ij")
    f = field(x[..., None], j[..., None] * SN_DY, Z)
    topology = {"ixseps1": IXSEPS1, "ixseps2": NX, "jyseps1_1": JYSEPS1_1}
    topology |= {"jyseps2_1": SN_NY // 2, "jyseps1_2": SN_NY // 2}
    topology |= {"jyseps2_2": JYSEPS2_2, "ny_inner": SN_NY // 2}
    write(
        "single_null.nc",
        NX,
        SN_NY,
        {
            "dx": np.ones(x.shape),
            "dy": np.full(x.shape, SN_DY),
            "d2x": np.zeros(x.shape),
            "d2y": np.zeros(x.shape),
            "zShift": sn_zshift(x, j),
            "f_test": f,
        },
        2 * np.pi * q(np.arange(NX)),
        topology,
    )
    ncells = NX * SN_NY
    position, xs, ys = shuffle(SN_NY, seed=5)
    values = uniform_metric(ncells, SN_DY) | {"f_test": f[xs, ys][:, None, :]}
    for name, step in (("forward", 1), ("backward", -1)):
        yn, dzeta = (a[xs, ys] for a in single_null_neighbours(step))
        # Both targets outer, so that the default y boundary iterator visits them
        neighbour = np.where(yn < 0, ncells, position[xs * SN_NY + yn])
        values[f"pmap_{name}_x"] = neighbour[:, None]
        values[f"pmap_{name}_y"] = np.zeros((ncells, 1))
        values[f"pmap_{name}_dzeta"] = dzeta[:, None]
    write("single_null_mapped.nc", ncells, 1, values, np.zeros(ncells))
    return f, xs, ys


def test_shiftedmap_single_null():
    f, xs, ys = make_single_null()
    build_and_log("ShiftedMetricMap")

    x = np.broadcast_to(np.arange(NX)[:, None], (NX, SN_NY))
    expected = {}
    targets = {}
    for var, step in (("f_up", 1), ("f_down", -1)):
        yn, dzeta = single_null_neighbours(step)
        yn_angle = (np.maximum(yn, 0) * SN_DY)[..., None]
        expected[var] = field(x[..., None], yn_angle, Z + dzeta[..., None])
        targets[var] = (yn < 0)[..., None]

    failures = []
    structured = run("single_null", SN_NYPE, f"NYPE={SN_NYPE} mesh:file=single_null.nc")
    for var in ("f_up", "f_down"):
        # Away from the targets, where ShiftedMetric's slices use y guard cells
        difference = np.abs(structured[var] - expected[var])
        error = np.max(np.where(targets[var], 0.0, difference))
        print(f"single null, ShiftedMetric: {var} differs by {error:.2e}")
        if error > TOLERANCE:
            failures.append(f"ShiftedMetric {var} differs by {error:.2e}")

    # On the map, the third-order Dirichlet condition at the targets
    along = dict(expected)
    for var, other in (("f_up", "f_down"), ("f_down", "f_up")):
        o3 = 8 / 3 * TARGET_VALUE - 2 * f + along[other] / 3
        expected[var] = np.where(targets[var], o3, along[var])
    expected["grad_par"] = (expected["f_up"] - expected["f_down"]) / (2 * SN_DY)
    points = NX * NZ
    expected_points = {"points_xin_fwd": 0, "points_xin_bwd": 0}
    expected_points |= {"points_xout_fwd": points, "points_xout_bwd": points}
    expected_points |= {"ybndry_up": points, "ybndry_down": points}
    for nproc in (1, 2):
        mapped = run(
            f"single_null_mapped_np{nproc}",
            nproc,
            f"NXPE={nproc} mesh:file=single_null_mapped.nc "
            "mesh:paralleltransform:type=shiftedmap",
        )
        label = f"single null map, {nproc} rank(s)"
        for var in ("f_up", "f_down", "grad_par"):
            error = np.max(np.abs(mapped[var][:, 0, :] - expected[var][xs, ys]))
            print(f"{label}: {var} differs by {error:.2e}")
            if error > TOLERANCE:
                failures.append(f"{label}: {var} differs by {error:.2e}")
        found = {var: mapped[var] for var in COUNTS}
        if found != expected_points:
            failures.append(f"{label}: target points {found}, not {expected_points}")
    assert not failures, failures


def fold(source, target):
    """Store the cells of a grid with y of size 1 in two rows: BOUT++ needs
    at least as many cells in y as y guard cells. Cell u becomes
    (u // 2, u % 2)"""
    with Dataset(source) as d:
        ncells = len(d.dimensions["x"])
        values = {
            var: np.asarray(d[var][...])
            for var in d.variables
            if d[var].dimensions[:2] == ("x", "y")
        }
    for name in ("forward", "backward"):
        neighbour = values[f"pmap_{name}_x"]
        inside = (neighbour >= 0) & (neighbour < ncells)
        # Targets keep their marks: below the interior, or beyond it
        marks = np.where(neighbour < 0, -1, ncells // 2)
        values[f"pmap_{name}_x"] = np.where(inside, neighbour // 2, marks)
        values[f"pmap_{name}_y"] = np.where(inside, neighbour % 2, 0)
    values = {var: v.reshape(ncells // 2, 2, *v.shape[2:]) for var, v in values.items()}
    write(target, ncells // 2, 2, values, np.zeros(ncells // 2))


def whole_cells(angle):
    """The nearest angle that is a whole number of z cells"""
    dz = 2 * np.pi / NZ
    return np.round(np.asarray(angle) / dz) * dz


def with_whole_cells(source, target, replace=None):
    """Copy a grid with its toroidal shifts rounded to whole z cells, where
    shifting a field in z commutes with a limiter"""
    shutil.copy(source, target)
    with Dataset(target, "a") as d:
        for var in (
            "zShift",
            "ShiftAngle",
            "pmap_forward_dzeta",
            "pmap_backward_dzeta",
        ):
            if var in d.variables:
                d[var][...] = whole_cells(d[var][...])
        for var, value in (replace or {}).items():
            d[var][...] = value


def unfold(result, variables):
    """Back to one row: cell (x, y) of two rows is cell 2 x + y"""
    return {var: result[var].reshape(-1, NZ) for var in variables}


def two_steps(step):
    """Single null: for each cell (x, y) the y two steps along the field (-1
    if the field line has ended) and the angle it advances, and whether the
    line ends after its first step"""
    x = np.broadcast_to(np.arange(NX)[:, None], (NX, SN_NY))
    yn, dzeta = single_null_neighbours(step)
    first = np.maximum(yn, 0)
    second = np.where(yn < 0, -1, yn[x, first])
    angle = dzeta + dzeta[x, first]
    return second, angle, (yn >= 0) & (second < 0)


def test_shiftedmap_two_slices():
    xs, ys = make_grids()
    f, sn_xs, sn_ys = make_single_null()
    fold("mapped.nc", "mapped_two_rows.nc")
    fold("single_null_mapped.nc", "single_null_two_rows.nc")
    build_and_log("ShiftedMetricMap")
    failures = []

    def compare(label, result, reference, variables, mask=None):
        for var in variables:
            difference = np.abs(result[var] - reference[var])
            if mask is not None:
                difference = np.where(mask[var], 0.0, difference)
            error = np.max(difference)
            print(f"{label}: {var} differs by {error:.2e}")
            if error > TOLERANCE:
                failures.append(f"{label}: {var} differs by {error:.2e}")

    # Closed slab: ShiftedMetric and the field two steps along
    slices = ("f_up", "f_down", "f_up2", "f_down2")
    structured = run("structured_myg2", 1, "MYG=2 mesh:file=structured.nc")
    expected = {}
    for var, step in (("f_up", 1), ("f_down", -1), ("f_up2", 2), ("f_down2", -2)):
        expected[var] = slice_at(step, zshift(X, (J + step) * DY) - zshift(X, J * DY))
    compare("ShiftedMetric, MYG = 2", structured, expected, slices)
    size = np.max(np.abs(expected["f_up2"] - expected["f_up"]))
    print(f"the second step changes the slices by up to {size:.2f}")
    if size < 0.1:
        failures.append(f"the second step is too small to test ({size:.2e})")
    for nproc in (1, 2):
        mapped = run(
            f"mapped_myg2_np{nproc}",
            nproc,
            f"MYG=2 NXPE={nproc} mesh:file=mapped_two_rows.nc "
            "mesh:paralleltransform:type=shiftedmap",
        )
        mapped = unfold(mapped, slices) | {"ybndry_second": mapped["ybndry_second"]}
        reference = {var: structured[var][xs, ys] for var in slices}
        compare(f"mapped, MYG = 2, {nproc} rank(s)", mapped, reference, slices)
        if mapped["ybndry_second"] != 0:
            failures.append("closed field lines have boundary points")

    # The fluxes with limited face values must be those of the field-aligned
    # operators. To round-off only if the shifts are whole z cells: the
    # field-aligned operators limit along field lines through other points
    # in z, and a limiter does not commute with interpolation
    turn = whole_cells(2 * np.pi * q(np.arange(NX)))
    aligned = whole_cells(zshift(X, J * DY))
    with_whole_cells("structured.nc", "structured_whole.nc")
    replace = {}
    for name, step in (("forward", 1), ("backward", -1)):
        crossed = (ys + step) // NY  # +-1 across the branch cut
        there = aligned[xs, (ys + step) % NY] + crossed * turn[xs]
        replace[f"pmap_{name}_dzeta"] = (there - aligned[xs, ys]).reshape(-1, 2)
    with_whole_cells("mapped_two_rows.nc", "mapped_whole.nc", replace)
    structured = run("structured_whole", 1, "MYG=2 mesh:file=structured_whole.nc")
    size = min(np.max(np.abs(structured[var])) for var in FLUXES)
    if size < 0.1:
        failures.append(f"the fluxes are too small to test ({size:.2e})")
    mapped = run(
        "mapped_whole",
        2,
        "MYG=2 NXPE=2 mesh:file=mapped_whole.nc mesh:paralleltransform:type=shiftedmap",
    )
    reference = {var: structured[var][xs, ys] for var in FLUXES}
    compare("mapped, whole z cells", unfold(mapped, FLUXES), reference, FLUXES)

    # Single null: the field two steps along, and the targets
    x = np.broadcast_to(np.arange(NX)[:, None], (NX, SN_NY))
    expected, ends_first, ends_second = {}, {}, {}
    for var, step in (("f_up", 1), ("f_down", -1)):
        yn, dzeta = single_null_neighbours(step)
        angle = (np.maximum(yn, 0) * SN_DY)[..., None]
        expected[var] = field(x[..., None], angle, Z + dzeta[..., None])
        ends_first[var] = yn < 0
        second, dzeta2, ends_second[var] = two_steps(step)
        angle = (np.maximum(second, 0) * SN_DY)[..., None]
        expected[var + "2"] = field(x[..., None], angle, Z + dzeta2[..., None])
    # Third-order Dirichlet condition: the quadratic through the target value
    # half a cell beyond the last cell, that cell and the one before it, one
    # and two cells beyond the last cell
    along = dict(expected)
    for var, other in (("f_up", "f_down"), ("f_down", "f_up")):
        yn, dzeta = single_null_neighbours(1 if var == "f_up" else -1)
        first = np.maximum(yn, 0)
        at_target = ends_first[var][..., None]
        one = 8 / 3 * TARGET_VALUE - 2 * f + along[other] / 3
        two = 8 * TARGET_VALUE - 9 * f + 2 * along[other]
        expected[var] = np.where(at_target, one, along[var])
        # A line that ends after its first step: the second slice is the
        # first slice of the cell at the target, at the z the line reaches
        modes = np.fft.rfft(one[x, first], axis=-1)
        phase = np.exp(1j * np.arange(NZ // 2 + 1) * dzeta[..., None])
        shifted = np.fft.irfft(modes * phase, NZ, axis=-1)
        second = np.where(ends_second[var][..., None], shifted, along[var + "2"])
        expected[var + "2"] = np.where(at_target, two, second)
    size = np.max(np.abs(expected["f_up2"] - along["f_up2"]))
    print(f"the targets change the second slices by up to {size:.2f}")
    if size < 0.1:
        failures.append(f"the targets are too small to test ({size:.2e})")

    # With one y guard cell the faces of the neighbours are the slices of
    # the face fields. With shifts of whole z cells those are the
    # neighbours' own values, so the fluxes must be the same with one and
    # with two y guard cells, targets included
    with_whole_cells("single_null_mapped.nc", "single_null_whole.nc")
    with_whole_cells("single_null_two_rows.nc", "single_null_whole_two_rows.nc")
    transform = "mesh:paralleltransform:type=shiftedmap"
    one_slice = run("sn_whole_myg1", 1, f"mesh:file=single_null_whole.nc {transform}")
    one_slice = {var: one_slice[var][:, 0, :] for var in FLUXES}
    size = min(np.max(np.abs(one_slice[var])) for var in FLUXES)
    if size < 0.1:
        failures.append(f"the fluxes are too small to test ({size:.2e})")
    two_slices = run(
        "sn_whole_myg2",
        2,
        f"MYG=2 NXPE=2 mesh:file=single_null_whole_two_rows.nc {transform}",
    )
    compare(
        "single null, whole z cells, fluxes with MYG = 2 and 1",
        unfold(two_slices, FLUXES),
        one_slice,
        FLUXES,
    )

    # NZ points per cell at a target and per cell one step before it
    points = 2 * NX * NZ
    expected_points = {"points_xin_fwd": 0, "points_xin_bwd": 0}
    expected_points |= {"points_xout_fwd": points, "points_xout_bwd": points}
    expected_points |= {"ybndry_up": points, "ybndry_down": points}
    expected_points |= {"ybndry_second": points}
    for nproc in (1, 2):
        mapped = run(
            f"single_null_mapped_myg2_np{nproc}",
            nproc,
            f"MYG=2 NXPE={nproc} mesh:file=single_null_two_rows.nc "
            "mesh:paralleltransform:type=shiftedmap",
        )
        label = f"single null map, MYG = 2, {nproc} rank(s)"
        found = {var: mapped[var] for var in expected_points}
        if found != expected_points:
            failures.append(f"{label}: target points {found}, not {expected_points}")
        mapped = unfold(mapped, slices)
        reference = {var: expected[var][sn_xs, sn_ys] for var in slices}
        compare(label, mapped, reference, slices)
    assert not failures, failures


# Perpendicular diffusion: grids with one x guard cell on each side
R_MXG = 1
R_NX = NX + 2 * R_MXG


def radial_grid(name, ny, topology, shift_angle):
    """A structured grid with x guard cells whose metric varies in x and y
    (the two metric tensors are inverses and J is their Jacobian), toroidal
    shifts of whole z cells, and two fields"""
    x, j = np.meshgrid(np.arange(R_NX), np.arange(ny), indexing="ij")
    theta = 2 * np.pi * j / ny
    dz = 2 * np.pi / NZ
    g11 = 1.5 + 0.1 * x + 0.2 * np.cos(theta)
    g22 = 0.8 + 0.05 * x + 0.1 * np.sin(theta)
    g33 = 2.0 + 0.2 * x + 0.3 * np.cos(2 * theta)
    g23 = 0.4 + 0.05 * x - 0.1 * np.sin(theta)
    det = g22 * g33 - g23**2
    values = {"dx": 0.5 + 0.1 * x, "dy": 0.3 + 0.02 * np.cos(theta)}
    values |= {"g11": g11, "g22": g22, "g33": g33, "g23": g23}
    values |= {"g_11": 1 / g11, "g_22": g33 / det, "g_33": g22 / det}
    values |= {"g_23": -g23 / det, "J": 1 / np.sqrt(g11 * det)}
    values |= {"Bxy": 1.2 + 0.1 * x + 0.1 * np.cos(theta)}
    zeros = np.zeros(x.shape)
    values |= {"g12": zeros, "g13": zeros, "g_12": zeros, "g_13": zeros}
    values["zShift"] = dz * ((x + 1) * j % NZ)
    xx, yy = x[..., None], theta[..., None]
    values["g_test"] = np.sin(2 * Z + yy + 0.5 * xx) + 0.4 * np.cos(3 * Z - 2 * yy + xx)
    values["a_test"] = 1.5 + 0.5 * np.sin(Z - yy) + 0.1 * xx
    values["f_test"] = values["g_test"]  # for the other outputs of the program
    write(name, R_NX, ny, values, shift_angle, topology)
    return values


def run_radial(name, nproc, args):
    path = pathlib.Path(name)
    path.mkdir(exist_ok=True)
    shutil.copy("data/BOUT.inp", path)
    status, out = launch_safe(
        f"./test_shiftedmap -d {name} {args}", nproc=nproc, pipe=True
    )
    path.joinpath("run.log").write_text(out)
    assert status == 0, out
    result = {
        var: collect(var, path=name, info=False, xguards=True, yguards=False)
        for var in ("dagp", "a_bc", "g_bc", "conduction")
    }
    result["not_evolved"] = int(collect("not_evolved", path=name, info=False))
    for var in COUNTS:
        result[var] = int(collect(var, path=name, info=False))
    if "shiftedmap" in args:
        result["flow"] = collect("dagp_flow_xlow", path=name, info=False)
        for var in ("dagp_upwind", "dagp_logarithm", "dagp_signed", "dagp_none"):
            result[var] = collect(var, path=name, info=False)
    return result


def test_shiftedmap_radial():
    build_and_log("ShiftedMetricMap")
    dz = 2 * np.pi / NZ
    turns = dz * (2 * np.arange(R_NX) + 3)
    closed = {"ixseps1": R_NX, "ixseps2": R_NX, "jyseps1_1": -1}
    closed |= {"jyseps2_1": NY // 2, "jyseps1_2": NY // 2, "jyseps2_2": NY - 1}
    single_null = {"ixseps1": R_MXG + IXSEPS1, "ixseps2": R_NX, "jyseps1_1": JYSEPS1_1}
    single_null |= {"jyseps2_1": SN_NY // 2, "jyseps1_2": SN_NY // 2}
    single_null |= {"jyseps2_2": JYSEPS2_2, "ny_inner": SN_NY // 2}
    transform = "mesh:paralleltransform:type=shiftedmap"

    failures = []
    for label, ny, topology, nype in (
        ("closed", NY, closed, 1),
        ("single null", SN_NY, single_null, SN_NYPE),
    ):
        tag = label.replace(" ", "_")
        grid = radial_grid(f"radial_{tag}.nc", ny, topology, turns)
        xs, ys = shiftedmap.recast(
            f"radial_{tag}.nc",
            f"radial_{tag}_map.nc",
            mxg=R_MXG,
            seed=7,
            myg=2,
            radial=True,
        )
        structured = run_radial(
            f"radial_{tag}",
            nype,
            f"MXG={R_MXG} MYG=2 NYPE={nype} mesh:file=radial_{tag}.nc",
        )
        size = np.max(np.abs(structured["dagp"][R_MXG:-R_MXG]))
        # Each part of the operator must matter: the X flux alone (numpy,
        # from the fields with their boundary values) and the rest
        a, g = structured["a_bc"], structured["g_bc"]
        jg11 = (grid["J"] * grid["g11"])[..., None]
        dx = grid["dx"][..., None]
        flux = (0.5 * (a[:-1] + a[1:]) * (jg11[:-1] + jg11[1:]) * (g[1:] - g[:-1])) / (
            dx[:-1] + dx[1:]
        )
        x_part = (flux[1:] - flux[:-1]) / (dx * grid["J"][..., None])[R_MXG:-R_MXG]
        rest = structured["dagp"][R_MXG:-R_MXG] - x_part
        # With upwinding the X flux takes a from the side with the larger g
        gradient = (jg11[:-1] + jg11[1:]) * (g[1:] - g[:-1]) / (dx[:-1] + dx[1:])
        upwind = gradient * np.where(gradient > 0, a[1:], a[:-1])
        x_upwind = (upwind[1:] - upwind[:-1]) / (dx * grid["J"][..., None])[
            R_MXG:-R_MXG
        ]
        structured["dagp_upwind"] = np.array(structured["dagp"])
        structured["dagp_upwind"][R_MXG:-R_MXG] += x_upwind - x_part
        print(
            f"{label}: upwinding changes it by up to {np.max(np.abs(x_upwind - x_part)):.2f}"
        )
        if np.max(np.abs(x_upwind - x_part)) < 0.1:
            failures.append(f"{label}: upwinding is too small to test")
        size_c = np.max(np.abs(structured["conduction"][R_MXG:-R_MXG]))
        if size_c < 0.1:
            failures.append(f"{label}: the conduction is too small to test")
        print(
            f"{label}: |Div(a Grad_perp g)| up to {size:.2f}, its X flux part "
            f"{np.max(np.abs(x_part)):.2f}, its Y and Z part {np.max(np.abs(rest)):.2f}"
        )
        if min(np.max(np.abs(x_part)), np.max(np.abs(rest))) < 0.1:
            failures.append(f"{label}: a part of the operator is too small to test")
        # Next to a target the structured operator differences across y guard
        # cells, whose toroidal shift is extrapolated: compare the other cells
        compared = np.ones((R_NX, ny), dtype=bool)
        if label == "single null":
            compared[:, [0, ny - 1]] = False
        boundary_cells = (xs < R_MXG) | (xs >= R_NX - R_MXG)
        for nproc in (1, 2):
            mapped = run_radial(
                f"radial_{tag}_map_np{nproc}",
                nproc,
                f"MXG=0 MYG=2 NXPE={nproc} mesh:file=radial_{tag}_map.nc {transform}",
            )
            name = f"{label}, map, {nproc} rank(s)"
            for var in ("dagp", "dagp_upwind", "g_bc", "a_bc", "conduction"):
                # Cell u of the map is the structured cell (xs[u], ys[u])
                there = mapped[var].reshape(-1, NZ)
                reference = structured[var][xs, ys]
                keep = compared[xs, ys]
                if var.startswith("dagp"):
                    keep = keep & ~boundary_cells
                if var == "conduction":
                    # No flux through the targets on either mesh: every cell
                    keep = ~boundary_cells
                error = np.max(np.abs(there - reference)[keep]) / (
                    size_c if var == "conduction" else size
                )
                print(f"{name}: {var} differs by {error:.2e}")
                if error > TOLERANCE:
                    failures.append(f"{name}: {var} differs by {error:.2e}")
            # The flow through the inner face of each cell, per dy dz there
            flow = np.zeros((R_NX, ny, NZ))
            flow[1:] = -flux * (grid["dy"][:-1, :, None] * dz)
            error = np.max(
                np.abs(mapped["flow"].reshape(-1, NZ) - flow[xs, ys])[~(xs < R_MXG)]
            ) / np.max(np.abs(flow))
            print(f"{name}: flow through the inner faces differs by {error:.2e}")
            if error > TOLERANCE:
                failures.append(f"{name}: flow differs by {error:.2e}")
            # The boundary cells are not evolved and are not targets
            if mapped["not_evolved"] != 2 * ny * NZ:
                failures.append(f"{name}: {mapped['not_evolved']} cells not evolved")
            # NZ points per cell at a target and per cell one step before it
            targets = 0 if label == "closed" else 2 * NX * NZ
            for var in ("points_xout_fwd", "points_xout_bwd"):
                if mapped[var] != targets:
                    failures.append(f"{name}: {var} = {mapped[var]}, not {targets}")
    assert not failures, failures


# Cells given by a list of faces (zoidberg.shiftedmap.recast_faces): F_NR
# flux tubes of F_NP cells between two targets, tube 0 at the core boundary.
# Every face has its own coefficient for the flow across the field, also
# the faces along the field, which are not normal to the flux surfaces.
F_NR, F_NP = 3, 5
G_CORE = 0.7  # [g] bndry_core in data/BOUT.inp
P_CORE = 0.7 + 0.3 * np.cos(Z)  # [p] bndry_core


def write_faces(name, exb=False, skew=False, polygons=False):
    """A flat-cell grid file (variables us_*), with the geometry of the faces
    for the E x B flow and the stencils of the correction for skewed faces if
    asked. With ``polygons`` the cells are quadrilaterals that share their
    vertices (skewed, of different sizes), with the vertices of each cell:
    the geometry of the faces, the cell centres and the ends of the faces
    follow from them. Returns its variables."""
    rng = np.random.default_rng(5)
    ncells = F_NR * F_NP
    cells = rng.permutation(ncells).reshape(F_NR, F_NP)
    faces = []  # L, R, kind, flux, kpar, tiso
    ends = []  # the two vertices of each face, (r, p) on the grid of vertices
    ghosts = []

    def ghost(kind):
        ghosts.append(kind)
        return ncells + len(ghosts) - 1

    for r in range(F_NR):
        for p in range(F_NP):
            c = cells[r, p]
            flux = 0.3 + 0.1 * r
            if p + 1 < F_NP:
                faces.append((c, cells[r, p + 1], 0, flux, 2.0 + r + p, 0.4 + 0.1 * p))
            else:
                faces.append((c, ghost(2), 2, flux, 0.0, 0.0))
            ends.append(((r, p + 1), (r + 1, p + 1)))
            if p == 0:
                faces.append((c, ghost(2), 2, -flux, 0.0, 0.0))
                ends.append(((r, 0), (r + 1, 0)))
            if r + 1 < F_NR:
                faces.append((cells[r + 1, p], c, 0, 0.0, 0.0, 1.0 + 0.2 * r + 0.3 * p))
                ends.append(((r + 1, p), (r + 1, p + 1)))
            if r == 0:
                faces.append((c, ghost(1), 1, 0.0, 0.0, 0.9 + 0.1 * p))
                ends.append(((0, p), (0, p + 1)))
    nall = ncells + len(ghosts)
    radial = np.zeros(nall, int)
    radial[cells.ravel()] = np.repeat(np.arange(F_NR), F_NP)
    v = {
        "us_kind": np.concatenate([np.zeros(ncells, int), ghosts]),
        "us_vol": np.concatenate([0.5 + rng.random(ncells), np.zeros(len(ghosts))]),
        "us_B": 1.5 + rng.random(nall),
        "us_Bt": 1.2 + 0.2 * rng.random(nall),
        "us_R": 0.8 + 0.3 * rng.random(nall),
        "us_Z": rng.random(nall),
        "us_psi": 0.1 * radial + 0.01 * rng.random(nall),
    }
    for k, var in enumerate(("L", "R", "kind", "flux", "kpar", "tiso")):
        v[f"us_face_{var}"] = np.array([f[k] for f in faces])
    if polygons:
        # Vertices on a skewed grid, moved at random; the field runs along p
        def vertex(r, p):
            return r * (F_NP + 1) + p

        grid_r, grid_p = np.meshgrid(
            np.arange(F_NR + 1), np.arange(F_NP + 1), indexing="ij"
        )
        corner_r = 1.0 + 0.1 * grid_r + 0.02 * grid_p
        corner_z = 0.15 * grid_p + 0.04 * grid_r + 0.01 * grid_r**2
        corner_r = (corner_r + 0.02 * rng.random(corner_r.shape)).ravel()
        corner_z = (corner_z + 0.02 * rng.random(corner_z.shape)).ravel()
        v["us_vertex_R"], v["us_vertex_Z"] = corner_r, corner_z
        rows = [
            [vertex(r, p), vertex(r + 1, p), vertex(r + 1, p + 1), vertex(r, p + 1)]
            for r in range(F_NR)
            for p in range(F_NP)
        ]
        v["us_cell_vertices"] = np.array(rows)
        v["us_logical"] = np.concatenate([cells.ravel(), np.arange(ncells, nall)])
        v["us_face_v1"] = np.array([vertex(*a) for a, _ in ends])
        v["us_face_v2"] = np.array([vertex(*b) for _, b in ends])
        mid_r = 0.5 * (corner_r[v["us_face_v1"]] + corner_r[v["us_face_v2"]])
        mid_z = 0.5 * (corner_z[v["us_face_v1"]] + corner_z[v["us_face_v2"]])
        # Cell centres: the mean of the vertices; a ghost cell on its face
        for axis, corner, mid in (("R", corner_r, mid_r), ("Z", corner_z, mid_z)):
            v[f"us_{axis}"][cells.ravel()] = corner[np.array(rows)].mean(axis=1)
            boundary_faces = v["us_face_kind"] != 0
            v[f"us_{axis}"][v["us_face_R"][boundary_faces]] = mid[boundary_faces]
    v["us_face_tperp"] = 0.5 * v["us_face_tiso"]
    v["us_face_B"] = 1.5 + rng.random(len(faces))
    if exb:
        angle = 2 * np.pi * rng.random(len(faces))
        v["us_face_nR"], v["us_face_nZ"] = np.cos(angle), np.sin(angle)
        v["us_face_length"] = 0.1 + 0.2 * rng.random(len(faces))
        if polygons:
            # The normal from L to R, from the vertices
            along_r = (
                v["us_vertex_R"][v["us_face_v2"]] - v["us_vertex_R"][v["us_face_v1"]]
            )
            along_z = (
                v["us_vertex_Z"][v["us_face_v2"]] - v["us_vertex_Z"][v["us_face_v1"]]
            )
            length = np.hypot(along_r, along_z)
            normal_r, normal_z = along_z / length, -along_r / length
            towards = (v["us_R"][v["us_face_R"]] - v["us_R"][v["us_face_L"]]) * normal_r
            towards += (
                v["us_Z"][v["us_face_R"]] - v["us_Z"][v["us_face_L"]]
            ) * normal_z
            v["us_face_nR"] = np.sign(towards) * normal_r
            v["us_face_nZ"] = np.sign(towards) * normal_z
            v["us_face_length"] = length
        v["us_face_Bp"] = 0.2 + 0.3 * rng.random(len(faces))
        angle = 2 * np.pi * rng.random(nall)
        v["us_bR"], v["us_bZ"] = 0.1 * np.cos(angle), 0.1 * np.sin(angle)
        # The middle of each face, somewhere between its two cells
        t = 0.3 + 0.4 * rng.random(len(faces))
        for axis in "RZ":
            here = v[f"us_{axis}"][v["us_face_L"]]
            there = v[f"us_{axis}"][v["us_face_R"]]
            v[f"us_face_{axis}mid"] = here + t * (there - here)
        if polygons:
            for axis in "RZ":
                v[f"us_face_{axis}mid"] = 0.5 * (
                    v[f"us_vertex_{axis}"][v["us_face_v1"]]
                    + v[f"us_vertex_{axis}"][v["us_face_v2"]]
                )
    if skew:
        # The difference between the two ends of each face between two cells
        # and of each core face: four cells with weights that sum to zero.
        # One face's stencil reaches a target (ghost cell ncells), so that
        # face keeps its two-point flow. A core face's stencil has its own
        # ghost cell, and so do some faces between cells
        start, stencil, weight = [0], [], []
        for f, kind in enumerate(v["us_face_kind"]):
            if kind != 2:
                around = rng.choice(ncells, 4, replace=False)
                if f == 0:
                    around[0] = ncells
                elif kind == 1 or f % 3 == 0:
                    core = np.where(v["us_face_kind"] == 1)[0]
                    around[0] = v["us_face_R"][f if kind == 1 else core[f % len(core)]]
                w = rng.random(4) - 0.5
                stencil.extend(around)
                weight.extend(w - w.mean())
            start.append(len(stencil))
        v["us_face_viso"] = 0.5 + rng.random(len(faces))
        v["us_face_vperp"] = 0.5 * v["us_face_viso"]
        # The corrected parallel conduction beside skewed cells
        v["us_face_kparn"] = v["us_face_kpar"] * (0.8 + 0.4 * rng.random(len(faces)))
        v["us_face_vpar"] = (rng.random(len(faces)) - 0.5) * v["us_face_kpar"]
        v["us_face_sptr"] = np.array(start)
        v["us_face_scell"] = np.array(stencil)
        v["us_face_sw"] = np.array(weight)
        if exb and not polygons:
            # Ends of the faces without the vertices of the cells: no E x B
            # flows from the stencils
            shuffled = rng.permutation(2 * len(faces))
            v["us_face_v1"], v["us_face_v2"] = shuffled.reshape(2, len(faces))
            v["us_vertex_R"] = 0.8 + 0.3 * rng.random(2 * len(faces))
            v["us_vertex_Z"] = rng.random(2 * len(faces))
    dims = {
        "us_face_sptr": "us_faceptr",
        "us_face_scell": "us_stencil",
        "us_face_sw": "us_stencil",
        "us_vertex_R": "us_vertex",
        "us_vertex_Z": "us_vertex",
        "us_cell_vertices": ("us_real", "us_nv"),
        "us_logical": "us_logical",
    }
    with Dataset(name, "w") as d:
        d.createDimension("us_cell", nall)
        d.createDimension("us_face", len(faces))
        if polygons:
            d.createDimension("us_real", ncells)
            d.createDimension("us_nv", 4)
            d.createDimension("us_logical", nall)
        if skew:
            d.createDimension("us_faceptr", len(faces) + 1)
            d.createDimension("us_stencil", len(v["us_face_sw"]))
        if "us_vertex_R" in v:
            d.createDimension("us_vertex", len(v["us_vertex_R"]))
        for var, value in v.items():
            dim = dims.get(var, "us_face" if var.startswith("us_face") else "us_cell")
            kind = "i4" if value.dtype.kind == "i" else "f8"
            dim = dim if isinstance(dim, tuple) else (dim,)
            d.createVariable(var, kind, dim)[...] = value
    return v


def skew_correction(v, g, limit=1.0, smooth=1.0, scale="positive"):
    """The flat-cell form's correction for skewed faces at each z, from the
    cells around the face at that z: C M / sqrt(M^2 + C^2) with M = limit
    sqrt(A^2 + (smooth h T)^2), A the two-point term, T the coefficient and h
    the size of g in the two cells: the harmonic mean of |g| ("positive"), 1
    ("logarithm") or the root mean square ("signed"). Ghost cells hold the
    value on their face; none on faces whose stencil reaches a target (a
    wall: here all walls are targets). Returns [face, z]."""
    correction = np.zeros((len(v["us_face_L"]), g.shape[1]))
    if "us_face_sptr" not in v:
        return correction
    start = v["us_face_sptr"]
    for f, (left, right, coef) in enumerate(
        zip(v["us_face_L"], v["us_face_R"], v["us_face_tiso"])
    ):
        around = v["us_face_scell"][start[f] : start[f + 1]]
        if len(around) == 0 or np.any(v["us_kind"][around] == 2):
            continue
        raw = v["us_face_viso"][f] * (
            v["us_face_sw"][start[f] : start[f + 1]] @ g[around]
        )
        here, there = np.abs(g[left]), np.abs(g[right])
        size = {
            "positive": 2 * here * there / (here + there),
            "logarithm": 1.0,
            "signed": np.sqrt(0.5 * (here**2 + there**2)),
        }[scale]
        bound = limit * np.hypot(coef * (g[right] - g[left]), smooth * size * coef)
        correction[f] = raw * bound / np.hypot(bound, raw)
    return correction


def diffusion_through_faces(v, a, g, upwind, correction=None):
    """Sum over the faces of a_face * (T * (g_R - g_L) + correction) per
    volume, for fields [cell, z] whose ghost cells hold the value on their
    face"""
    result = np.zeros(a.shape)
    if correction is None:
        correction = np.zeros((len(v["us_face_L"]), 1))
    for left, right, coef, extra in zip(
        v["us_face_L"], v["us_face_R"], v["us_face_tiso"], correction
    ):
        gradient = coef * (g[right] - g[left]) + extra  # into L
        if upwind:
            flow = gradient * np.where(gradient > 0, a[right], a[left])
        else:
            flow = 0.5 * (a[left] + a[right]) * gradient
        result[left] += flow
        result[right] -= flow
    real = v["us_kind"] == 0
    result[real] /= v["us_vol"][real, None]
    return result


def diffusion_in_z(a, g, jacobian, g33, upwind):
    """Flux in toroidal angle of the field-aligned operator, per volume, for
    fields [cell, z] on cells with a 2D metric"""
    dz = 2 * np.pi / NZ
    a_next, g_next = np.roll(a, -1, axis=1), np.roll(g, -1, axis=1)
    gradient = (jacobian * g33)[:, None] * (g_next - g) / dz  # into the cell
    a_face = np.where(gradient > 0, a_next, a) if upwind else 0.5 * (a + a_next)
    flow = a_face * gradient
    return (flow - np.roll(flow, 1, axis=1)) / (jacobian[:, None] * dz)


def test_shiftedmap_faces():
    """Diffusion across the field on cells given by a list of faces: the
    operator equals the sum over the faces of the source mesh"""
    build_and_log("ShiftedMetricMap")
    v = write_faces("faces.nc", skew=True)
    out = shiftedmap.recast_faces("faces.nc", "faces_map.nc")
    source, boundary = out["cells"], out["boundary"]
    with Dataset("faces_map.nc") as d:
        flat = {
            var: np.asarray(d[var][...]).reshape(len(source))
            for var in d.variables
            if d[var].ndim == 2
        }
    assert "xmap_forward_skew_0_par" in flat
    ncolumns = len(source) // 2
    # 15 cells and 5 boundary cells at the core
    assert len(source) == F_NR * F_NP + F_NP and list(boundary).count(1) == F_NP

    rng = np.random.default_rng(9)
    nall = len(v["us_kind"])
    g = 0.5 + 0.3 * rng.random((nall, 1)) + 0.2 * np.sin(Z + 6 * rng.random((nall, 1)))
    a = (
        1.0
        + 0.5 * rng.random((nall, 1))
        + 0.3 * np.cos(2 * Z + 6 * rng.random((nall, 1)))
    )
    # Ghost cells: g on the core boundary, no gradient in a
    for left, right, kind in zip(v["us_face_L"], v["us_face_R"], v["us_face_kind"]):
        if kind != 0:
            a[right] = a[left]
            g[right] = G_CORE if kind == 1 else g[left]
    with Dataset("faces_map.nc", "a") as d:
        d.createDimension("z", NZ)
        d.createVariable("nz", "i4")[...] = NZ
        stored = np.where(source < 0, 0, source)
        for var, value in (("g_test", g), ("a_test", a), ("f_test", g)):
            d.createVariable(var, "f8", ("x", "y", "z"))[...] = value[stored].reshape(
                ncolumns, 2, NZ
            )

    domain = boundary == 0
    jacobian, binormal = flat["J"][domain], flat["g33"][domain]
    failures = []
    # The correction for skewed faces matters, so does its bound, and it is
    # taken at each z (not from the mean over z)
    correction = skew_correction(v, g)
    size = np.max(np.abs(diffusion_through_faces(v, a, g, False, correction)))
    mean_over_z = skew_correction(v, g.mean(axis=1, keepdims=True))
    # The other scales of the bound (logarithms; velocities and potentials)
    logarithm = skew_correction(v, g, scale="logarithm")
    signed = skew_correction(v, g, scale="signed")
    for other in (
        None,
        skew_correction(v, g, limit=1e12),
        mean_over_z,
        logarithm,
        signed,
    ):
        change = diffusion_through_faces(
            v, a, g, False, other
        ) - diffusion_through_faces(v, a, g, False, correction)
        assert np.max(np.abs(change)) > 1e-3 * size
    runs = {}
    for upwind, var, extra, options, ranks in (
        (False, "dagp", correction, "", (1, 2)),
        (True, "dagp_upwind", correction, "", (1, 2)),
        (False, "dagp_logarithm", logarithm, "", (1, 2)),
        (False, "dagp_signed", signed, "", (1, 2)),
        (False, "dagp_none", None, "", (1,)),
        (False, "dagp", None, " mesh:paralleltransform:skew_limit=0", (1,)),
    ):
        # Across the field in toroidal angle, which matters
        in_z = diffusion_in_z(
            a[source[domain]], g[source[domain]], jacobian, binormal, upwind
        )
        expected = diffusion_through_faces(v, a, g, upwind, extra)[source[domain]]
        assert np.max(np.abs(in_z)) > 0.01 * np.max(np.abs(expected))
        expected = expected + in_z
        size = np.max(np.abs(expected))
        other = diffusion_through_faces(v, a, g, not upwind, extra)[
            source[domain]
        ] + diffusion_in_z(
            a[source[domain]], g[source[domain]], jacobian, binormal, not upwind
        )
        assert np.max(np.abs(expected - other)) > 0.01 * size
        for nproc in ranks:
            # One run for each number of ranks and options
            if (nproc, options) not in runs:
                runs[nproc, options] = run_radial(
                    f"faces_np{nproc}",
                    nproc,
                    f"MXG=0 MYG=2 NXPE={nproc} mesh:file=faces_map.nc "
                    "mesh:paralleltransform:type=shiftedmap" + options,
                )
            result = runs[nproc, options]
            error = (
                np.max(np.abs(result[var].reshape(-1, NZ)[domain] - expected)) / size
            )
            print(f"faces, {nproc} rank(s): {var} differs by {error:.2e}")
            if error > TOLERANCE:
                failures.append(f"faces, {nproc} rank(s): {var} differs by {error:.2e}")
            # Conduction along the field, with the correction beside skewed
            # cells, which matters
            a_bc, g_bc = (result[name].reshape(-1, NZ) for name in ("a_bc", "g_bc"))
            conduction = parallel_conduction(v, flat, source, a_bc, g_bc)[domain]
            size_c = np.max(np.abs(conduction))
            plain = {
                var: value for var, value in flat.items() if not var.endswith("_par")
            }
            other = parallel_conduction(v, plain, source, a_bc, g_bc)[domain]
            assert np.max(np.abs(other - conduction)) > 1e-3 * size_c
            error = (
                np.max(
                    np.abs(result["conduction"].reshape(-1, NZ)[domain] - conduction)
                )
                / size_c
            )
            print(f"faces, {nproc} rank(s): conduction differs by {error:.2e}")
            if error > TOLERANCE:
                failures.append(
                    f"faces, {nproc} rank(s): conduction differs by {error:.2e}"
                )
            # The boundary cells are not evolved
            if result["not_evolved"] != F_NP * NZ:
                failures.append(f"{nproc} rank(s): {result['not_evolved']} not evolved")
            # The flow into each cell at the core boundary through its face,
            # with the correction for skewed faces
            core = np.where(boundary == 1)[0] - 1
            flow = np.zeros((len(source), NZ))
            for f, (left, right, kind, coef) in enumerate(
                zip(
                    v["us_face_L"], v["us_face_R"], v["us_face_kind"], v["us_face_tiso"]
                )
            ):
                if kind == 1:
                    u = int(np.where(domain & (source == left))[0][0])
                    gradient = coef * (g[right] - g[left])
                    if extra is not None:
                        gradient = gradient + extra[f]
                    flow[u] = a[left] * gradient * (2 * np.pi / NZ)
            if var == "dagp":
                error = np.max(
                    np.abs(result["flow"].reshape(-1, NZ) - flow)[core]
                ) / np.max(np.abs(flow))
                print(
                    f"faces, {nproc} rank(s): flow through the core faces differs by {error:.2e}"
                )
                if error > TOLERANCE:
                    failures.append(
                        f"faces, {nproc} rank(s): core flow differs by {error:.2e}"
                    )
    assert not failures, failures


def parallel_conduction(v, flat, source, a, g):
    """Div_par_K_Grad_par_mod on the list without flux through the targets,
    for fields [cell, z] of the stored cells: through each face along the
    field, the mean of a in the two cells times the coefficient of the face
    (us_face_kparn if the source has it) times the difference of g along the
    field, plus the correction beside skewed cells (_par), over the volume
    per radian. The neighbours and the cells of the correction at the angle
    the field line reaches. Written with numpy's transforms."""
    k = np.arange(NZ // 2 + 1)  # the z length is 2 pi
    ncolumns = len(source) // 2

    def turned(f, angle):
        phase = np.exp(1j * k * angle[:, None])
        return np.fft.irfft(np.fft.rfft(f, axis=1) * phase, NZ, axis=1)

    kpar = v.get("us_face_kparn", v["us_face_kpar"])
    face_of = {
        tuple(sorted(pair)): f
        for f, pair in enumerate(zip(v["us_face_L"], v["us_face_R"]))
    }
    sides = stored_neighbours(flat, ncolumns)
    result = np.zeros(g.shape)
    for side, name in ((2, "forward"), (3, "backward")):
        nb, has, _, _, angle = sides[side]
        difference = turned(g[nb], angle) - g
        entry = 0
        while f"xmap_{name}_skew_{entry}_par" in flat:
            prefix = f"xmap_{name}_skew_{entry}_"
            sx, w = flat[prefix + "x"], flat[prefix + "par"]
            ok = (sx >= 0) & (sx < ncolumns) & (w != 0)
            at = np.where(ok, 2 * sx + flat[prefix + "y"], 0).astype(int)
            turn = flat.get(prefix + "dzeta", np.zeros(len(sx)))
            difference += np.where(ok, w, 0.0)[:, None] * turned(g[at], turn)
            entry += 1
        coef = np.zeros(len(source))
        for p in np.where(has & (flat["xmap_boundary"] == 0))[0]:
            f = face_of[tuple(sorted((source[p], source[nb[p]])))]
            coef[p] = kpar[f] / v["us_vol"][source[p]]
        result += coef[:, None] * 0.5 * (a + turned(a[nb], angle)) * difference
    return result


def stored_neighbours(flat, ncolumns):
    """For each side: the stored number of each cell's neighbour and whether
    it has one, the coefficients for fields without and with variation in z,
    and the toroidal angle to the neighbour"""
    sides = []
    for kind, name in (
        ("xmap", "inner"),
        ("xmap", "outer"),
        ("pmap", "forward"),
        ("pmap", "backward"),
    ):
        x = flat[f"{kind}_{name}_x"]
        has = (x >= 0) & (x < ncolumns)
        nb = np.where(has, 2 * x + flat[f"{kind}_{name}_y"], 0).astype(int)
        whole = flat[f"xmap_{name}_coef"]
        radial = whole if kind == "xmap" else flat[f"xmap_{name}_radial_coef"]
        angle = flat[f"pmap_{name}_dzeta"] if kind == "pmap" else np.zeros(len(x))
        sides.append((nb, has, whole, radial, angle))
    return sides


def perpendicular_laplacian(flat, ncolumns, x, a, c, d):
    """D / C Div(C Grad_perp x) + A x on the list, for x[cell, z] that holds
    the values of the boundary cells too. Written with numpy's transforms."""
    k = np.arange(NZ // 2 + 1)  # the z length is 2 pi
    x_dc = np.mean(x, axis=1, keepdims=True) * np.ones((1, NZ))
    x_ac = x - x_dc
    boundary = flat["xmap_boundary"]
    # Within the flux surface: the z direction
    result = a[:, None] * x + (d * flat["g33"])[:, None] * np.fft.irfft(
        -(k**2) * np.fft.rfft(x_ac, axis=1), NZ, axis=1
    )
    names = ("inner", "outer", "forward", "backward")
    for name, (nb, has, whole, radial, angle) in zip(
        names, stored_neighbours(flat, ncolumns)
    ):
        cell = boundary[nb] == 0
        c_face = np.where(cell, 0.5 * (c + c[nb]), c)
        # The neighbour along the field at the toroidal angle the field reaches
        there = np.fft.irfft(
            np.fft.rfft(x_ac[nb], axis=1) * np.exp(1j * k * angle[:, None]), NZ, axis=1
        )
        flow = whole[:, None] * (x_dc[nb] - x_dc) + radial[:, None] * (there - x_ac)
        # Correction for skewed faces: the cells around the face, boundary
        # cells too, for the modes that vary in z at the angle the field line
        # reaches
        entry = 0
        while f"xmap_{name}_skew_{entry}_w" in flat:
            prefix = f"xmap_{name}_skew_{entry}_"
            sx = flat[prefix + "x"]
            ok = (sx >= 0) & (sx < ncolumns) & has
            at = np.where(ok, 2 * sx + flat[prefix + "y"], 0).astype(int)
            w = flat[prefix + "w"]
            turn = flat.get(prefix + "dzeta", np.zeros(len(sx)))
            shifted = np.fft.irfft(
                np.fft.rfft(x_ac[at], axis=1) * np.exp(1j * k * turn[:, None]),
                NZ,
                axis=1,
            )
            flow += np.where(ok & (whole != 0), w, 0.0)[:, None] * x_dc[at]
            flow += (
                np.where(ok & (radial != 0), flat.get(prefix + "wr", w), 0.0)[:, None]
                * shifted
            )
            entry += 1
        result += np.where(has, d * c_face / (c * flat["J"]), 0.0)[:, None] * flow
    return result


INVERT_DC_GRAD, INVERT_AC_GRAD, INVERT_SET = 1, 2, 16


def test_shiftedmap_laplace():
    """The inversion of the perpendicular Laplacian on a list of cells
    returns the field whose Laplacian it was given"""
    build_and_log("ShiftedMetricMap")
    write_faces("faces_lap.nc", exb=True, skew=True)
    out = shiftedmap.recast_faces("faces_lap.nc", "faces_lap_map.nc")
    boundary = out["boundary"]
    ncells = len(boundary)
    ncolumns = ncells // 2
    domain = boundary == 0
    with Dataset("faces_lap_map.nc") as d:
        flat = {
            var: np.asarray(d[var][...]).reshape(ncells)
            for var in d.variables
            if d[var].ndim == 2
        }
    assert np.any(flat["xmap_forward_radial_coef"] != flat["xmap_forward_coef"])
    assert np.any(flat["pmap_forward_dzeta"] != 0.0)
    # Stencils of skewed faces, with the radial weights and the angles
    assert "xmap_forward_skew_0_wr" in flat and "xmap_inner_skew_0_dzeta" in flat
    inner_nb = stored_neighbours(flat, ncolumns)[0][0]
    bounded = np.where(boundary == 1)[0] - 1  # the cell of each boundary cell
    assert np.array_equal(inner_nb[bounded], bounded + 1)

    rng = np.random.default_rng(13)
    c = 0.5 + rng.random(ncells)
    c[bounded + 1] = c[bounded]  # no gradient of C into the boundary
    coef_d = 0.8 + 0.4 * rng.random(ncells)
    # Modes 0 to 3 in z, different in each cell, and the mode of alternating
    # sign (NZ / 2), whose shift along the field is real
    x = sum(
        rng.normal(size=(ncells, 1)) * np.cos(m * Z + 6 * rng.random((ncells, 1)))
        for m in range(4)
    ) + rng.normal(size=(ncells, 1)) * np.cos(NZ // 2 * Z)
    # Values on the boundary faces for INVERT_SET
    on_face = rng.normal(size=(len(bounded), 1)) * np.cos(
        Z + 6 * rng.random((len(bounded), 1))
    ) + rng.normal(size=(len(bounded), 1)) * np.cos(NZ // 2 * Z)
    failures = []
    for label, flags, a in (
        ("zero on the boundary face", 0, np.zeros(ncells)),
        ("value set on the boundary face", INVERT_SET, np.zeros(ncells)),
        ("no gradient", INVERT_DC_GRAD + INVERT_AC_GRAD, -0.5 - rng.random(ncells)),
    ):
        expected = x.copy()
        if flags == 0:
            expected[bounded + 1] = -x[bounded]
        elif flags == INVERT_SET:
            # The boundary cell mirrors the cell through the value on the face
            expected[bounded + 1] = 2 * on_face - x[bounded]
        else:
            expected[bounded + 1] = x[bounded]
        b = perpendicular_laplacian(flat, ncolumns, expected, a, c, coef_d)
        # Each part of the operator matters far more than the tolerance
        for part in ("g33", "pmap_forward_dzeta", "xmap_outer_coef"):
            other = perpendicular_laplacian(
                flat | {part: 0.5 * flat[part]}, ncolumns, expected, a, c, coef_d
            )
            assert np.max(np.abs(other - b)[domain]) > 1e-4 * np.max(np.abs(b[domain]))
        # So do the correction for skewed faces, its radial weights and angles
        for change in ("_skew_", "_wr", "_dzeta"):
            if change == "_skew_":
                other_flat = {
                    key: val for key, val in flat.items() if change not in key
                }
            else:
                other_flat = flat | {
                    key: 0.5 * val
                    for key, val in flat.items()
                    if "_skew_" in key and key.endswith(change)
                }
            other = perpendicular_laplacian(
                other_flat, ncolumns, expected, a, c, coef_d
            )
            assert np.max(np.abs(other - b)[domain]) > 1e-4 * np.max(np.abs(b[domain]))
        x0 = np.where(domain[:, None], 0.0, expected)  # only boundary values
        if flags == INVERT_SET:
            x0[bounded + 1] = on_face
        name = f"faces_lap_{flags}.nc"
        shutil.copy("faces_lap_map.nc", name)
        with Dataset(name, "a") as d:
            d.createDimension("z", NZ)
            d.createVariable("nz", "i4")[...] = NZ
            for var, value in (("lap_b", b), ("lap_x0", x0), ("f_test", x)):
                d.createVariable(var, "f8", ("x", "y", "z"))[...] = value.reshape(
                    ncolumns, 2, NZ
                )
            for var, value in (("lap_a", a), ("lap_c", c), ("lap_d", coef_d)):
                d.createVariable(var, "f8", ("x", "y"))[...] = value.reshape(
                    ncolumns, 2
                )
        for nproc in (1, 2):
            path = pathlib.Path(f"faces_lap_{flags}_np{nproc}")
            path.mkdir(exist_ok=True)
            shutil.copy("data/BOUT.inp", path)
            status, output = launch_safe(
                f"./test_shiftedmap -d {path} MXG=0 MYG=2 NXPE={nproc} mesh:file={name} "
                "mesh:paralleltransform:type=shiftedmap laplace_test:type=shiftedmap "
                f"laplace_test:inner_boundary_flags={flags}",
                nproc=nproc,
                pipe=True,
            )
            path.joinpath("run.log").write_text(output)
            assert status == 0, output
            for var, factor in (("laplace", 1.0), ("laplace_again", 2.0)):
                if var == "laplace_again" and flags == INVERT_SET:
                    continue  # the boundary values are not doubled
                result = collect(var, path=str(path), info=False).reshape(ncells, NZ)
                error = np.max(np.abs(result - factor * expected)) / np.max(np.abs(x))
                print(f"{label}, {nproc} rank(s): {var} differs by {error:.2e}")
                if error > 1e-10:
                    failures.append(f"{label}, {nproc} rank(s): {var}: {error:.2e}")
    assert not failures, failures


def mc_half_slope(c, m, p):
    """Half the limited slope of BOUT++'s FV::MC"""
    a, b, d = 2.0 * (p - c), 0.5 * (p - m), 2.0 * (c - m)
    same = (a * b > 0) & (a * d > 0)
    size = np.minimum(np.abs(a), np.minimum(np.abs(b), np.abs(d)))
    return 0.5 * np.where(same, np.sign(a) * size, 0.0)


def exb_advection(
    flat, ncolumns, n, phi, boundary_flux, poloidal=False, second_order=False
):
    """Div(n b x Grad(phi) / B) on the list for fields [cell, z] that hold
    the values of the boundary cells too: for each face its coefficient
    times the difference in z of the potential on the face and, with
    ``poloidal``, the coefficient of the potential at one z times its
    difference between the ends of the face, or where the grid has them the
    weighted sums over the cells around the ends less their sum of weights
    times the potential on the face. n comes from the cell the flow leaves:
    its value there, or with ``second_order`` its value on the face from the
    slope of FV::MC. Written with numpy's transforms."""
    k = np.arange(NZ // 2 + 1)  # the z length is 2 pi
    boundary = flat["xmap_boundary"]

    def above(f):
        return np.roll(f, -1, axis=1)

    def below(f):
        return np.roll(f, 1, axis=1)

    names = ("inner", "outer", "forward", "backward")
    sides = stored_neighbours(flat, ncolumns)

    def beside(f, side):
        """f of the neighbour on a side, along the field at the angle the
        field line reaches; of the cell itself where it has no neighbour"""
        nb, has, _, _, angle = sides[side]
        phase = np.exp(1j * k * angle[:, None])
        there = np.fft.irfft(np.fft.rfft(f[nb], axis=1) * phase, NZ, axis=1)
        return np.where(has[:, None], there, f)

    phi_s = [beside(phi, s) for s in range(4)]
    n_s = [beside(n, s) for s in range(4)]
    zero = np.zeros(n.shape)
    # Half the limited slope of n towards the outer and forward neighbour and in z
    half = [zero, zero, zero]
    if second_order:
        # The neighbours as if at twice the distance of the face on their side
        at = [
            n + 2.0 * flat[f"xmap_{name}_face"][:, None] * (n_s[side] - n)
            for side, name in enumerate(names)
        ]
        half = [
            mc_half_slope(n, at[0], at[1]),
            mc_half_slope(n, at[3], at[2]),
            mc_half_slope(n, below(n), above(n)),
        ]
    direction = (0, 0, 1, 1)
    towards = (-1.0, 1.0, 1.0, -1.0)
    # Difference of the potential between the ends of a face
    ends = [zero, zero]
    on_face = [
        phi + flat[f"xmap_{name}_face"][:, None] * (phi_s[side] - phi)
        for side, name in enumerate(names)
    ]
    if poloidal:
        ends = [on_face[2] - on_face[3], on_face[1] - on_face[0]]
    # Where the grid has them, the flows from the cells around the ends of
    # the faces, each at the angle the field line from the cell reaches,
    # relative to the potential on the face
    stencil = [(zero, np.zeros(len(n), bool))] * 4
    for side, name in enumerate(names if poloidal else ()):
        total, present = np.zeros(n.shape), np.zeros(len(n), bool)
        weights = np.zeros(len(n))
        entry = 0
        while f"xmap_{name}_skew_{entry}_exb" in flat:
            prefix = f"xmap_{name}_skew_{entry}_"
            sx, w = flat[prefix + "x"], flat[prefix + "exb"]
            ok = (sx >= 0) & (sx < ncolumns) & (w != 0)
            at = np.where(ok, 2 * sx + flat[prefix + "y"], 0).astype(int)
            turn = flat.get(prefix + "dzeta", np.zeros(len(sx)))
            shifted = np.fft.irfft(
                np.fft.rfft(phi[at], axis=1) * np.exp(1j * k * turn[:, None]),
                NZ,
                axis=1,
            )
            total += np.where(ok, w, 0.0)[:, None] * shifted
            weights += np.where(ok, w, 0.0)
            present |= ok
            entry += 1
        stencil[side] = (total - weights[:, None] * on_face[side], present)

    own_up = 0.5 * (phi + above(phi))
    # Out of each cell through each side: the flux of n; through a closed
    # radial boundary face none. The flow in z is the same either way
    flux = [zero] * 4
    up = np.zeros(n.shape)
    dz = 2 * np.pi / NZ
    for side, name in enumerate(names):
        nb, has = sides[side][:2]
        open_face = has if boundary_flux else has & (boundary[nb] == 0)
        coef = np.where(has, flat[f"xmap_{name}_exb"], 0.0)[:, None]
        face_up = 0.25 * (phi + above(phi) + phi_s[side] + above(phi_s[side]))
        face_down = 0.25 * (phi + below(phi) + phi_s[side] + below(phi_s[side]))
        flow = coef * (face_up - face_down)
        if poloidal:
            between = ends[0] if side < 2 else ends[1]
            other = beside(between, side)
            # A radial boundary cell has no neighbours along the field
            other = np.where((has & (boundary[nb] != 0))[:, None], between, other)
            g = np.where(has, flat[f"xmap_{name}_exb_poloidal"], 0.0)[:, None]
            two_point = dz * g * 0.5 * (between + other)
            # From the stencils: the mean of this cell's flow out and the
            # neighbour's flow in through the same face
            total, present = stencil[side]
            there_total, there_present = stencil[(1, 0, 3, 2)[side]]
            there = beside(there_present[:, None] * np.ones((1, NZ)), side) > 0.5
            other = np.where(there, -beside(there_total, side), total)
            from_stencil = (present & has)[:, None]
            flow = flow + np.where(from_stencil, dz * 0.5 * (total + other), two_point)
        mine = n + towards[side] * half[direction[side]]
        theirs = n_s[side] - towards[side] * beside(half[direction[side]], side)
        flux[side] = open_face[:, None] * flow * np.where(flow > 0, mine, theirs)
        up -= coef * (face_up - own_up)
    flux_up = up * np.where(up > 0, n + half[2], above(n - half[2]))
    # Through the backward face the flux of the backward neighbour, at this
    # cell's angle, where the cell is that neighbour's forward neighbour
    forward, has_forward = sides[2][:2]
    backward, has_backward = sides[3][:2]
    paired = has_backward & has_forward[backward]
    paired &= forward[backward] == np.arange(len(n))
    flux[3] = np.where(paired[:, None], -beside(flux[2], 3), flux[3])
    out = sum(flux) + flux_up - below(flux_up)
    return out / (flat["J"] * dz)[:, None]


@pytest.mark.parametrize("skew", [False, True])
def test_shiftedmap_exb(skew):
    """E x B advection on a list of cells with a coefficient for each face.
    With ``skew`` the cells are polygons with shared vertices, and the
    poloidal flows through the faces between two cells and the core faces
    come from the potential at their ends relative to that on the face:
    their divergence is then a discrete curl(b / B) . Grad(phi), the
    compression of the flow."""
    build_and_log("ShiftedMetricMap")
    grid = "faces_exb_skew" if skew else "faces_exb"
    write_faces(f"{grid}.nc", exb=True, skew=skew, polygons=skew)
    out = shiftedmap.recast_faces(f"{grid}.nc", f"{grid}_map.nc")
    boundary = out["boundary"]
    ncells = len(boundary)
    ncolumns = ncells // 2
    domain = boundary == 0
    with Dataset(f"{grid}_map.nc") as d:
        flat = {
            var: np.asarray(d[var][...]).reshape(ncells)
            for var in d.variables
            if d[var].ndim == 2
        }
    assert "xmap_inner_exb" in flat
    bounded = np.where(boundary == 1)[0] - 1

    rng = np.random.default_rng(17)
    phi = sum(
        rng.normal(size=(ncells, 1)) * np.cos(m * Z + 6 * rng.random((ncells, 1)))
        for m in range(4)
    )
    n = 2.0 + sum(
        0.3 * rng.normal(size=(ncells, 1)) * np.cos(m * Z + 6 * rng.random((ncells, 1)))
        for m in range(4)
    )
    # [a] in data/BOUT.inp for n: no gradient into the radial boundary cells;
    # [p] for the potential: P_CORE on the core boundary
    phi[bounded + 1] = 2.0 * P_CORE - phi[bounded]
    n[bounded + 1] = n[bounded]
    with Dataset(f"{grid}_map.nc", "a") as d:
        d.createDimension("z", NZ)
        d.createVariable("nz", "i4")[...] = NZ
        for var, value in (("exb_n", n), ("exb_phi", phi), ("f_test", phi)):
            d.createVariable(var, "f8", ("x", "y", "z"))[...] = value.reshape(
                ncolumns, 2, NZ
            )
    expected = {
        "exb": exb_advection(flat, ncolumns, n, phi, True),
        "exb_closed": exb_advection(flat, ncolumns, n, phi, False),
    }
    expected["exb_scaled"] = 2.0 * expected["exb"]
    if "xmap_inner_exb_poloidal" in flat:
        expected["exb_poloidal"] = exb_advection(flat, ncolumns, n, phi, True, True)
        expected["exb_second"] = exb_advection(
            flat, ncolumns, n, phi, False, True, True
        )
    size = np.max(np.abs(expected["exb"][domain]))
    # The flow through the core faces matters: a closed face carries no n.
    # The angle along the field matters.
    through_core = np.max(np.abs(expected["exb"] - expected["exb_closed"])[bounded])
    assert through_core > 0.01 * size
    straight = flat | {"pmap_forward_dzeta": 0.0 * flat["pmap_forward_dzeta"]}
    other = exb_advection(straight, ncolumns, n, phi, True)
    assert np.max(np.abs(other - expected["exb"])[domain]) > 1e-4 * size
    # Without variation in z nothing changes: a potential that is the same at
    # all z only carries the variation of n around in z
    ones = np.ones((1, NZ))
    still = exb_advection(flat, ncolumns, n[:, :1] * ones, phi[:, :1] * ones, True)
    turning = exb_advection(flat, ncolumns, n, phi[:, :1] * ones, True)
    assert np.max(np.abs(still)) < 1e-12 * size
    assert np.max(np.abs(np.mean(turning, axis=1))) < 1e-12 * size

    if "exb_poloidal" in expected:
        # The flow from the potential at one z matters, and so do the slopes
        # and where the faces are between the cells
        closed = exb_advection(flat, ncolumns, n, phi, False, True)
        for other in (
            expected["exb_closed"],
            expected["exb_second"],
        ):
            assert np.max(np.abs(other - closed)[domain]) > 1e-2 * size
        middle = flat | {
            f"xmap_{name}_face": 0.5 + 0.0 * flat["J"]
            for name in ("inner", "outer", "forward", "backward")
        }
        for second_order in (False, True):
            there = exb_advection(flat, ncolumns, n, phi, False, True, second_order)
            other = exb_advection(middle, ncolumns, n, phi, False, True, second_order)
            assert np.max(np.abs(other - there)[domain]) > 1e-3 * size
        # A potential without variation in z now moves a field without
        # variation in z
        assert (
            np.max(
                np.abs(
                    exb_advection(
                        flat, ncolumns, n[:, :1] * ones, phi[:, :1] * ones, True, True
                    )
                    - still
                )[domain]
            )
            > 1e-3 * size
        )
        # Nothing leaves the closed domain: the flux through each face is
        # opposite in the two cells, also those from the stencils and those
        # across the shift along the field, for fields that vary in z
        for second_order in (False, True):
            change = flat["J"][:, None] * exb_advection(
                flat, ncolumns, n, phi, False, True, second_order
            )
            total = np.sum(change[domain])
            assert abs(total) < 1e-12 * np.sum(np.abs(change[domain]))
        # A uniform potential moves nothing
        uniform = exb_advection(flat, ncolumns, n, 0.0 * phi + 1.3, True, True)
        assert np.max(np.abs(uniform[domain])) < 1e-12 * size
    if skew:
        # The stencils are there and matter, and so do their angles along
        # the field
        assert "xmap_inner_skew_0_exb" in flat and "xmap_forward_skew_0_dzeta" in flat
        plain = {var: value for var, value in flat.items() if "_skew_" not in var}
        straight = flat | {
            var: 0.0 * value
            for var, value in flat.items()
            if "_skew_" in var and var.endswith("_dzeta")
        }
        for other in (plain, straight):
            changed = exb_advection(other, ncolumns, n, phi, True, True)
            assert (
                np.max(np.abs(changed - expected["exb_poloidal"])[domain]) > 1e-3 * size
            )
        # The divergence of the flows is the compression: for a uniform n and
        # a potential without variation in z, in a cell whose faces all have
        # stencils, minus the sum over the faces of the sum of the weights
        # (K at the end behind less K at the end ahead) times the potential
        # on the face. Not zero
        level = exb_advection(
            flat, ncolumns, 0.0 * n + 1.0, phi[:, :1] * ones, True, True
        )
        compression = np.zeros(ncells)
        closed = domain.copy()
        nb_of = stored_neighbours(flat, ncolumns)
        for side, name in enumerate(("inner", "outer", "forward", "backward")):
            weights, k = np.zeros(ncells), 0
            while f"xmap_{name}_skew_{k}_exb" in flat:
                at = flat[f"xmap_{name}_skew_{k}_x"] >= 0
                weights += np.where(at, flat[f"xmap_{name}_skew_{k}_exb"], 0.0)
                k += 1
            nb, has = nb_of[side][:2]
            on_face = phi[:, 0] + flat[f"xmap_{name}_face"] * (phi[nb, 0] - phi[:, 0])
            compression -= weights * np.where(has, on_face, 0.0)
            closed &= has & (weights != 0)
        assert closed.sum() >= 4
        compression /= flat["J"]
        assert np.max(np.abs(level[closed] - compression[closed, None])) < 1e-12 * size
        assert np.max(np.abs(compression[closed])) > 1e-2 * size
        # With twice the n, twice the change
        double = exb_advection(
            flat, ncolumns, 0.0 * n + 2.0, phi[:, :1] * ones, True, True
        )
        assert np.max(np.abs(double - 2.0 * level)[domain]) < 1e-12 * size

    failures = []
    for nproc in (1, 2):
        path = pathlib.Path(f"{grid}_np{nproc}")
        path.mkdir(exist_ok=True)
        shutil.copy("data/BOUT.inp", path)
        status, output = launch_safe(
            f"./test_shiftedmap -d {path} MXG=0 MYG=2 NXPE={nproc} "
            f"mesh:file={grid}_map.nc mesh:paralleltransform:type=shiftedmap",
            nproc=nproc,
            pipe=True,
        )
        path.joinpath("run.log").write_text(output)
        assert status == 0, output
        for var, reference in expected.items():
            result = collect(var, path=str(path), info=False).reshape(ncells, NZ)
            error = np.max(np.abs(result - reference)[domain]) / size
            print(f"{nproc} rank(s): {var} differs by {error:.2e}")
            if error > TOLERANCE:
                failures.append(f"{nproc} rank(s): {var} differs by {error:.2e}")
    assert not failures, failures
