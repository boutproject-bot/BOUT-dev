# Dirichlet wall nodes inside the x range (grid integer wall_layout = 1,
# the only layout of unstructured grids): one right-hand-side evaluation.
#
# * grid: a zoidberg slab, 9 x 8 nodes per plane, 8 planes, Dirichlet walls
#   at the smallest and largest R (8 nodes each) inside the x range, spread
#   along x among the evolving nodes (zoidberg's default, wall_placement =
#   1), MXG = 1. The field has a small constant B_R, so some evolving nodes and
#   some wall nodes have field lines that leave through the walls (parallel
#   boundary points for the evolving nodes; wall nodes are never parallel
#   boundary points);
# * model: dT/dt = Grad2_par2(T) + Grad_par(T) + Div(K Grad_perp T) + K
#   (FCI parallel slices from the precomputed interpolation, the
#   unstructured perpendicular operator, and a source that is nonzero at the
#   wall nodes too), bndry_xin/xout = dirichlet_node(...) with wall
#   values that differ from the initial profile, evaluated once by a solver
#   that only calls the right-hand side (with the solver's boundary
#   handling before and after it).
#
# Checks, with the tolerance fixed before the first run (REL_TOL, relative
# to the largest value of the reference, the run on 1 rank):
#
# 1. The time derivative on the evolving cells, matched by cell_number, is
#    that of the reference on 2 ranks (NXPE = 2);
# 2. T on all cells, including the wall nodes (set by dirichlet_node), is
#    that of the reference;
# 3. the time derivative is exactly 0 at the wall nodes (set by the
#    solver: the right-hand side is not zero there), and their parallel
#    slices are their own values (T_yup = T_ydown = T exactly), on 1 and
#    2 ranks;
# 4. the same mesh with the walls at the x ends (zoidberg wall_placement =
#    "ends", as in older grids; only the x positions of the nodes differ):
#    on 2 ranks, checks 1 to 3 against the reference, matched by
#    cell_number. On this grid rank 0 holds no outer wall node; there
#    bndry_wall_out (the outer wall region by name) is accepted and gives
#    the same result as bndry_xout. bndry_wall_in is a recognised option on
#    a grid without wall nodes (no rank has the region);
# 5. with solver:mms = true the MMS source does not evolve the wall nodes
#    (ddt == 0 there) and their MMS error E_T is 0 (not counted);
# 6. the test is not trivial: parallel and perpendicular parts are nonzero,
#    there are parallel boundary points, and wall nodes whose field lines
#    leave the domain (forward/backward R beyond the walls);
# 7. ranks that hold only wall nodes (a 4 x 8 slab with the walls at the
#    x ends, wall_placement = "ends": 8 inner wall, 16 evolving and 8 outer
#    wall nodes per plane, NXPE = 4, so ranks 0 and 3 have no evolving
#    cells and no PETSc leg rows): the run succeeds, and
#    the time derivative, the parallel part (precomputed PETSc interpolation)
#    and the perpendicular part (PETSc operator) on the evolving cells and T
#    on all cells are those on 1 rank (REL_TOL); ddt == 0 and identity slices
#    at the wall cells.
# 8. Unstructured grids without wall_layout = 1 are refused at mesh load:
#    the grid above without wall_layout, with wall_layout = 0 (the old
#    layout, wall nodes in the x guard cells) and with wall_layout = 2 must
#    stop with the error "unstructured grids must have wall_layout = 1".
#    A grid with wall_placement = 2 must stop at mesh load with "unstructured
#    grids must have wall_placement = 0 or 1".
# 9. An old (layout 0) grid, as older zoidberg versions wrote it (no
#    wall_layout, no wall_node, wall nodes in the x guard cells, MXG = 8),
#    on 4 ranks without NXPE: it must stop with the same error before the
#    processor split. With the check after the split, NXPE = 4 gives 6 x
#    cells per rank < MXG and the run stopped with "Grid X size must be >=
#    guard cell size" instead. The refusal is looked for in stdout and in
#    the BOUT.log.N of all ranks (rank 0 can be killed by another rank's
#    MPI_Abort before it writes the error to stdout); "Domain split" must be
#    in none of them.
# 10. Restart files are x-indexed, so a restart file written on the grid of
#    check 1 (wall_placement = 1) is refused on the grid of check 4
#    (wall_placement = 0) and the reverse, with the error "The restart file
#    has wall_placement = ..., the grid wall_placement = ..."; on the grid
#    that wrote it, the restart runs and T is that of the first run. A
#    restart file without wall_placement (as written before it was saved;
#    counts as 0) is refused on the grid of check 1 with the error "The
#    restart file has no wall_placement".
#
# Negative control: another outer wall value (bndry_xout) on 2 ranks must
# fail checks 1 and 2.
# The test fails if a control is not detected.

import pathlib
import shutil

import numpy as np
from boutdata.collect import collect
from boututils.run_wrapper import build_and_log, launch
from netCDF4 import Dataset
from zoidberg.field import Slab
from zoidberg.unstructured import UnstructuredPoloidalGrid, make_unstructured_grid

REL_TOL = 1e-12  # fixed before the first run
XOUT_VALUE = "3 - 0.5 * cos(2 * pi * gridvar:Z)"  # as bndry_xout in BOUT.inp
# MMS run: a source that is nonzero at the walls, and a solution that
# differs from the wall values
MMS_OPTIONS = (
    "solver:mms=true input:error_on_unused_options=false 'T:source=1 + gridvar:R' "
    "'T:solution=0.5 + gridvar:R * sin(2 * pi * gridvar:Z)'"
)
NY = 8
GRID = "grid_layout1.fci.nc"
GRID_ENDS = "grid_layout1_ends.fci.nc"  # same mesh, walls at the x ends
REFUSAL = "unstructured grids must have wall_layout = 1"
RESTART_REFUSAL = "The restart file has wall_placement = {}, the grid wall_placement = {}"


class TiltedSlab(Slab):
    """Slab field with a small constant B_R: field lines near the walls
    (also those of wall nodes) leave the domain"""

    def __init__(self):
        super().__init__(By=1.0, Bz=0.05, Bzprime=0.0)

    def Bxfunc(self, x, z, phi):
        return np.full(np.shape(x), 0.2)


def make_grid(name, placement):
    pol = UnstructuredPoloidalGrid.slab(
        9,
        8,
        1.0,
        1.0,
        R0=1.5,
        jitter=0.2,
        jitter_dirs="z",
        periodic_R=False,
        periodic_Z=True,
        seed=3,
        r_on_walls=True,
    )
    make_unstructured_grid(
        name,
        pol,
        TiltedSlab(),
        ny=NY,
        Ly=2 * np.pi,
        dirichlet_walls=True,
        wall_layout=1,
        wall_placement=placement,
        k2=False,
    )
    with Dataset(name) as f:
        assert int(f["wall_layout"][...]) == 1
        assert int(f["MXG"][...]) == 1
        assert int(f["wall_placement"][...]) == (placement == "spread")


def make_grids():
    make_grid(GRID, "spread")
    make_grid(GRID_ENDS, "ends")


def wall_rank_grid():
    """Layout-1 grid whose first and last quarter of the nodes are wall nodes
    (walls at the x ends): with NXPE = 4, ranks 0 and 3 hold only wall
    nodes"""
    pol = UnstructuredPoloidalGrid.slab(
        4,
        8,
        1.0,
        1.0,
        R0=1.5,
        jitter=0.2,
        jitter_dirs="z",
        periodic_R=False,
        periodic_Z=True,
        seed=3,
        r_on_walls=True,
    )
    name = "grid_wall_ranks.fci.nc"
    make_unstructured_grid(
        name,
        pol,
        TiltedSlab(),
        ny=NY,
        Ly=2 * np.pi,
        dirichlet_walls=True,
        wall_layout=1,
        wall_placement="ends",
        k2=False,
    )
    return name


def check_wall_ranks():
    """Check 7: ranks with only wall nodes. Returns the failed checks"""
    grid = wall_rank_grid()
    nxpe = 4
    with Dataset(grid) as f:
        kind = np.asarray(f["wall_node"][...]).round().astype(int)[1:-1, 0, 0]
    n_evolving = int(np.sum(kind == 0))
    n_inner, n_outer = int(np.sum(kind == 1)), int(np.sum(kind == 2))
    blocks = kind.reshape(nxpe, -1)
    wall_only = [r for r in range(nxpe) if np.all(blocks[r] > 0)]
    data = {}
    for nproc in (1, nxpe):
        path = f"data_wall_ranks_np{nproc}"
        status, out = run(path, grid, nproc)
        assert status == 0, out
        data[nproc] = load(path, grid)
    ref, d = data[1], data[nxpe]
    ev = ref["evolving"]
    results = [
        (f"{n_inner} inner, {n_evolving} evolving, {n_outer} outer nodes; ranks "
         f"{wall_only} of {nxpe} hold only wall nodes", wall_only == [0, nxpe - 1]),
        ("parallel and perpendicular parts nonzero",
         np.max(np.abs(ref["par"][ev])) > 0.0 and np.max(np.abs(ref["perp"][ev])) > 0.0),
    ]
    for name in ("ddt_T", "par", "perp"):
        diff = np.max(np.abs(d[name][ev] - ref[name][ev])) / np.max(np.abs(ref[name][ev]))
        results.append(
            (f"{name} on the evolving cells: max rel. difference {diff:.1e} "
             f"<= {REL_TOL:.0e}", diff <= REL_TOL)
        )
    cells = np.concatenate([ev, ref["wall"]])
    diff = np.max(np.abs(d["T"][cells] - ref["T"][cells])) / np.max(np.abs(ref["T"][cells]))
    results.append((f"T on all cells: max rel. difference {diff:.1e}", diff <= REL_TOL))
    w = d["wall"]
    results.append((f"ddt == 0 at the {len(w)} wall cells", np.all(d["ddt_T"][w] == 0.0)))
    results.append(
        ("identity parallel slices at the wall cells",
         np.all(d["T_yup"][w] == d["T"][w]) and np.all(d["T_ydown"][w] == d["T"][w]))
    )
    print(f"wall-only ranks (layout 1, NXPE = {nxpe} vs 1 rank):")
    failures = []
    for text, ok in results:
        print(f"  {text}\t... {'PASS' if ok else 'FAIL'}")
        if not ok:
            failures.append(f"wall-only ranks: {text}")
    return failures


def check_restarts():
    """Check 10: restart files of the other wall placement are refused.
    Returns the failed checks"""
    failures = []
    for source, target, placements in (
        (GRID, GRID_ENDS, (1, 0)),
        (GRID_ENDS, GRID, (0, 1)),
    ):
        path = f"data_restart_{source.split('.')[0]}"
        status, out = run(path, source, 1)
        assert status == 0, out
        first = load(path, source)
        message = RESTART_REFUSAL.format(*placements)
        status, out = run(path, target, 1, "restart=true")
        refused = status != 0 and message in out
        status, out = run(path, source, 1, "restart=true")
        same = status == 0 and np.array_equal(
            load(path, source)["T"], first["T"], equal_nan=True
        )
        for text, ok in (
            (f"restart from {source} on {target}: stops with '{message}'", refused),
            (f"restart from {source} on {source}: runs, same T", same),
        ):
            print(f"{text}\t... {'PASS' if ok else 'FAIL'}")
            if not ok:
                failures.append(text)
    # The restart files of the grid of check 1 without wall_placement
    source = f"data_restart_{GRID.split('.')[0]}"
    path = f"{source}_noplacement"
    pathlib.Path(path).mkdir(exist_ok=True)
    for restart in pathlib.Path(source).glob("BOUT.restart.*.nc"):
        shutil.copy(restart, path)
        with Dataset(pathlib.Path(path, restart.name), "a") as f:
            f.renameVariable("wall_placement", "unused_wall_placement")
    status, out = run(path, GRID, 1, "restart=true")
    message = "The restart file has no wall_placement"
    text = f"restart without wall_placement on {GRID}: stops with '{message}'"
    ok = status != 0 and message in out
    print(f"{text}\t... {'PASS' if ok else 'FAIL'}")
    if not ok:
        failures.append(text)
    return failures


def nowall_grid():
    """Layout-1 grid without Dirichlet walls (wall_node = 0 everywhere): no
    rank has wall regions"""
    pol = UnstructuredPoloidalGrid.slab(
        8,
        8,
        1.0,
        1.0,
        R0=1.5,
        jitter=0.2,
        jitter_dirs="z",
        periodic_R=False,
        periodic_Z=True,
        seed=3,
    )
    name = "grid_nowall.fci.nc"
    make_unstructured_grid(
        name,
        pol,
        Slab(By=1.0, Bz=0.05, Bzprime=0.0),
        ny=NY,
        Ly=2 * np.pi,
        dirichlet_walls=False,
        wall_layout=1,
        k2=False,
    )
    return name


def control_grid(kind):
    """Copy of the grid without wall_layout, or with wall_layout = 0 or 2, or
    with wall_placement = 2 (kind "placement2")"""
    name = f"grid_{kind}.fci.nc"
    shutil.copy(GRID, name)
    with Dataset(name, "a") as f:
        if kind == "placement2":
            f["wall_placement"][...] = 2
        elif kind == "nolayout":
            f.renameVariable("wall_layout", "unused_wall_layout")
        else:
            f["wall_layout"][...] = int(kind[-1])
    return name


def layout0_grid():
    """Old layout-0 grid of a 5 x 8 slab with Dirichlet walls: the layout-1
    grid written by zoidberg without its x padding cells, wall_layout and
    wall_node, with MXG = 8 (the wall nodes of a wall fill the x guard
    cells), the x indices of the field-line targets shifted by -1 and
    ixseps = nx + 1, built with the walls at the x ends. This is the file
    older zoidberg versions write (all variables equal, checked for the
    9 x 8 slab)"""
    pol = UnstructuredPoloidalGrid.slab(
        5,
        8,
        1.0,
        1.0,
        R0=1.5,
        jitter=0.2,
        jitter_dirs="z",
        periodic_R=False,
        periodic_Z=True,
        seed=3,
        r_on_walls=True,
    )
    src = "grid_layout0_src.fci.nc"
    make_unstructured_grid(
        src,
        pol,
        Slab(By=1.0, Bz=0.05, Bzprime=0.0),
        ny=NY,
        Ly=2 * np.pi,
        dirichlet_walls=True,
        wall_layout=1,
        wall_placement="ends",
        k2=False,
    )
    name = "grid_layout0_old.fci.nc"
    with Dataset(src) as a, Dataset(name, "w") as b:
        nx = a.dimensions["x"].size - 2
        for key, dim in a.dimensions.items():
            b.createDimension(key, nx if key == "x" else dim.size)
        for key, var in a.variables.items():
            if key in ("wall_layout", "wall_node", "wall_placement"):
                continue
            data = var[...]
            if "x" in var.dimensions:
                data = np.take(data, range(1, nx + 1), axis=var.dimensions.index("x"))
            b.createVariable(key, var.dtype, var.dimensions)[...] = data
        b["nx"][...] = nx
        b["MXG"][...] = 8
        for key in ("ixseps1", "ixseps2"):
            b[key][...] = nx + 1
        for key in ("forward_xt_prime", "backward_xt_prime"):
            b[key][...] = b[key][...] - 1
    return name


def run(path, grid, nproc, options="", nxpe=True):
    pathlib.Path(path).mkdir(exist_ok=True)
    shutil.copy("data/BOUT.inp", path)
    status, out = launch(
        f"./test_wall_layout_unstructured -d {path} mesh:file={grid} "
        + (f"NXPE={nproc} " if nxpe else "")
        + options,
        nproc=nproc,
        pipe=True,
    )
    pathlib.Path(path, "run.log").write_text(out)
    return status, out


def load(path, grid):
    """Values per cell number: evolving cells, wall cells, and the grid
    facts used by the checks"""
    with Dataset(grid) as f:
        cells = np.asarray(f["cell_number"][...]).round().astype(int)
        kind = np.asarray(f["wall_node"][...]).round().astype(int)
        xt = {d: np.asarray(f[f"{d}_xt_prime"][...]) for d in ("forward", "backward")}
        R = np.asarray(f["R"][...])
        Rt = {d: np.asarray(f[f"{d}_R"][...]) for d in ("forward", "backward")}
    nx = cells.shape[0]
    evolving, wall = kind == 0, kind > 0
    out = {"evolving": cells[evolving], "wall": cells[wall]}
    for name in ("ddt_T", "T", "par", "perp", "T_yup", "T_ydown"):
        v = collect(name, path=path, xguards=True, yguards=False, info=False)[-1]
        by_cell = np.full(cells.max() + 1, np.nan)
        by_cell[cells[cells >= 0]] = v[cells >= 0]
        out[name] = by_cell
    # Parallel boundary points (evolving), wall nodes marked as such (none),
    # and wall nodes whose field lines leave the domain (beyond the walls)
    xidx = np.arange(nx)[:, None, None]
    out["n_par_bndry"] = sum(int(np.sum((xt[d] != xidx) & evolving)) for d in xt)
    out["n_wall_hits"] = sum(int(np.sum((xt[d] != xidx) & wall)) for d in xt)
    rmin, rmax = R[wall].min(), R[wall].max()
    out["n_wall_leave"] = sum(
        int(np.sum(((Rt[d] < rmin - 1e-9) | (Rt[d] > rmax + 1e-9)) & wall)) for d in Rt
    )
    return out


def checks(run_data, ref, label):
    """Returns the list of failed checks"""
    failures = []
    ev, wall = ref["evolving"], ref["wall"]
    scale = {k: np.max(np.abs(ref[k][ev])) for k in ("ddt_T", "T")}
    results = []
    same_cells = np.array_equal(np.sort(run_data["evolving"]), np.sort(ev)) and (
        np.array_equal(np.sort(run_data["wall"]), np.sort(wall))
    )
    results.append(("same evolving and wall cells", same_cells, "cells"))
    if same_cells:
        d = np.max(np.abs(run_data["ddt_T"][ev] - ref["ddt_T"][ev])) / scale["ddt_T"]
        results.append(
            (f"ddt on the evolving cells: max rel. difference {d:.1e} <= {REL_TOL:.0e}",
             d <= REL_TOL, "ddt evolving")
        )
        all_cells = np.concatenate([ev, wall])
        d = np.max(np.abs(run_data["T"][all_cells] - ref["T"][all_cells])) / scale["T"]
        results.append(
            (f"T on all cells (walls set by dirichlet_node): max rel. difference {d:.1e}",
             d <= REL_TOL, "T walls")
        )
    if not label.startswith("control"):
        w = run_data["wall"]
        ok = np.all(run_data["ddt_T"][w] == 0.0)
        results.append((f"ddt == 0 at the {len(w)} wall cells", ok, "ddt walls zero"))
        ok = np.all(run_data["T_yup"][w] == run_data["T"][w]) and np.all(
            run_data["T_ydown"][w] == run_data["T"][w]
        )
        results.append(("identity parallel slices at the wall cells", ok, "slices walls"))
    print(f"{label}:")
    for text, ok, name in results:
        print(f"  {text}\t... {'PASS' if ok else 'FAIL'}")
        if not ok:
            failures.append(name)
    return failures


def test_wall_layout_unstructured():
    build_and_log("Wall layout test (unstructured, Dirichlet walls)")
    make_grids()

    failures = []
    data = {}
    for nproc in (1, 2):
        path = f"data_layout1_np{nproc}"
        status, out = run(path, GRID, nproc)
        assert status == 0, out
        data[nproc] = load(path, GRID)
    ref = data[1]

    # The test is not trivial
    ev = ref["evolving"]
    facts = [
        ("parallel part nonzero", np.max(np.abs(ref["par"][ev])) > 0.0),
        ("perpendicular part nonzero", np.max(np.abs(ref["perp"][ev])) > 0.0),
        (f"{ref['n_par_bndry']} parallel boundary points", ref["n_par_bndry"] > 0),
        (f"{ref['n_wall_leave']} wall-node field lines leave the domain",
         ref["n_wall_leave"] > 0),
        (f"{ref['n_wall_hits']} wall nodes are parallel boundary points",
         ref["n_wall_hits"] == 0),
    ]
    print("reference (1 rank):")
    for text, ok in facts:
        print(f"  {text}\t... {'PASS' if ok else 'FAIL'}")
        if not ok:
            failures.append(text)

    failures += [f"1 rank: {f}" for f in checks(ref, ref, "1 rank")]
    failures += [f"2 ranks: {f}" for f in checks(data[2], ref, "2 ranks")]

    # Check 4: the same mesh with the walls at the x ends, on 2 ranks
    status, out = run("data_ends_np2", GRID_ENDS, 2)
    assert status == 0, out
    ends = load("data_ends_np2", GRID_ENDS)
    failures += [
        f"walls at the x ends: {f}"
        for f in checks(ends, ref, "walls at the x ends (same mesh), 2 ranks")
    ]
    # The wall regions by name: bndry_wall_out (same value as bndry_xout) is a
    # recognised option also on the rank without outer wall nodes
    with Dataset(GRID_ENDS) as f:
        kind = np.asarray(f["wall_node"][...]).round().astype(int)[1:-1, 0, 0]
    no_outer = [r for r, b in enumerate(kind.reshape(2, -1)) if not np.any(b == 2)]
    status, out = run(
        "data_wall_out", GRID_ENDS, 2, f"'T:bndry_wall_out=dirichlet_node({XOUT_VALUE})'"
    )
    ok = status == 0 and no_outer == [0]
    if ok:
        d = load("data_wall_out", GRID_ENDS)
        ok = np.array_equal(d["T"], ends["T"], equal_nan=True) and np.array_equal(
            d["ddt_T"], ends["ddt_T"], equal_nan=True
        )
    print(f"bndry_wall_out on 2 ranks (ranks {no_outer} without outer wall nodes): "
          f"runs, same T and ddt\t... {'PASS' if ok else 'FAIL'}")
    if not ok:
        failures.append("bndry_wall_out")
    # A recognised option also if no rank has wall nodes (layout 1)
    status, out = run(
        "data_nowall", nowall_grid(), 1, "'T:bndry_wall_in=dirichlet_node(1)'"
    )
    ok = status == 0
    print(f"bndry_wall_in without wall nodes: runs\t... {'PASS' if ok else 'FAIL'}")
    if not ok:
        failures.append("bndry_wall_in without wall nodes")

    # MMS sources and errors (solver:mms): the wall nodes still do not evolve,
    # and their error is not counted
    grid = GRID
    status, out = run("data_mms", grid, 1, MMS_OPTIONS)
    assert status == 0, out
    d = load("data_mms", grid)
    err = collect("E_T", path="data_mms", xguards=True, yguards=False, info=False)[-1]
    with Dataset(grid) as f:
        wall = np.asarray(f["wall_node"][...]) > 0
    results = [
        ("ddt == 0 at the wall cells", np.all(d["ddt_T"][d["wall"]] == 0.0)),
        ("MMS error 0 at the wall cells", np.all(err[wall] == 0.0)),
        ("MMS error nonzero elsewhere", np.max(np.abs(err[~wall & (err == err)])) > 0.0),
    ]
    print("MMS (layout 1, 1 rank):")
    for text, ok in results:
        print(f"  {text}\t... {'PASS' if ok else 'FAIL'}")
        if not ok:
            failures.append(f"MMS: {text}")

    failures += check_wall_ranks()
    failures += check_restarts()

    # Check 8: unstructured grids without wall_layout = 1 are refused
    for kind, found in (
        ("nolayout", "wall_layout is missing"),
        ("layout0", "found wall_layout = 0"),
        ("layout2", "found wall_layout = 2"),
    ):
        status, out = run(f"data_{kind}", control_grid(kind), 1)
        ok = status != 0 and REFUSAL in out and found in out
        print(f"grid {kind}: stops with '{REFUSAL}' ({found})"
              f"\t... {'PASS' if ok else 'FAIL'}")
        if not ok:
            failures.append(f"grid {kind} not refused")
    # A wall_placement other than 0 or 1 is refused at mesh load too, not
    # only when the dump file is written (BoutMesh::load prints "Option MXG"
    # right after the check, so it is absent from a refused run)
    status, out = run("data_placement2", control_grid("placement2"), 1)
    ok = (
        status != 0
        and "unstructured grids must have wall_placement = 0 or 1" in out
        and "found wall_placement = 2" in out
        and "Option MXG" not in out  # mesh load stopped before printing it
    )
    print(f"grid with wall_placement = 2: stops at mesh load"
          f"\t... {'PASS' if ok else 'FAIL'}")
    if not ok:
        failures.append("grid wall_placement = 2 not refused at load")

    # Check 9: an old layout-0 grid on 4 ranks without NXPE is refused
    # before the processor split. Every rank writes the error to its
    # BOUT.log.N, but only rank 0 to stdout, and the first rank to call
    # MPI_Abort (100 ms after its message) can kill rank 0 before rank 0 has
    # written it (a slow or oversubscribed rank 0). So the refusal is looked
    # for in stdout and all logs of the run, and the processor split must be
    # in none of them.
    path = "data_layout0_old_np4"
    for log in pathlib.Path(path).glob("BOUT.log.*"):
        log.unlink()  # no logs of an earlier run
    status, out = run(path, layout0_grid(), 4, nxpe=False)
    texts = {"stdout": out}
    for log in sorted(pathlib.Path(path).glob("BOUT.log.*")):
        texts[log.name] = log.read_text(errors="replace")
    message = "(wall_layout is missing)"  # only in the formatted message
    refused_in = [k for k, t in texts.items() if REFUSAL in t and message in t]
    split_in = [k for k, t in texts.items() if "Domain split" in t]
    sub = [
        (f"exit status {status} != 0", status != 0),
        (f"'{REFUSAL}' ... '{message}' in {refused_in or 'no output'}", bool(refused_in)),
        (f"'Domain split' in {split_in or 'no output'}", not split_in),
    ]
    ok = all(c for _, c in sub)
    print(f"old layout-0 grid, 4 ranks, no NXPE: stops with '{REFUSAL}' before "
          f"the processor split\t... {'PASS' if ok else 'FAIL'}")
    if not ok:
        for text, c in sub:
            print(f"  {text}\t... {'PASS' if c else 'FAIL'}")
        for name, text in texts.items():
            print(f"  --- tail of {name} ---\n" + "\n".join(text.splitlines()[-15:]))
        failures.append("old layout-0 grid on 4 ranks not refused")

    # Negative control: another outer wall value on 2 ranks must be detected
    # by checks 1 and 2
    status, out = run(
        "data_control_wall", GRID, 2, "'T:bndry_xout=dirichlet_node(2.5)'"
    )
    assert status == 0, out
    found = checks(load("data_control_wall", GRID), ref, "control wall value")
    expected = {"ddt evolving", "T walls"}
    detected = expected <= set(found)
    print(f"negative control wall value: expected {sorted(expected)}, got "
          f"{sorted(found)}\t... {'PASS' if detected else 'FAIL'}")
    if not detected:
        failures.append("negative control wall value not detected")

    assert not failures, failures


if __name__ == "__main__":
    test_wall_layout_unstructured()
