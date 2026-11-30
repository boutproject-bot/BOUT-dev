# Dirichlet wall nodes inside the x range (grid integer wall_layout = 1):
# one right-hand-side evaluation in both wall layouts.
#
# * grid: a zoidberg slab, 9 x 8 nodes per plane, 8 planes, Dirichlet walls
#   at the smallest and largest R (8 nodes each), written twice from the
#   same planes and field: layout 0 (wall nodes in the x guard cells,
#   MXG = 8) and layout 1 (wall nodes inside the x range, MXG = 1). The
#   field has a small constant B_R, so some evolving nodes and some wall
#   nodes have field lines that leave through the walls (parallel boundary
#   points in layout 0; wall nodes are never parallel boundary points);
# * model: dT/dt = Grad2_par2(T) + Grad_par(T) + Div(K Grad_perp T) + K
#   (FCI parallel slices from the precomputed interpolation, the
#   unstructured perpendicular operator, and a source that is nonzero at the
#   wall nodes too), bndry_xin/xout = dirichlet_node(...) with wall
#   values that differ from the initial profile, evaluated once by a solver
#   that only calls the right-hand side (with the solver's boundary
#   handling before and after it).
#
# Checks, with the tolerance fixed before the first run (REL_TOL, relative
# to the largest value of the reference; the two layouts number the PETSc
# rows differently, so sums may be taken in another order):
#
# 1. The time derivative on the evolving cells, matched by cell_number, is
#    that of layout 0 on 1 rank (the reference: the code path that existed
#    before wall_layout), for layout 1 on 1 rank and for both layouts on 2
#    ranks (NXPE = 2);
# 2. T on all cells, including the wall nodes (set by dirichlet_node), is
#    that of the reference;
# 3. layout 1: the time derivative is exactly 0 at the wall nodes (set by
#    the solver: the right-hand side is not zero there), and their
#    parallel slices are their own values (T_yup = T_ydown = T exactly);
# 4. bndry_wall_out (the outer wall region by name) is accepted on 2 ranks
#    and gives the same result; bndry_wall_in is a recognised option on a
#    layout-1 grid without wall nodes (no rank has the region);
# 5. with solver:mms = true the MMS source does not evolve the wall nodes
#    (ddt == 0 there) and their MMS error E_T is 0 (not counted);
# 6. the test is not trivial: parallel and perpendicular parts are nonzero,
#    there are parallel boundary points, and wall nodes whose field lines
#    leave the domain;
# 7. ranks that hold only wall nodes (layout 1, a 4 x 8 slab: 8 inner wall,
#    16 evolving and 8 outer wall nodes per plane, NXPE = 4, so ranks 0 and
#    3 have no evolving cells and no PETSc leg rows): the run succeeds, and
#    the time derivative, the parallel part (precomputed PETSc interpolation)
#    and the perpendicular part (PETSc operator) on the evolving cells and T
#    on all cells are those on 1 rank (REL_TOL); ddt == 0 and identity slices
#    at the wall cells. NXPE = 4 is beyond the limit of the old layout
#    (NXPE <= n_evolving / MXG = 16 / 8 with the walls in the x guards).
#
# Negative controls:
#  - "nolayout": the layout-1 grid without wall_layout (read as the old
#    layout: the wall nodes are then evolved interior cells): checks 1, 2
#    and 3 must fail;
#  - "badlayout": wall_layout = 2 must stop with an error naming it.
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


class TiltedSlab(Slab):
    """Slab field with a small constant B_R: field lines near the walls
    (also those of wall nodes) leave the domain"""

    def __init__(self):
        super().__init__(By=1.0, Bz=0.05, Bzprime=0.0)

    def Bxfunc(self, x, z, phi):
        return np.full(np.shape(x), 0.2)


def make_grids():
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
    for layout in (0, 1):
        make_unstructured_grid(
            f"grid_layout{layout}.fci.nc",
            pol,
            TiltedSlab(),
            ny=NY,
            Ly=2 * np.pi,
            dirichlet_walls=True,
            wall_layout=layout,
            k2=False,
        )
        # The files really have the two layouts
        with Dataset(f"grid_layout{layout}.fci.nc") as f:
            has = int(f["wall_layout"][...]) if "wall_layout" in f.variables else 0
            assert has == layout, (layout, has)
            assert int(f["MXG"][...]) == (1 if layout == 1 else 8)


def wall_rank_grid():
    """Layout-1 grid whose first and last quarter of the nodes are wall nodes:
    with NXPE = 4, ranks 0 and 3 hold only wall nodes"""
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
        (f"NXPE = {nxpe} beyond the old limit n_evolving / MXG = "
         f"{n_evolving // max(n_inner, n_outer)}",
         nxpe > n_evolving // max(n_inner, n_outer)),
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
    """Copy of the layout-1 grid without wall_layout, or with wall_layout = 2"""
    name = f"grid_{kind}.fci.nc"
    shutil.copy("grid_layout1.fci.nc", name)
    with Dataset(name, "a") as f:
        if kind == "nolayout":
            f.renameVariable("wall_layout", "unused_wall_layout")
        else:
            f["wall_layout"][...] = 2
    return name


def run(path, grid, nproc, options=""):
    pathlib.Path(path).mkdir(exist_ok=True)
    shutil.copy("data/BOUT.inp", path)
    status, out = launch(
        f"./test_wall_layout_unstructured -d {path} mesh:file={grid} NXPE={nproc} "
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
        mxg = int(f["MXG"][...])
        layout = int(f["wall_layout"][...]) if "wall_layout" in f.variables else 0
        xt = {d: np.asarray(f[f"{d}_xt_prime"][...]) for d in ("forward", "backward")}
        if layout == 1:
            kind = np.asarray(f["wall_node"][...]).round().astype(int)
    nx = cells.shape[0]
    if layout == 1:
        evolving, wall = kind == 0, kind > 0
    else:
        evolving = np.zeros(cells.shape, dtype=bool)
        evolving[mxg : nx - mxg] = True
        wall = (cells >= 0) & ~evolving
    out = {"evolving": cells[evolving], "wall": cells[wall], "layout": layout}
    for name in ("ddt_T", "T", "par", "perp", "T_yup", "T_ydown"):
        v = collect(name, path=path, xguards=True, yguards=False, info=False)[-1]
        by_cell = np.full(cells.max() + 1, np.nan)
        by_cell[cells[cells >= 0]] = v[cells >= 0]
        out[name] = by_cell
    # Parallel boundary points (evolving), and wall nodes whose field lines
    # leave the domain (layout 0 sentinels)
    xidx = np.arange(nx)[:, None, None]
    out["n_par_bndry"] = sum(int(np.sum((xt[d] != xidx) & evolving)) for d in xt)
    out["n_wall_hits"] = sum(int(np.sum((xt[d] != xidx) & wall)) for d in xt)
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
    if run_data["layout"] == 1 or label.startswith("control"):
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
    for layout in (0, 1):
        for nproc in (1, 2):
            path = f"data_layout{layout}_np{nproc}"
            grid = f"grid_layout{layout}.fci.nc"
            status, out = run(path, grid, nproc)
            assert status == 0, out
            data[(layout, nproc)] = load(path, grid)
    ref = data[(0, 1)]

    # The test is not trivial
    ev = ref["evolving"]
    facts = [
        ("parallel part nonzero", np.max(np.abs(ref["par"][ev])) > 0.0),
        ("perpendicular part nonzero", np.max(np.abs(ref["perp"][ev])) > 0.0),
        (f"{ref['n_par_bndry']} parallel boundary points", ref["n_par_bndry"] > 0),
        (f"{ref['n_wall_hits']} wall-node field lines leave the domain (layout 0)",
         ref["n_wall_hits"] > 0),
        (f"{data[(1, 1)]['n_wall_hits']} in layout 1", data[(1, 1)]["n_wall_hits"] == 0),
        (f"{data[(1, 1)]['n_par_bndry']} parallel boundary points in layout 1",
         data[(1, 1)]["n_par_bndry"] == ref["n_par_bndry"]),
    ]
    print("reference (layout 0, 1 rank):")
    for text, ok in facts:
        print(f"  {text}\t... {'PASS' if ok else 'FAIL'}")
        if not ok:
            failures.append(text)

    for (layout, nproc), d in data.items():
        if (layout, nproc) != (0, 1):
            label = f"layout {layout}, {nproc} rank(s)"
            failures += [f"{label}: {f}" for f in checks(d, ref, label)]

    # The wall regions by name: bndry_wall_out (same value as bndry_xout) is a
    # recognised option also on the rank without outer wall nodes
    grid = "grid_layout1.fci.nc"
    status, out = run(
        "data_wall_out", grid, 2, f"'T:bndry_wall_out=dirichlet_node({XOUT_VALUE})'"
    )
    ok = status == 0
    if ok:
        d = load("data_wall_out", grid)
        ok = np.array_equal(d["T"], data[(1, 2)]["T"], equal_nan=True) and np.array_equal(
            d["ddt_T"], data[(1, 2)]["ddt_T"], equal_nan=True
        )
    print(f"bndry_wall_out on 2 ranks: runs, same T and ddt\t... {'PASS' if ok else 'FAIL'}")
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

    # Negative controls
    grid = control_grid("nolayout")
    status, out = run("data_nolayout", grid, 1)
    # Classified by the wall_node of the layout-1 grid (same positions)
    found = (
        checks(load("data_nolayout", "grid_layout1.fci.nc"), ref, "control nolayout")
        if status == 0
        else ["crash"]
    )
    expected = {"ddt evolving", "T walls", "ddt walls zero"}
    detected = expected <= set(found)
    print(f"negative control nolayout: expected {sorted(expected)}, got {sorted(found)}"
          f"\t... {'PASS' if detected else 'FAIL'}")
    if not detected:
        failures.append("negative control nolayout not detected")
    status, out = run("data_badlayout", control_grid("badlayout"), 1)
    detected = status != 0 and "Unknown wall_layout = 2" in out
    print(f"negative control badlayout: stops with 'Unknown wall_layout = 2'"
          f"\t... {'PASS' if detected else 'FAIL'}")
    if not detected:
        failures.append("negative control badlayout not detected")

    assert not failures, failures


if __name__ == "__main__":
    test_wall_layout_unstructured()
