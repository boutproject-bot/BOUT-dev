# Batch call of the unstructured perpendicular operator
# (FV::Div_a_Grad_perp_FCI::apply, terms with the same f share one face
# gradient):
#
# * the result and the flows of every term are bitwise those of a single
#   operator() call, for 1 to 5 terms with repeated and distinct f, with and
#   without flows, with and without upwinding; the coefficients are
#   temporaries held by the terms; also an empty term list, a and f the
#   same object, one a for several terms, and flow vectors that hold other
#   fields before the call;
# * passing one flow vector only throws;
# * the same f object with other data in a second batch call gives the
#   result for the new data;
# * the default batch call (single pass over each matrix, own kernel; up to
#   4 terms at a time) agrees with the PETSc path at round-off: for every
#   result, max |difference| / max |reference| over the field <= 1e-12;
#   for both flows of a term, max |difference| / S <= 1e-12 with the flux
#   scale S = max(max |flowR|, max |flowZ|) of the reference (all cells and
#   ranks; the flowZ of the R-only field f4 nearly cancels); both are
#   finite everywhere; also for a second operator with other matrices.
#   Single calls after it are bitwise unchanged.
#
# * the default batch call really takes the single-pass kernel: it makes no
#   MatMult call (PETSc event log, all ranks), while the reference batch
#   call and the default call with upwinding (PETSc path) make some.
#
# Run on 1, 2 and 3 ranks (NXPE: the face gradients need ghost cells). Also
# on a grid with Dirichlet wall nodes at the x ends (3 x 12 nodes per plane:
# 12 inner wall, 12 evolving, 12 outer wall nodes, 4 planes): with NXPE = 3
# ranks 0 and 2 hold only wall nodes (checked from the grid's wall_node),
# and with NYPE = 2 (split in y). All checks above hold in every run.

import pathlib
import shutil

import numpy as np
from boutdata.collect import collect
from boututils.run_wrapper import build_and_log, launch_safe
from netCDF4 import Dataset
from zoidberg.field import Slab
from zoidberg.unstructured import (
    UnstructuredPoloidalGrid,
    make_test_grid,
    make_unstructured_grid,
)

WALL_GRID = "grid_walls.fci.nc"


def make_wall_grid():
    """Slab with Dirichlet wall nodes at the x ends (wall_placement =
    "ends"); returns wall_node along x (0 evolving, 1 inner, 2 outer)"""
    pol = UnstructuredPoloidalGrid.slab(
        3,
        12,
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
        WALL_GRID,
        pol,
        Slab(By=1.0, Bz=0.05, Bzprime=0.1),
        ny=4,
        Ly=2.0,
        yperiodic=False,
        walls_y=True,
        dirichlet_walls=True,
        wall_layout=1,
        wall_placement="ends",
    )
    with Dataset(WALL_GRID) as f:
        return np.asarray(f["wall_node"][...]).round().astype(int)[1:-1, 0, 0]


def test_dagp_unstructured_batch():
    make_test_grid("bout_mms_cyl", 32, filename="grid.fci.nc", ny=3, wall_layout=1)
    kind = make_wall_grid()
    build_and_log("Perpendicular operator batch call")

    failures = []
    # NXPE = 3 on the wall grid: ranks 0 and 2 hold only wall nodes
    blocks = kind.reshape(3, -1)
    wall_only = [r for r in range(3) if np.all(blocks[r] > 0)]
    ok = wall_only == [0, 2] and np.all(blocks[1] == 0)
    print(f"wall grid, NXPE = 3: ranks {wall_only} hold only wall nodes"
          f"\t... {'PASS' if ok else 'FAIL'}")
    if not ok:
        failures.append("wall grid: no wall-only ranks with NXPE = 3")

    runs = [(f"{n} ranks", n, f"NXPE={n}", "data") for n in (1, 2, 3)] + [
        ("wall grid, NXPE = 3", 3, f"NXPE=3 mesh:file={WALL_GRID}", "data_walls_nxpe3"),
        ("wall grid, NYPE = 2", 2, f"NXPE=1 mesh:file={WALL_GRID}", "data_walls_nype2"),
    ]
    for label, nproc, args, path in runs:
        if path != "data":
            pathlib.Path(path).mkdir(exist_ok=True)
            shutil.copy("data/BOUT.inp", path)

        def get(name):
            return collect(name, path=path, info=False)

        status, out = launch_safe(
            f"./test_dagp_unstructured_batch -d {path} {args}", nproc=nproc, pipe=True
        )
        log_name = f"run_np{nproc}.log" if path == "data" else f"{path}/run.log"
        with open(log_name, "w") as log:
            log.write(out)
        assert status == 0, out
        differences = int(get("differences"))
        follows = int(get("follows_data"))
        max_result = float(get("max_result"))
        max_flow = float(get("max_flow"))
        flow_error = int(get("flow_error"))
        max_relative = float(get("max_relative_difference"))
        not_finite = int(get("not_finite"))
        kernel_mults = int(get("kernel_mat_mults"))
        reference_mults = int(get("reference_mat_mults"))
        upwinding_mults = int(get("upwinding_mat_mults"))
        print(
            f"{label}: {differences} differences, follows data {follows}, "
            f"max |result| {max_result:.3e}, max |flow| {max_flow:.3e}, "
            f"single pass: max relative difference {max_relative:.3e}, "
            f"{not_finite} not finite; MatMult calls: default batch call "
            f"{kernel_mults}, reference {reference_mults}, upwinding {upwinding_mults}"
        )
        if differences != 0:
            failures.append(f"{label}: batch differs from single calls")
        if follows != 1:
            failures.append(f"{label}: result does not follow the data of f")
        if not max_result > 0:
            failures.append(f"{label}: results are zero")
        if not max_flow > 0:
            failures.append(f"{label}: flows are zero")
        if flow_error != 1:
            failures.append(f"{label}: one flow vector only did not throw")
        if not max_relative <= 1e-12 or not_finite != 0:
            failures.append(f"{label}: single-pass batch call differs")
        if not (kernel_mults == 0 and reference_mults > 0 and upwinding_mults > 0):
            failures.append(f"{label}: the default batch call does not use the kernel")
    assert not failures, failures
