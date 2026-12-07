# K2 parallel conduction (conduction_method = PetscOperatorK2) with Dirichlet
# wall nodes inside the x range (wall_layout = 1), on any processor split:
#
# * grid: a zoidberg slab, 3 x 12 nodes per plane with centroid unknowns
#   (so zoidberg writes the K2 matrices), 8 planes, open field lines
#   (walls_y=True) in a field with a small constant B_R: the inner wall (12
#   nodes, smallest R), 12 evolving nodes, the outer wall (12 nodes,
#   largest R), in this order along x (zoidberg wall_placement = "ends").
#   Field lines end on the y walls and on the side walls, and
#   the K2 legs of the evolving nodes interpolate between evolving and wall
#   nodes;
# * kappa and T: smooth functions of R, Z and y (T with other values on the
#   parallel walls), the divergence with and without the parallel wall flux.
#
# Check (tolerance fixed before the first run): the K2 divergence on the
# evolving cells and on the wall cells, matched by cell_number, is that on
# 1 rank to REL_TOL relative (to the largest value on 1 rank) for
# NXPE x NYPE = 2 x 1, 3 x 1, 2 x 2 and 3 x 2. With NXPE = 3 ranks 0 and 2
# of each y block hold only wall nodes (no evolving cells, no PETSc leg
# rows); the runtest checks that they do.
#
# The matrices (forward and backward, K2, perpendicular operator: 11 of them)
# that each rank assembles from its own rows of the grid arrays (readLocalCSR)
# are equal (PETSc MatEqual) to those assembled from the arrays read in full,
# on 1, 2 (2 x 1) and 4 (2 x 2) ranks.
#
# Negative control (temporary source edit, not part of this test): leaving
# out the wall-cell values of the ranks that hold only wall nodes when the
# K2 input vectors are built (makePetscCellVector) makes the NXPE = 3 runs
# fail and keeps the others passing; see the T-103-4B evidence.

import pathlib
import shutil
import time

import numpy as np
from boutdata.collect import collect
from boututils.run_wrapper import build_and_log, launch_safe
from netCDF4 import Dataset
from zoidberg.field import Slab
from zoidberg.unstructured import UnstructuredPoloidalGrid, make_unstructured_grid

GRID = "grid.fci.nc"
NY = 8
REL_TOL = 1e-12  # fixed before the first run
CSR_MATRICES = 11  # forward, backward, K2 x 2, perpendicular operator x 7
CSR_SPLITS = ((1, 1), (2, 1), (2, 2))  # np = 1, 2, 4
SPLITS = ((2, 1), (3, 1), (2, 2), (3, 2))  # (NXPE, NYPE)


class TiltedSlab(Slab):
    """Slab field with a small constant B_R: field lines leave through the
    side walls"""

    def __init__(self):
        super().__init__(By=1.0, Bz=0.05, Bzprime=0.1)

    def Bxfunc(self, x, z, phi):
        return np.full(np.shape(x), 0.2)


def make_grid():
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
    pol.use_centroid_dofs()
    _, _, stats = make_unstructured_grid(
        GRID,
        pol,
        TiltedSlab(),
        ny=NY,
        Ly=2.0,
        yperiodic=False,
        walls_y=True,
        dirichlet_walls=True,
        wall_placement="ends",
    )
    with Dataset(GRID) as f:
        assert int(f["wall_layout"][...]) == 1
        assert "k2_forward_weights" in f.variables
        kind = np.asarray(f["wall_node"][...]).round().astype(int)[1:-1, 0, 0]
    print(
        f"Grid: {stats['n_nodes']} nodes per plane ({int(np.sum(kind == 1))} inner "
        f"wall, {int(np.sum(kind == 0))} evolving, {int(np.sum(kind == 2))} outer "
        f"wall), {NY} planes, boundary legs {stats['forward_hits']} forward, "
        f"{stats['backward_hits']} backward"
    )
    return kind


def run(nxpe, nype):
    path = f"data_{nxpe}x{nype}"
    pathlib.Path(path).mkdir(exist_ok=True)
    shutil.copy("data/BOUT.inp", path)
    start = time.time()
    status, out = launch_safe(
        f"./test_k2_walls_unstructured -d {path} NXPE={nxpe}",
        nproc=nxpe * nype,
        pipe=True,
    )
    pathlib.Path(path, "run.log").write_text(out)
    assert status == 0, out
    print(f"  {path}: {nxpe * nype} rank(s), {time.time() - start:.1f} s")
    return load(path)


def check_csr_identity(nxpe, nype):
    """The matrices made from the rows of each rank equal those made from the
    arrays read in full"""
    path = f"data_csr_{nxpe}x{nype}"
    pathlib.Path(path).mkdir(exist_ok=True)
    shutil.copy("data/BOUT.inp", path)
    status, out = launch_safe(
        f"./test_k2_walls_unstructured -d {path} NXPE={nxpe} csr_identity=true",
        nproc=nxpe * nype,
        pipe=True,
    )
    pathlib.Path(path, "run.log").write_text(out)
    assert status == 0, out
    compared = int(collect("csr_compared", path=path, info=False))
    different = int(collect("csr_different", path=path, info=False))
    ok = compared == CSR_MATRICES and different == 0
    print(
        f"{nxpe * nype} rank(s): {compared} matrices from the own rows compared with "
        f"those from the full arrays, {different} differ\t... {'PASS' if ok else 'FAIL'}"
    )
    return [] if ok else [f"{nxpe * nype} rank(s): matrices from the own rows"]


def load(path):
    """Values per cell number on the evolving and on the wall cells"""

    def get(name):
        return collect(name, path=path, xguards=True, yguards=False, info=False)

    cells = get("cell_number").round().astype(int)
    kind = get("wall_node").round().astype(int)
    out = {}
    for name in ("div_k2_bndry", "div_k2_nobndry"):
        v = get(name)
        for part, mask in (("evolving", kind == 0), ("wall", kind > 0)):
            by_cell = np.full(cells.max() + 1, np.nan)
            by_cell[cells[mask]] = v[mask]
            out[(name, part)] = (by_cell, np.sort(cells[mask]))
    return out


def test_k2_walls_unstructured():
    build_and_log("K2 test with wall nodes (unstructured, wall_layout = 1)")
    kind = make_grid()

    failures = []
    # NXPE = 3: ranks 0 and 2 hold only wall nodes
    blocks = kind.reshape(3, -1)
    wall_only = [r for r in range(3) if np.all(blocks[r] > 0)]
    ok = wall_only == [0, 2]
    print(
        f"NXPE = 3: ranks {wall_only} hold only wall nodes\t... {'PASS' if ok else 'FAIL'}"
    )
    if not ok:
        failures.append("wall-only ranks")

    ref = run(1, 1)
    for key, (values, cells) in ref.items():
        ok = len(cells) > 0 and np.all(np.isfinite(values[cells]))
        ok = ok and np.max(np.abs(values[cells])) > 0.0
        print(
            f"1 rank: {key[0]} on the {key[1]} cells finite, nonzero\t... "
            f"{'PASS' if ok else 'FAIL'}"
        )
        if not ok:
            failures.append(f"1 rank: {key}")

    for nxpe, nype in SPLITS:
        data = run(nxpe, nype)
        for key, (values, cells) in ref.items():
            label = f"{nxpe} x {nype}: {key[0]} on the {key[1]} cells"
            other, other_cells = data[key]
            if not np.array_equal(cells, other_cells):
                print(f"{label}: other cells\t... FAIL")
                failures.append(label)
                continue
            scale = np.max(np.abs(values[cells]))
            diff = np.max(np.abs(other[cells] - values[cells])) / scale
            ok = diff <= REL_TOL  # also False for NaN
            print(
                f"{label}: max rel. difference {diff:.1e} <= {REL_TOL:.0e}\t... "
                f"{'PASS' if ok else 'FAIL'}"
            )
            if not ok:
                failures.append(label)

    for nxpe, nype in CSR_SPLITS:
        failures += check_csr_identity(nxpe, nype)

    assert not failures, failures


if __name__ == "__main__":
    test_k2_walls_unstructured()
