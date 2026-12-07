# Memory use of the grid arrays of an unstructured FCI grid, per rank.
#
# The CSR matrices of the grid (dagp_us_* and k2_*) are the largest arrays of
# the file. A rank needs only the entries of the rows it owns, so its memory
# for them has to fall with the number of ranks, and it must not hold the
# arrays of the whole grid. The test makes a grid like US_slab_y_64 (48 nodes
# per plane, 64 planes; the arrays are 33 MiB of 37 MB) and the same grid
# without the dagp_us_* and k2_* arrays, runs both on 2 ranks and reads the
# resident memory of each rank from /proc/self/status after each step of the
# setup of the operators (test_grid_memory_unstructured.cxx):
#
# * after BoutInitialise: the grid with the arrays must not need more memory
#   than the grid without them. This fails if the grid source reads the arrays
#   when it is made (S is the size of the arrays);
# * after the K2 and perpendicular operators are made, and the free memory of the
#   Array store and the heap is returned to the system (Array::cleanup and
#   malloc_trim): the memory that this returns must be small. It is about S per
#   rank if every rank reads all the arrays of the grid into Array, which keeps
#   them. The memory that the operators need (the PETSc matrices, about
#   3 S / ranks) is printed, but it is not compared.
#
# The limit for both is 1/4 S. Measured, with the arrays read in full, the
# first (start-up) is 1 S before the lazy reading of GRID-MEM-2 (0.03 S after),
# and the second 0.97 S before the reading of the rows of the rank only (0 to
# 0.08 S after).
# Linux only (glibc): the memory is read from /proc/self/status, and malloc_trim
# returns it.

import pathlib
import shutil

import netCDF4
import numpy as np
import pytest
from boututils.run_wrapper import build_and_log, launch_safe
from zoidberg.field import Slab
from zoidberg.unstructured import UnstructuredPoloidalGrid, make_unstructured_grid

NPROC = 2

# Limits in units of S, the size of the dagp_us_* and k2_* arrays
INIT_LIMIT = 0.25
HELD_LIMIT = 0.25


class ThisField(Slab):
    """Field of grids/fci_unstructured/create_unstructured_grids.py"""

    def __init__(self, By, Byprime, xcentre, Bz=0.0):
        self.By = By
        self.Byprime = Byprime
        self.xcentre = xcentre
        self.Bz = Bz

    def Bxfunc(self, x, z, phi):
        return np.full(x.shape, 0.0)

    def Bzfunc(self, x, z, phi):
        return np.full(x.shape, self.Bz)

    def Byfunc(self, x, z, phi):
        return np.full(x.shape, self.By) + self.Byprime * np.sin(
            (x - self.xcentre) * 2.0 * np.pi
        )


def is_matrix(name):
    return name.startswith(("dagp_us_", "k2_")) and name != "dagp_us_volume"


def make_grids(full, stripped):
    """US_slab_y_64 and the same grid without its matrices. Returns the size
    of the matrices in bytes"""
    pol = UnstructuredPoloidalGrid.slab(
        6,
        8,
        1.0,
        1.0,
        R0=1.5,
        Z0=-0.5 + 0.5 / 8,
        jitter=0.2,
        jitter_dirs="z",
        periodic_R=False,
        periodic_Z=True,
        seed=100,
    )
    make_unstructured_grid(
        full,
        pol,
        ThisField(By=1.0, Byprime=-0.1, xcentre=2.0),
        ny=64,
        Ly=2.0 * np.pi,
        k2=True,
        dirichlet_walls=False,
    )
    size = 0
    with netCDF4.Dataset(full) as src, netCDF4.Dataset(stripped, "w") as dst:
        dst.setncatts({a: src.getncattr(a) for a in src.ncattrs()})
        for name, dim in src.dimensions.items():
            dst.createDimension(name, None if dim.isunlimited() else len(dim))
        for name, var in src.variables.items():
            if is_matrix(name):
                size += var.size * var.dtype.itemsize
                continue
            out = dst.createVariable(name, var.datatype, var.dimensions)
            out.setncatts({a: var.getncattr(a) for a in var.ncattrs()})
            out[...] = var[...]
    return size


def run(grid, path, *args):
    """Run on NPROC ranks. Returns {stage: [resident memory in bytes of
    each rank]}"""
    pathlib.Path(path).mkdir(exist_ok=True)
    shutil.copy("data/BOUT.inp", path)
    status, out = launch_safe(
        f"./test_grid_memory_unstructured -d {path} NXPE={NPROC} "
        f"mesh:file={grid} {' '.join(args)}",
        nproc=NPROC,
        pipe=True,
    )
    pathlib.Path(path, "run.log").write_text(out)
    assert status == 0, out
    memory = {}
    for rank in range(NPROC):
        lines = pathlib.Path(path, f"mem.{rank}.txt").read_text().split("\n")
        for line in lines:
            if line:
                stage, rss_kb, *_ = line.split()
                memory.setdefault(stage, []).append(1024 * int(rss_kb))
    return memory


@pytest.mark.skipif(
    not pathlib.Path("/proc/self/status").exists(), reason="needs /proc (Linux)"
)
def test_grid_memory_unstructured():
    size = make_grids("grid_full.fci.nc", "grid_stripped.fci.nc")
    build_and_log("Memory use of the grid arrays")

    full = run("grid_full.fci.nc", "data_full")
    if "trim" not in full:
        pytest.skip("needs glibc (malloc_trim)")
    stripped = run("grid_stripped.fci.nc", "data_stripped", "operators=false")

    MiB = 1024.0**2
    print(f"size of the dagp_us_* and k2_* arrays: S = {size / MiB:.1f} MiB")
    failures = []
    for rank in range(NPROC):
        extra_init = full["init"][rank] - stripped["init"][rank]
        held = full["dagp"][rank] - full["trim"][rank]
        growth = full["dagp"][rank] - full["parallel"][rank]
        print(
            f"rank {rank}: after init, with the arrays - without: "
            f"{extra_init / MiB:.1f} MiB = {extra_init / size:.2f} S (limit "
            f"{INIT_LIMIT}); returned by cleanup and malloc_trim after the operators: "
            f"{held / MiB:.1f} MiB = {held / size:.2f} S (limit {HELD_LIMIT}); "
            f"growth by the operators: {growth / MiB:.1f} MiB = {growth / size:.2f} S"
        )
        if extra_init >= INIT_LIMIT * size:
            failures.append(f"rank {rank}: the arrays are read at start-up")
        if held >= HELD_LIMIT * size:
            failures.append(f"rank {rank}: the operators read all the arrays")
    assert not failures, failures
