# Jacobian colouring on a field-aligned mesh stored as a list of cells
# (paralleltransform type = shiftedmap). Index neighbours mean nothing on
# such a mesh, so the pattern couples each cell to the cells its maps give:
# its neighbours along the magnetic field and across the flux surfaces, over
# solver:stencil:parallel_hops steps.
#
# The model (test_jacobian_pattern_shiftedmap.cxx) reaches two cells along
# the field (advection with limited face values) and one across it. Its
# finite-difference Jacobian, computed with the colouring of the pattern,
# must therefore be the same with 2 steps as with 4, and must differ with 1
# step, where couplings are missing. Split over two processors it must be
# the same as on one, with its rows and columns in the order of the cells.
#
# The grid is the single null of test-shiftedmap (x guard cells, a metric
# that varies in x and y) with one z point, recast with radial neighbours:
# its boundary cells are unknowns of the solver, which holds them constant.

import inspect
import shutil
from pathlib import Path

import numpy as np
import pytest
from boututils.run_wrapper import build_and_log, launch_safe
from netCDF4 import Dataset
from read_jacobian import load_jacobian, load_petsc_matrix
from shiftedmap_grids import (
    IXSEPS1,
    JYSEPS1_1,
    JYSEPS2_2,
    R_MXG,
    R_NX,
    SN_NY,
    radial_grid,
)


def make_grid(shiftedmap):
    topology = {"ixseps1": R_MXG + IXSEPS1, "ixseps2": R_NX, "jyseps1_1": JYSEPS1_1}
    topology |= {"jyseps2_1": SN_NY // 2, "jyseps1_2": SN_NY // 2}
    topology |= {"jyseps2_2": JYSEPS2_2, "ny_inner": SN_NY // 2}
    radial_grid("single_null_nz.nc", SN_NY, topology, np.zeros(R_NX))
    # One z point: the first of each field
    with Dataset("single_null_nz.nc") as src, Dataset("single_null.nc", "w") as dst:
        for name, dim in src.dimensions.items():
            dst.createDimension(name, 1 if name == "z" else len(dim))
        for name, var in src.variables.items():
            values = var[...]
            if "z" in var.dimensions:
                values = values[..., :1]
            dst.createVariable(name, var.dtype, var.dimensions)[...] = (
                1 if name == "nz" else values
            )
    shiftedmap.recast(
        "single_null.nc", "single_null_map.nc", mxg=R_MXG, seed=5, myg=2, radial=True
    )


def jacobian(hops, nproc=1):
    path = Path(f"data_hops{hops}_np{nproc}")
    shutil.rmtree(path, ignore_errors=True)
    path.mkdir()
    shutil.copy("data/BOUT.inp", path / "BOUT.inp")
    status, out = launch_safe(
        f"./test_jacobian_pattern_shiftedmap -d {path} NXPE={nproc} "
        f"solver:stencil:parallel_hops={hops} solver:save_jacobian_index_base=true",
        nproc=nproc,
        pipe=True,
    )
    (path / "run.log").write_text(out)
    assert status == 0, out
    # The first Jacobian, at the initial state
    first = min(path.glob("jacobian_*.dat"))
    (nrows, _), (indptr, _, _) = load_petsc_matrix(first, "sparse")
    print(
        f"{hops} steps, {nproc} processor(s): "
        f"{indptr[-1] / nrows:.0f} pattern entries per row"
    )
    # Rows and columns in the order of the cells and variables, which does not
    # depend on how the mesh is split between processors
    matrix, _, labels = load_jacobian(path, first)
    order = np.argsort(labels)
    return matrix[np.ix_(order, order)]


def test_jacobian_pattern_shiftedmap():
    shiftedmap = pytest.importorskip("zoidberg.shiftedmap")
    if "radial" not in inspect.signature(shiftedmap.recast).parameters:
        pytest.skip("zoidberg.shiftedmap.recast has no radial neighbours")
    make_grid(shiftedmap)
    build_and_log("Jacobian pattern on a list of cells")

    reference = jacobian(4)
    scale = np.max(np.abs(reference))
    two_steps = np.max(np.abs(jacobian(2) - reference)) / scale
    one_step = np.max(np.abs(jacobian(1) - reference)) / scale
    split = jacobian(2, 2)
    two_procs = np.max(np.abs(split - reference)) / scale
    print(
        f"largest difference to 4 steps: {two_steps:.1e} (2 steps), "
        f"{one_step:.1e} (1), {two_procs:.1e} (2 steps on 2 processors)"
    )
    assert two_steps < 1e-12
    assert one_step > 1e-6
    # Split over processors, the right-hand side differs at round-off, which
    # the finite differences magnify; a missing coupling would remove whole
    # entries
    assert np.array_equal(split != 0, reference != 0)
    assert two_procs < 1e-8
