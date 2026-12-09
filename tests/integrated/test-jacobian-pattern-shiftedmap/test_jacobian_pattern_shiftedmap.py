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
#
# On cells given by a list of faces with the stencils of the correction for
# skewed faces (the grid of test_shiftedmap_faces), the perpendicular
# diffusion also reaches the cells around the ends of each face, which can be
# many steps away along the maps (as around an X-point). The pattern couples
# each cell to them too: 2 steps give the Jacobian of 8 steps. The pattern
# must stay structurally symmetric, as the colouring needs (a cell need not
# be in the stencils of the cells of its own stencils).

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
    write_faces,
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


def jacobian(hops, nproc=1, options="", label=""):
    path = Path(f"data_{label}hops{hops}_np{nproc}")
    shutil.rmtree(path, ignore_errors=True)
    path.mkdir()
    shutil.copy("data/BOUT.inp", path / "BOUT.inp")
    status, out = launch_safe(
        f"./test_jacobian_pattern_shiftedmap -d {path} NXPE={nproc} "
        f"solver:stencil:parallel_hops={hops} solver:save_jacobian_index_base=true "
        + options,
        nproc=nproc,
        pipe=True,
    )
    (path / "run.log").write_text(out)
    assert status == 0, out
    # The first Jacobian, at the initial state
    first = min(path.glob("jacobian_*.dat"))
    (nrows, _), (indptr, indices, _) = load_petsc_matrix(first, "sparse")
    # The colouring needs a structurally symmetric pattern
    pattern = np.zeros((nrows, nrows), dtype=bool)
    for row in range(nrows):
        pattern[row, indices[indptr[row] : indptr[row + 1]]] = True
    assert np.array_equal(pattern, pattern.T), "the pattern is not symmetric"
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


def far_stencil_cells(flat, ncolumns, steps=2):
    """Number of cells of the skew stencils that are more than `steps` steps
    away from their cell along the maps (pmap_*, xmap_inner/outer)"""
    ncells = 2 * ncolumns

    def cell(prefix):
        x = flat[f"{prefix}_x"].astype(int)
        return np.where((x >= 0) & (x < ncolumns), 2 * x + flat[f"{prefix}_y"], -1)

    maps = ("pmap_forward", "pmap_backward", "xmap_inner", "xmap_outer")
    neighbours = [cell(prefix) for prefix in maps]
    near = np.eye(ncells, dtype=bool)
    step = near.copy()
    for nb in neighbours:
        has = nb >= 0
        step[np.arange(ncells)[has], nb[has].astype(int)] = True
    for _ in range(steps):
        near = (near.astype(int) @ step.astype(int)) > 0
    far = 0
    for side in ("inner", "outer", "forward", "backward"):
        k = 0
        while f"xmap_{side}_skew_{k}_x" in flat:
            other = cell(f"xmap_{side}_skew_{k}")
            has = other >= 0
            far += np.sum(~near[np.arange(ncells)[has], other[has].astype(int)])
            k += 1
    return far


def test_jacobian_pattern_shiftedmap_skew():
    shiftedmap = pytest.importorskip("zoidberg.shiftedmap")
    if not hasattr(shiftedmap, "recast_faces"):
        pytest.skip("zoidberg.shiftedmap has no recast_faces")
    write_faces("faces.nc", skew=True)
    cells = shiftedmap.recast_faces("faces.nc", "faces_map.nc")["cells"]
    ncolumns = len(cells) // 2
    rng = np.random.default_rng(3)
    with Dataset("faces_map.nc", "a") as d:
        flat = {
            var: np.asarray(d[var][...]).reshape(len(cells))
            for var in d.variables
            if d[var].ndim == 2
        }
        d.createDimension("z", 1)
        d.createVariable("nz", "i4")[...] = 1
        for var in ("a_test", "g_test"):
            d.createVariable(var, "f8", ("x", "y", "z"))[...] = 0.5 + rng.random(
                (ncolumns, 2, 1)
            )
    # Without the stencils the pattern of 2 steps would miss these cells
    far = far_stencil_cells(flat, ncolumns)
    print(f"{far} cells of the stencils are more than 2 steps away along the maps")
    assert far > 0
    build_and_log("Jacobian pattern on a list of cells")

    # (the faces grid has no SOL boundary for T:bndry_sol)
    grid = "mesh:file=faces_map.nc input:error_on_unused_options=false"
    reference = jacobian(8, options=grid, label="skew_")
    scale = np.max(np.abs(reference))
    two_steps = np.max(np.abs(jacobian(2, options=grid, label="skew_") - reference))
    split = jacobian(2, 2, options=grid, label="skew_")
    two_procs = np.max(np.abs(split - reference)) / scale
    print(
        f"skewed faces, largest difference to 8 steps: {two_steps / scale:.1e} "
        f"(2 steps), {two_procs:.1e} (2 steps on 2 processors)"
    )
    assert two_steps / scale < 1e-12
    assert np.array_equal(split != 0, reference != 0)
    assert two_procs < 1e-8
