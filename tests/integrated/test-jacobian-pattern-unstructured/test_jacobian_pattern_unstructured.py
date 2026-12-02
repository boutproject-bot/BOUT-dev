# Jacobian colouring on an unstructured mesh. The pattern couples each cell to
# the cells that the operators stored in the grid file couple: the parallel
# maps over solver:stencil:parallel_hops steps along the magnetic field, and
# the perpendicular operator.
#
# The model (test_jacobian_pattern_unstructured.cxx) couples cells along the
# field through the support-operator conduction, whose divergence is the
# transpose of its gradient: cells up to two interpolation stencils apart. Its
# finite-difference Jacobian, computed with the colouring of the pattern,
# must therefore be the same with 2 steps as with 6 (which reach every plane
# of this grid), and must differ with 1 step, where couplings are missing.
# The perpendicular operator couples most of the cells that the second step
# adds, so that difference is small (1.7e-5 of the largest entry), but it is
# far above round-off; with 2 steps the Jacobian is the same to the last bit.
#
# Split in y over two processors, the pattern must also hold the couplings
# to cells on the other processor: the Jacobian, with its rows and columns in
# the order of the cells and variables, must be the same as on one.
#
# The same on a grid with Dirichlet walls. Its wall nodes lie inside the x
# range and are unknowns of the solver, which holds them constant, so the
# pattern must cover them too.

import shutil
from pathlib import Path

import netCDF4
import numpy as np
from boututils.run_wrapper import build_and_log, launch_safe
from read_jacobian import load_jacobian, load_petsc_matrix
from zoidberg.field import Slab
from zoidberg.unstructured import UnstructuredPoloidalGrid, make_unstructured_grid


def make_grid(filename, dirichlet_walls):
    # Tilted field: the field lines cross the irregular plane meshes, so the
    # parallel maps interpolate
    pol = UnstructuredPoloidalGrid.slab(
        8, 8, 1.0, 1.0, R0=1.5, jitter=0.2, jitter_dirs="z", periodic_Z=True, seed=11
    )
    make_unstructured_grid(
        filename,
        pol,
        Slab(By=1.0, Bz=0.3, Bzprime=0.0),
        ny=8,
        Ly=10.0,
        k2=False,
        dirichlet_walls=dirichlet_walls,
    )


# The Dirichlet walls need their own boundary condition
OPTIONS = {
    "grid": "",
    "walls": " ".join(
        f"'{name}:bndry_{side}=dirichlet_node({value})'"
        for name, side, value in (
            ("n", "xin", 1.2),
            ("n", "xout", 0.9),
            ("T", "xin", 1.8),
            ("T", "xout", 2.3),
        )
    ),
}


def run(grid, hops, nproc=1, split="", tag="", options=""):
    """Runs the model and returns its directory and the file of the first
    Jacobian, at the initial state"""
    path = Path(f"data_{grid}_hops{hops}_np{nproc}{tag}")
    shutil.rmtree(path, ignore_errors=True)
    path.mkdir()
    shutil.copy("data/BOUT.inp", path / "BOUT.inp")
    status, out = launch_safe(
        f"./test_jacobian_pattern_unstructured -d {path} {split} mesh:file={grid}.fci.nc "
        f"{OPTIONS[grid]} {options} "
        f"solver:stencil:parallel_hops={hops} solver:save_jacobian_index_base=true",
        nproc=nproc,
        pipe=True,
    )
    (path / "run.log").write_text(out)
    assert status == 0, out
    return path, min(path.glob("jacobian_*.dat"))


def jacobian(grid, hops, nproc=1, split=""):
    path, first = run(grid, hops, nproc, split)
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


def test_jacobian_pattern_unstructured():
    make_grid("grid.fci.nc", dirichlet_walls=False)
    make_grid("walls.fci.nc", dirichlet_walls=True)
    build_and_log("Jacobian pattern on an unstructured mesh")

    for grid in ("grid", "walls"):
        reference = jacobian(grid, 6)
        scale = np.max(np.abs(reference))
        two_steps = np.max(np.abs(jacobian(grid, 2) - reference)) / scale
        one_step = np.max(np.abs(jacobian(grid, 1) - reference)) / scale
        split = jacobian(grid, 2, 2, "NYPE=2")
        two_procs = np.max(np.abs(split - reference)) / scale
        print(
            f"{grid}: largest difference to 6 steps: {two_steps:.1e} (2 steps), "
            f"{one_step:.1e} (1), {two_procs:.1e} (2 steps on 2 processors)"
        )
        assert two_steps < 1e-12
        assert one_step > 1e-6
        # Split over processors, the right-hand side differs at round-off (sums
        # in another order), which the finite differences magnify (measured
        # 2e-11 and 2e-10 of the largest entry); a missing coupling would remove whole
        # entries
        assert np.array_equal(split != 0, reference != 0)
        assert two_procs < 1e-8


# solver:stencil:weight_fraction keeps only the entries of each stored
# operator that are at least that fraction of the largest in their row. The
# coupled cells are read from the nonzero structure of the saved Jacobian and
# compared with the interpolation weights in the grid file.


def coupled_cells(grid, options, tag, nproc=1, split=""):
    """The set of (cell, coupled cell) of the pattern, in the cell numbers of
    the grid file"""
    path, first = run(grid, 1, nproc, split, tag, options)
    ((nrows, _), (indptr, indices, _)), dofs, _ = load_jacobian(
        path, first, matrix_format="sparse"
    )
    with netCDF4.Dataset(f"{grid}.fci.nc") as data:
        cell_number = np.asarray(data["cell_number"][:])[:, :, 0].astype(int)
    cell = np.array([cell_number[d["x"], d["y"]] for d in dofs])
    name = np.array([d["name"] for d in dofs])
    rows = np.repeat(np.arange(nrows), np.diff(indptr))
    pairs = {}
    for variables in (("n", "n"), ("n", "T"), ("T", "n"), ("T", "T")):
        select = (name[rows] == variables[0]) & (name[indices] == variables[1])
        pairs[variables] = set(zip(cell[rows[select]], cell[indices[select]]))
    # Every variable of a cell is coupled to every variable of the coupled cells
    assert all(p == pairs["n", "n"] for p in pairs.values())
    return pairs["n", "n"]


def interpolation_couplings(grid, fraction):
    """From the grid file: for each cell the cells in the interpolation
    stencils at the two ends of its field line (all), and those whose weight
    is at least `fraction` of the largest of the stencil (kept), both ways
    round"""
    with netCDF4.Dataset(f"{grid}.fci.nc") as data:
        read = lambda name: np.asarray(data[name][:])
        cell_number = read("cell_number")[:, :, 0].astype(int)
        everything, kept = set(), set()
        for direction in ("forward", "backward"):
            rows = read(f"{direction}_rows").astype(int)
            columns = read(f"{direction}_columns").astype(int)
            weights = np.abs(read(f"{direction}_weights"))
            leg = read(f"{direction}_leg_interior_number")[:, :, 0].astype(int)
            assert np.all(read(f"{direction}_leg_boundary_number") < 0)
            for cell, row in zip(cell_number[leg >= 0], leg[leg >= 0]):
                entries = slice(rows[row], rows[row + 1])
                largest = weights[entries].max()
                for column, weight in zip(columns[entries], weights[entries]):
                    everything.update(((cell, column), (column, cell)))
                    if weight >= fraction * largest:
                        kept.update(((cell, column), (column, cell)))
    return everything, kept


def test_jacobian_pattern_weight_fraction():
    make_grid("grid.fci.nc", dirichlet_walls=False)
    make_grid("walls.fci.nc", dirichlet_walls=True)
    build_and_log("Jacobian pattern with solver:stencil:weight_fraction")

    fraction = 0.3
    everything = coupled_cells("grid", "", "_all")
    parallel = coupled_cells(
        "grid", f"solver:stencil:weight_fraction_parallel={fraction}", "_parallel"
    )
    filtered = coupled_cells(
        "grid", f"solver:stencil:weight_fraction={fraction}", "_filtered"
    )
    cells = {i for i, _ in everything}
    print(
        f"coupled cells per cell: {len(everything) / len(cells):.1f} (all), "
        f"{len(parallel) / len(cells):.1f} (interpolation filtered), "
        f"{len(filtered) / len(cells):.1f} (all operators filtered)"
    )
    # The filters only take away, and both take something away
    assert filtered < parallel < everything
    # Every cell stays coupled to itself
    assert all((i, i) in filtered for i in cells)

    stencils, large = interpolation_couplings("grid", fraction)
    # The large interpolation weights are kept, with either filter
    assert large <= parallel
    assert large <= filtered
    # With the interpolation alone filtered, everything that is taken away is
    # exactly the couplings of the interpolation stencils with a small weight
    # (the perpendicular operator couples cells of one plane, the stencils
    # cells of neighbouring planes)
    removed = everything - parallel
    assert removed == stencils - large
    print(
        f"interpolation: {len(stencils)} couplings, {len(large)} with weight >= "
        f"{fraction} of the largest; {len(removed)} removed from the pattern"
    )

    # The same cells on two processors
    split = coupled_cells(
        "grid", f"solver:stencil:weight_fraction={fraction}", "_filtered", 2, "NYPE=2"
    )
    assert split == filtered

    # With wall nodes inside the x range: runs, and takes entries away
    walls = coupled_cells("walls", "", "_all")
    walls_filtered = coupled_cells(
        "walls", f"solver:stencil:weight_fraction={fraction}", "_filtered"
    )
    assert walls_filtered < walls
    assert all((i, i) in walls_filtered for i, _ in walls)
