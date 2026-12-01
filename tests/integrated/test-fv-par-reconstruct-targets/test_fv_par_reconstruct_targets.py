# The parallel advection operators FV::Div_par_mod and FV::Div_par_fvv with
# reconstruct = true on FCI meshes, on field lines that end on targets.
#
# Straight field lines between two walls, on two meshes with the same cells:
# a field-aligned structured mesh (identity parallel transform), and an
# unstructured FCI grid whose parallel maps connect each node to the same
# node of the next plane. The fields vary along the field lines and from one
# field line to the next, the velocity changes sign, and the values one cell
# beyond the targets are given (the y guard cells of the structured mesh,
# the parallel slices of the FCI mesh).
#
# With reconstruct = true the FCI operators must give the results of the
# field-aligned operators in every cell, including the cells next to the
# targets, with the flux at the targets fixed (fixflux = true) and free.
# This pins the fluxes at parallel boundaries: the reconstructed value of
# the last cell and the boundary value, as on field-aligned meshes.
#
# Without reconstruct the results must differ, in the cells next to the
# targets too, which shows that the comparison can fail.

import pathlib

import numpy as np
from boutdata.collect import collect
from boututils.run_wrapper import build_and_log, launch
from netCDF4 import Dataset
from zoidberg.field import Slab
from zoidberg.unstructured import UnstructuredPoloidalGrid, make_unstructured_grid

NR, NZ, NY = 6, 8, 12
LX, LY = 1.0, 3.0
R0 = 1.5
DS = 2 * np.pi / NY  # One cell along the field line, in the y of the inputs
GRID = "targets.fci.nc"
RESULTS = ("mod_fixflux", "mod", "fvv_fixflux", "fvv")
REL_TOL = 1e-12  # fixed before the first run
DIFFERENT = 1e-3  # without reconstruct


def profiles(s):
    """Expressions along the field line coordinate s on the field line r"""
    return {
        "f": f"(1 + 0.5 * r) * (1.5 + sin(1.3 * {s} + r) + 0.4 * cos(3 * {s}))",
        "v": f"(r - 0.4) * (0.5 + {s} / 3) + 0.3 * sin(2 * {s})",
        "wave_speed": f"1 + 0.3 * cos({s}) + 0.2 * r",
    }


def write_input(path, r, mesh):
    lines = ["# Written by test_fv_par_reconstruct_targets.py", "", f"r = {r}"]
    for suffix, s in (("", "y"), ("_up", f"(y + {DS!r})"), ("_down", f"(y - {DS!r})")):
        for name, expression in profiles(s).items():
            lines.append(f"{name}{suffix} = {expression}")
    pathlib.Path(path).mkdir(exist_ok=True)
    pathlib.Path(path, "BOUT.inp").write_text("\n".join(lines + [""] + mesh + [""]))


STRUCTURED = [
    "MXG = 1",
    "MYG = 2",
    "",
    "[mesh]",
    f"nx = {NR + 2}",
    f"ny = {NY}",
    "nz = 1",
    f"dx = {LX / NR!r}",
    f"dy = {LY / NY!r}",
    "dz = 1",
    "J = 1",
    "g22 = 1",
    "Bxy = 1",
    "ixseps1 = 0  # Field lines end on targets",
    "ixseps2 = 0",
    "",
    "[mesh:paralleltransform]",
    "type = identity",
]
UNSTRUCTURED = [
    "[mesh]",
    f"file = {GRID}",
    "",
    "[mesh:paralleltransform]",
    "type = fci",
    "",
    "[mesh:paralleltransform:xzinterpolation]",
    "type = precomputed",
    "",
    "[input:grid_variables]",
    "R = field3d",
]


def make_grid():
    # Nodes on a lattice: NZ field lines at each of NR radial positions
    pol = UnstructuredPoloidalGrid.slab(
        NR,
        NZ,
        LX,
        1.0,
        R0=R0,
        jitter=0.0,
        periodic_R=False,
        periodic_Z=True,
        relax=False,
    )
    make_unstructured_grid(
        GRID,
        pol,
        Slab(By=1.0, Bz=0.0, Bzprime=0.0),
        ny=NY,
        Ly=LY,
        walls_y=True,
        dirichlet_walls=False,
        k2=False,
    )


def run(path, nproc=1, options=""):
    status, out = launch(
        f"./test_fv_par_reconstruct_targets -d {path} {options}", nproc=nproc, pipe=True
    )
    pathlib.Path(path, "run.log").write_text(out)
    assert status == 0, out


def structured(path):
    """Results as (field line, cell along the field line)"""
    return {
        name: np.asarray(collect(name, path=path, info=False, xguards=False))[..., 0]
        for name in ("f", "v", *RESULTS)
    }


def unstructured(path):
    """Results as (field line, cell along the field line). Every node of a
    field line's radial position must have the same value"""
    with Dataset(GRID) as g:
        evolving = np.asarray(g["cell_number"][:, 0, 0]) >= 0
        R = np.asarray(g["R"][:, 0, 0])[evolving]
    line = np.rint((R - R0) / (LX / NR) - 0.5).astype(int)
    assert sorted(set(line)) == list(range(NR)), line
    out = {}
    for name in ("f", "v", *RESULTS):
        values = np.asarray(collect(name, path=path, info=False, xguards=True))
        values = values[evolving, :, 0]
        out[name] = np.array([values[line == i].mean(axis=0) for i in range(NR)])
        spread = max(np.ptp(values[line == i], axis=0).max() for i in range(NR))
        assert spread <= REL_TOL * np.max(abs(values)), (name, spread)
    return out


def difference(a, b, cells=slice(None)):
    return np.max(abs(a[:, cells] - b[:, cells])) / np.max(abs(a))


def test_fv_par_reconstruct_targets():
    build_and_log("Reconstructed parallel advection at targets (FCI)")
    make_grid()

    write_input("structured", "x", STRUCTURED)
    run("structured")
    reference = structured("structured")

    r = f"(gridvar:R - {R0}) / {LX}"
    data = {}
    for name, nproc, options in (
        ("reconstruct", 1, ""),
        ("reconstruct_np2", 2, "NYPE=2"),
        ("mid_point", 1, "reconstruct=false"),
    ):
        write_input(name, r, UNSTRUCTURED)
        run(name, nproc, options)
        data[name] = unstructured(name)

    # Cells next to the targets
    ends = [0, NY - 1]
    failures = []

    # 0. The test is not trivial: the velocity at the targets points into
    # the domain on some field lines and out of it on others
    v = reference["v"]
    for end in ends:
        assert v[:, end].min() < 0 < v[:, end].max(), v[:, end]

    # 1. The same fields on both meshes
    for name in ("f", "v"):
        for case, values in data.items():
            diff = difference(reference[name], values[name])
            print(f"{name} {case}: {diff:.1e}")
            if diff > 1e-13:
                failures.append(
                    f"{name} differs on the two meshes ({case}): {diff:.1e}"
                )

    for name in RESULTS:
        # 2. With reconstruct the results are those of the field-aligned
        # operators, also next to the targets and on two processors
        for case in ("reconstruct", "reconstruct_np2"):
            diff = difference(reference[name], data[case][name])
            at_targets = difference(reference[name], data[case][name], ends)
            print(f"{name} {case}: {diff:.1e} (next to the targets {at_targets:.1e})")
            if diff > REL_TOL:
                failures.append(f"{name} {case}: {diff:.1e}")
        # 3. Without reconstruct they are not
        diff = difference(reference[name], data["mid_point"][name])
        at_targets = difference(reference[name], data["mid_point"][name], ends)
        print(f"{name} mid_point: {diff:.1e} (next to the targets {at_targets:.1e})")
        if diff < DIFFERENT or at_targets < DIFFERENT:
            failures.append(f"{name} without reconstruct agrees: {diff:.1e}")

    assert not failures, failures
