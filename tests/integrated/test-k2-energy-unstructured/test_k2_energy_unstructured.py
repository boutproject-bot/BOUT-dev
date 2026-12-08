# K2 parallel conduction (conduction_method = PetscOperatorK2) with a
# variable coefficient (max/min >= 2) on a gmsh grid (zoidberg gmsh_planes)
# with centroid unknowns, Dirichlet wall nodes and open field lines, so that
# there are boundary legs on the y walls and on the side wall. Checks:
#
# 1. Conservation: with Dirichlet values on the parallel walls and
#    bndry_flux = true, sum dV Div(K Grad T) over the evolving cells and the
#    wall nodes equals the flux through the parallel walls, computed from
#    the boundary leg fluxes with the support-operator half-divergences
#    (consistency of the K2 matrices with the support operator); with
#    bndry_flux = false it vanishes.
# 2. Dissipation: with T = 0 on all walls, no eigenvalue of the symmetric
#    part of the dV-weighted operator (assembled column by column) is
#    positive (K2 has no discrete energy estimate, so this holds for this
#    grid only).
# 3. The results on 2 ranks (NYPE = 2) are those on 1 rank.
#
# Negative controls: K2 weights negated ("flip", checks 1 and 2 must fail)
# and the forward boundary-leg columns scaled by 1.1 ("bweight", check 1
# must fail).

import os
import pathlib
import shutil
import time

import numpy as np
from boutdata.collect import collect
from boututils.run_wrapper import build_and_log, launch_safe
from netCDF4 import Dataset
from zoidberg.field import Slab
from zoidberg.unstructured import gmsh_planes, make_unstructured_grid

GRID = "grid.fci.nc"
NY = 6
MESH_SIZE = 0.07

# Tolerances
CONSERVATION_TOL = 1e-10
DISSIPATION_TOL = 1e-10
RANKS_TOL = 1e-10
KAPPA_MIN_RATIO = 2.0


def make_grid(filename):
    """Perturbed ellipse, rotated a little from plane to plane"""
    th = np.linspace(0.0, 2.0 * np.pi, 120, endpoint=False)
    outers = [
        np.column_stack(
            (
                0.5 * np.cos(th) + 0.05 * np.cos(3 * th + 0.3 * j),
                0.4 * np.sin(th),
            )
        )
        for j in range(NY)
    ]
    planes = gmsh_planes(outers, mesh_size=MESH_SIZE, dirichlet_walls=True)
    field = Slab(By=1.0, Bz=0.05, xcentre=0.0, Bzprime=0.1)
    grid, data, stats = make_unstructured_grid(
        filename,
        planes,
        field,
        ny=NY,
        Ly=2.0,
        yperiodic=False,
        walls_y=True,
        dirichlet_walls=True,
    )
    assert all(p.centroid_dofs for p in planes)
    print(
        f"Grid: {stats['n_nodes']} nodes per plane, {grid.n_interior} evolving, "
        f"{NY} planes, boundary legs {stats['forward_hits']} forward, "
        f"{stats['backward_hits']} backward"
    )
    return grid


def broken_copy(filename, kind):
    out = f"grid_{kind}.fci.nc"
    shutil.copy(filename, out)
    with Dataset(out, "a") as ds:
        if kind == "flip":
            for d in ("forward", "backward"):
                ds[f"k2_{d}_weights"][:] = -ds[f"k2_{d}_weights"][:]
        elif kind == "bweight":
            legs = np.asarray(ds["forward_leg_boundary_number"][:]).round()
            boundary = np.unique(legs[legs >= 0]).astype(int)
            columns = np.asarray(ds["k2_forward_columns"][:])
            weights = np.asarray(ds["k2_forward_weights"][:])
            scale = np.where(np.isin(columns, boundary), 1.1, 1.0)
            assert np.any(scale != 1.0)
            ds["k2_forward_weights"][:] = weights * scale
        else:
            raise ValueError(kind)
    return out


def run(path, grid, nproc):
    pathlib.Path(path).mkdir(exist_ok=True)
    shutil.copy("data/BOUT.inp", path)
    matrix = os.path.join(path, "matrix.bin")
    start = time.time()
    status, out = launch_safe(
        f"./test_k2_energy_unstructured -d {path} mesh:file={grid} "
        f"matrix_file={matrix} NXPE=1",
        nproc=nproc,
        pipe=True,
    )
    pathlib.Path(path, "run.log").write_text(out)
    assert status == 0, out
    print(f"  {path}: {nproc} rank(s), {time.time() - start:.1f} s")
    return path


def get(name, path):
    return collect(name, path=path, xguards=True, yguards=False, info=False)


def check_conservation(path):
    """Returns (relative error with the wall flux, relative no-flux integral)"""
    dV = get("dV", path)
    kind = get("wall_node", path).round().astype(int)
    # Evolving cells and Dirichlet wall nodes (inside the x range); the x
    # guard cells are padding
    evolving = kind == 0
    wall = kind > 0
    cells_used = evolving | wall
    div = get("div_k2_bndry", path)
    div0 = get("div_k2_nobndry", path)
    flux = get("wall_flux_density", path)
    if not (np.all(np.isfinite(div[cells_used])) and np.all(np.isfinite(div0[cells_used]))):
        return np.inf, np.inf, 0, 0
    integral = np.sum(dV[cells_used] * div[cells_used])
    wall_flux = np.sum(dV[evolving] * flux[evolving])
    norm = np.sum(dV[cells_used] * np.abs(div[cells_used]))
    integral0 = np.sum(dV[cells_used] * div0[cells_used])
    norm0 = np.sum(dV[cells_used] * np.abs(div0[cells_used]))
    print(
        f"  integral {integral:.6e}, wall flux {wall_flux:.6e} "
        f"(dV-weighted L1 norm {norm:.3e}); no-flux integral {integral0:.3e} "
        f"(norm {norm0:.3e}); {int(wall.sum())} wall-node cells"
    )
    return abs(integral - wall_flux) / norm, abs(integral0) / norm0, integral, wall_flux


def spectrum(path):
    with open(os.path.join(path, "matrix.bin"), "rb") as f:
        n = int(np.fromfile(f, dtype=np.int64, count=1)[0])
        dV = np.fromfile(f, dtype=np.float64, count=n)
        A = np.fromfile(f, dtype=np.float64, count=n * n).reshape(n, n)
    WA = dV[:, None] * A
    S = 0.5 * (WA + WA.T)
    s = 1.0 / np.sqrt(dV)
    M = s[:, None] * S * s[None, :]
    return n, np.linalg.eigvalsh(M)


def checks(path, label):
    """Returns (dict of measured values, list of failed checks)"""
    failures = []
    kappa = get("kappa", path)
    k_ev = kappa[get("wall_node", path).round().astype(int) == 0]
    ratio = k_ev.max() / k_ev.min()
    rel, rel0, integral, wall_flux = check_conservation(path)
    n, eig = spectrum(path)
    rho = np.max(np.abs(eig))
    growth = eig.max() / rho
    print(f"{label}:")
    results = [
        (f"kappa max/min = {ratio:.2f} >= {KAPPA_MIN_RATIO}", ratio >= KAPPA_MIN_RATIO, "kappa"),
        (
            f"conservation with wall flux: |I - F| / sum dV|Div| = {rel:.2e} <= {CONSERVATION_TOL:.0e}",
            rel <= CONSERVATION_TOL,
            "wall flux",
        ),
        # Beyond the loader's column-sum check: the boundary-leg masking of
        # the production entry point and the wall-node output (see header)
        (
            f"conservation without wall flux: |I| / sum dV|Div| = {rel0:.2e} <= {CONSERVATION_TOL:.0e}",
            rel0 <= CONSERVATION_TOL,
            "no flux",
        ),
        (
            f"dissipation: max eigenvalue / spectral radius = {growth:.2e} <= {DISSIPATION_TOL:.0e} "
            f"(N = {n}, spectral radius {rho:.3e}, eigenvalues {eig.min():.3e} .. {eig.max():.3e})",
            growth <= DISSIPATION_TOL,
            "dissipation",
        ),
    ]
    for text, ok, name in results:
        print(f"  {text}\t... {'PASS' if ok else 'FAIL'}")
        if not ok:
            failures.append(name)
    return {"integral": integral, "wall_flux": wall_flux, "eig": eig}, failures


def test_k2_energy_unstructured():
    build_and_log("K2 energy test (unstructured, gmsh, walls)")
    start = time.time()
    make_grid(GRID)
    print(f"Grid generation {time.time() - start:.1f} s")

    failures = []
    serial, f1 = checks(run("data_np1", GRID, 1), "1 rank")
    failures += [f"1 rank: {f}" for f in f1]
    parallel, f2 = checks(run("data_np2", GRID, 2), "2 ranks")
    failures += [f"2 ranks: {f}" for f in f2]

    # Same results on 1 and 2 ranks
    for key in ("integral", "wall_flux"):
        a, b = serial[key], parallel[key]
        diff = abs(a - b) / max(abs(a), abs(b))
        ok = diff <= RANKS_TOL
        print(f"1 vs 2 ranks: {key} relative difference {diff:.1e}\t... {'PASS' if ok else 'FAIL'}")
        if not ok:
            failures.append(f"1 vs 2 ranks: {key}")
    ea, eb = serial["eig"], parallel["eig"]
    diff = np.max(np.abs(ea - eb)) / np.max(np.abs(ea)) if ea.shape == eb.shape else np.inf
    ok = diff <= RANKS_TOL
    print(f"1 vs 2 ranks: spectrum relative difference {diff:.1e}\t... {'PASS' if ok else 'FAIL'}")
    if not ok:
        failures.append("1 vs 2 ranks: spectrum")

    # Negative controls: the checks must detect broken K2 matrices
    for kind, expected in (("flip", {"wall flux", "dissipation"}), ("bweight", {"wall flux"})):
        _, found = checks(run(f"data_{kind}", broken_copy(GRID, kind), 1), f"control {kind}")
        detected = expected <= set(found)
        print(
            f"negative control {kind}: expected failures {sorted(expected)}, got {sorted(found)}"
            f"\t... {'PASS' if detected else 'FAIL'}"
        )
        if not detected:
            failures.append(f"negative control {kind} not detected")

    assert not failures, failures


if __name__ == "__main__":
    test_k2_energy_unstructured()
