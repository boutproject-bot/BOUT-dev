# K2 parallel conduction (conduction_method = PetscOperatorK2) with a
# variable coefficient on a gmsh grid with centroid unknowns and walls:
#
# * grid: zoidberg gmsh_planes, a perturbed ellipse that changes from plane
#   to plane, Dirichlet wall nodes (dirichlet_walls=True), centroid unknowns
#   (the default of gmsh_planes), so zoidberg writes the K2 matrices by
#   default (k2="auto"). Open field lines (walls_y=True) in a tilted,
#   sheared slab field: field lines end on the y walls and on the side wall,
#   so there are boundary legs on both;
# * kappa: a smooth function of R, Z and y with max/min >= 2 on the grid.
#
# Checks, with tolerances fixed before the first run:
#
# 1. Conservation with the wall flux (Dirichlet values T_wall on the
#    parallel walls, bndry_flux = true): the integral of the divergence over
#    the evolving cells and the Dirichlet wall nodes, sum dV Div(K Grad T),
#    equals the flux through the parallel walls, computed from the leg
#    fluxes q = Interp(K) Grad(T) of the boundary legs alone with the
#    support-operator half-divergences (no K2 matrix involved):
#    |I - F| <= 1e-10 * sum dV |Div|. The reference uses the same leg
#    fluxes (Interp_plus/minus, Grad_plus/minus) as the operator, so an
#    error in those cancels: this is a consistency check of the K2 matrices
#    (their boundary columns and the interior-leg cancellation, including
#    the deposits into the wall nodes) against the support operator, not an
#    independent check of the leg fluxes. Check 2 is the independent part.
#    With bndry_flux = false the integral vanishes to the same tolerance.
#    The K2 loader checks the dV-weighted column sums of the interior legs
#    (same tolerance); this end-to-end check adds the bndry_flux = false
#    masking of the production entry point (Div_par_K_Grad_par_mod) and the
#    output of the divergence in the wall-node cells.
# 2. Dissipation: with T = 0 on all walls, the energy E = sum dV T^2 of
#    dT/dt = Div(K Grad T) (evolving cells) must not grow for any T:
#    dE/dt = 2 T^T W L T, W = diag(dV), so every eigenvalue of
#    W^-1/2 (W L + L^T W)/2 W^-1/2 must be <= 1e-10 times its spectral
#    radius. L is assembled column by column from the operator (dense,
#    written by the test program). K2 has no discrete energy estimate, so
#    this is a numerical check on this grid only. Measured (2026-11-29):
#    max eigenvalue / spectral radius = -2.1e-2; the wall-flux identity
#    holds to round-off, and leaving out the Dirichlet wall nodes (which
#    receive part of the interior flux) would miss about 1.4e-2 of it.
# 3. The results on 2 ranks (split in y) are those on 1 rank: integrals and
#    the spectrum of check 2 to 1e-10 relative.
#
# Negative controls (1 rank): copies of the grid with broken K2 matrices
# that still pass the conservation check of the K2 loader (interior
# columns):
#  - "flip": every K2 weight negated: checks 1 (wall flux) and 2 must fail;
#  - "bweight": the forward boundary-leg columns scaled by 1.1: check 1
#    must fail.
# The test fails if a control is not detected.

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

# Tolerances (fixed before the first run)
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
        f"matrix_file={matrix}",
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
    mxg = int(collect("MXG", path=path, info=False))
    dV = get("dV", path)
    cells = get("cell_number", path)
    nx = dV.shape[0]
    evolving = np.zeros(dV.shape, dtype=bool)
    evolving[mxg : nx - mxg] = True
    # Dirichlet wall nodes: the x guard cells, each cell once (guard cells
    # without a wall node repeat a node: cell number already counted)
    wall = np.zeros(dV.shape, dtype=bool)
    for y in range(dV.shape[1]):
        for z in range(dV.shape[2]):
            seen = set(cells[mxg : nx - mxg, y, z].round().astype(int))
            for x in list(range(nx - mxg, nx)) + list(range(mxg)):
                c = int(round(cells[x, y, z]))
                if c >= 0 and c not in seen:
                    seen.add(c)
                    wall[x, y, z] = True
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
    mxg = int(collect("MXG", path=path, info=False))
    k_ev = kappa[mxg:-mxg]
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
