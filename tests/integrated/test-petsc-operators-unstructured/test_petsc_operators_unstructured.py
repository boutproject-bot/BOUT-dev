# Support operators on an unstructured grid with parallel walls:
#
# * the cell volume is dy * dagp_us_volume (not J dy dagp_us_volume);
# * for f linear along a straight field (d f / d l = 1) and K = 1, the
#   divergence Div_par(K Grad_par f) vanishes everywhere with
#   bndry_flux = true (the full boundary flux enters and leaves), and with
#   bndry_flux = false it is -1/dl and +1/dl at the cells next to the upper
#   and lower walls (the flux through the walls is removed);
# * the assembled Div_par_Grad_par equals the bndry_flux = true result;
# * with a variable coefficient and bndry_flux = false, the integral of the
#   divergence in the physical volume dy * dagp_us_volume vanishes;
# * the boundary values give the same result when set through the
#   label-based Field3D::applyParallelBoundary (the labels FCI_forward and
#   FCI_backward each name two regions) and in expression form (evaluated at
#   the real boundary position on unstructured meshes).
#
# Run on 1 rank and on 2 ranks (split in y, so that the walls are on
# different ranks).
#
# communicate() does not exchange the y guard cells on unstructured meshes
# (the parallel slices come from the stored maps): none may change.
#
# K2 divergence (Div_par_K_Grad_par_k2, conduction_method = PetscOperatorK2;
# matrices k2_* written into the grid file by zoidberg):
#
# * on the straight-field grid the same checks as for the support operator,
#   plus Div_par_Grad_par_k2 and the Div_par_K_Grad_par_mod dispatch (also
#   with variable K and bndry_flux = false);
# * on a tilted-field grid (constant B_z: field lines cross the irregular
#   plane meshes, so the overlaps are not trivial), f linear along y, i.e.
#   along the field lines, gives an exactly zero divergence with
#   bndry_flux = true and -+ (dy/dl)/dl at the upper/lower walls with
#   bndry_flux = false (the support-operator divergence is not exact here);
# * conservation: with bndry_flux = false the dV integral vanishes, and with
#   bndry_flux = true it equals the boundary flux, which enters through the
#   boundary legs as in the support operator (same integral);
# * on a grid without the K2 matrices, both entry points throw an error that
#   names the missing matrices;
# * grids with broken K2 matrices stop with their own errors: an unsupported
#   k2_version, a perturbed weight (not conservative) and a column outside
#   the leg range; without K2 (k2 = false: the support operator and
#   Div_par_K_Grad_par_mod(PetscOperator) only) the same grids run, as the
#   K2 matrices are read only when a K2 operator is used;
# * the same for the other consistency checks of the grid data: a k2 rows array
#   of the wrong length, an inconsistent CSR matrix (rows[-1] != number of
#   entries), a dagp_us_facepoint_owner array of the wrong length and
#   dagp_us_{gradp,value,div}_ncols that do not match the grid; each run stops
#   with the message of its check (an unmodified grid creates the operator);
# * the same checks for every dagp_us_* matrix as for K2: a rows array of the
#   wrong length (one entry short; gradp, left, div, flowZ), an inconsistent
#   CSR matrix (rows[-1] != number of entries: value, right; rows not
#   non-decreasing: div) and a column index outside [0, ncols) (gradp,
#   div, flowR); the dagp cases run on 1 rank and on 2 ranks (NYPE = 2);
# * the ranks read only their own rows of these matrices, and the column range
#   is checked on those: a column outside the range in a row owned by one rank
#   only (the first and the last evolving cell, on the ranks of the two y
#   halves, NYPE = 2) makes both ranks stop with the same error, which names
#   the rank that found it (dagp: div, K2: forward); without the catch
#   options the run stops, without a hang;
# * the K2 results with the nodes split between 2 ranks (NXPE = 2) are those
#   on 1 rank, on the straight and on the tilted grid;
# * normalised metric (length_normalisation = L: g_ij / L^2, J / L^3, as
#   Hermes-3 does on FCI grids): the K2 weights in the grid file contain
#   1/dl of the unnormalised metric and must be converted to the mesh
#   lengths. The K2 checks hold with the normalised dl, and with variable K
#   and the Dirichlet wall values of f the K2 and support-operator results
#   are those without normalisation times L^2.
#
# If the generated grids have no K2 matrices (zoidberg without K2 support),
# the K2 checks on them are skipped with a message, and the test still
# passes; set BOUT_TEST_REQUIRE_K2=1 to make that a failure. For development,
# BOUT_TEST_K2_HOOK names a command that adds the matrices to a grid file,
# called as `$BOUT_TEST_K2_HOOK FILE FAMILY` with FAMILY "petsc_slab" or
# "petsc_slab_tilted".

import inspect
import os
import pathlib
import shlex
import shutil
import subprocess

import numpy as np
from boutdata.collect import collect
from boututils.run_wrapper import build_and_log, launch, launch_safe
from netCDF4 import Dataset
from zoidberg.field import Slab
from zoidberg.unstructured import (
    UnstructuredPoloidalGrid,
    build_grid_data,
    make_unstructured_grid,
)


def run(nproc, args, path=None):
    path = path or f"data_np{nproc}"
    pathlib.Path(path).mkdir(exist_ok=True)
    shutil.copy("data/BOUT.inp", path)
    status, out = launch_safe(
        f"./test_petsc_operators_unstructured -d {path} {args}", nproc=nproc, pipe=True
    )
    pathlib.Path(path, "run.log").write_text(out)
    assert status == 0, out
    return path


def check(path):
    def get(name):
        return collect(name, path=path, info=False, xguards=False, yguards=False)[
            ..., 0
        ]

    dV, dyV, dl = get("dV"), get("dy_volume"), get("dl")
    div_t, div_f, lap = get("div_bndry"), get("div_nobndry"), get("laplace_par")
    scale = 1.0 / dl.min()

    checks = {
        "dV = dy * dagp_us_volume": np.max(np.abs(dV - dyV)) / np.max(dyV),
        "bndry_flux = true: divergence zero": np.max(np.abs(div_t)) / scale,
        "Div_par_Grad_par = bndry_flux = true result": np.max(np.abs(lap - div_t))
        / scale,
        "Div_par_K_Grad_par_mod(PetscOperator) dispatches to the support operator": np.max(
            np.abs(get("so_div_mod") - div_t)
        )
        / scale,
        "bndry_flux = false: interior zero": np.max(np.abs(div_f[:, 1:-1])) / scale,
        "bndry_flux = false: -1/dl at the upper wall": np.max(
            np.abs(div_f[:, -1] + 1.0 / dl[:, -1])
        )
        / scale,
        "bndry_flux = false: +1/dl at the lower wall": np.max(
            np.abs(div_f[:, 0] - 1.0 / dl[:, 0])
        )
        / scale,
    }
    checks["boundary values by label (non-unique labels): divergence zero"] = (
        np.max(np.abs(get("div_bndry_label"))) / scale
    )
    checks["expression boundary values at the boundary point: divergence zero"] = (
        np.max(np.abs(get("div_bndry_expr"))) / scale
    )
    checks["grid variables in boundary expressions: points in the wrong plane"] = float(
        collect("gridvar_mismatch", path=path, info=False)
    )
    div_v = get("div_variable")
    checks["variable K: physical volume integral (bndry_flux = false)"] = abs(
        np.sum(dyV * div_v)
    ) / np.sum(np.abs(dyV * div_v))
    # The parallel slices come from the stored maps, so communicate() leaves
    # the y guard cells alone
    checks["y guard cells exchanged (count)"] = float(
        collect("y_guards_exchanged", path=path, info=False)
    )

    failures = []
    for name, value in checks.items():
        ok = value < 1e-10
        print(f"{path}: {name}: {value:.2e}\t... {'PASS' if ok else 'FAIL'}")
        if not ok:
            failures.append(name)
    return failures


def report(path, checks, tolerance=1e-10):
    failures = []
    for name, value in checks.items():
        ok = value < tolerance
        print(f"{path}: {name}: {value:.2e}\t... {'PASS' if ok else 'FAIL'}")
        if not ok:
            failures.append(name)
    return failures


def check_k2(path, tilted):
    """Checks of the K2 divergence (see the top of this file)"""

    def get(name):
        return collect(name, path=path, info=False, xguards=False, yguards=False)[
            ..., 0
        ]

    dyV, dl = get("dy_volume"), get("dl")
    scale = 1.0 / dl.min()
    div_t, div_f = get("k2_div_bndry"), get("k2_div_nobndry")
    # f changes by dy per plane: d f / d l = dy / dl along the field lines
    slope = (10.0 / 16) / dl
    checks = {
        "K2 bndry_flux = true: divergence zero": np.max(np.abs(div_t)) / scale,
        "K2 Div_par_Grad_par_k2 = bndry_flux = true result": np.max(
            np.abs(get("k2_laplace_par") - div_t)
        )
        / scale,
        "K2 Div_par_K_Grad_par_mod(PetscOperatorK2) = Div_par_K_Grad_par_k2": np.max(
            np.abs(get("k2_div_mod") - div_t)
        )
        / scale,
        "K2 bndry_flux = false: interior zero": np.max(np.abs(div_f[:, 1:-1])) / scale,
        "K2 bndry_flux = false: -slope/dl at the upper wall": np.max(
            np.abs(div_f[:, -1] + slope[:, -1] / dl[:, -1])
        )
        / scale,
        "K2 bndry_flux = false: +slope/dl at the lower wall": np.max(
            np.abs(div_f[:, 0] - slope[:, 0] / dl[:, 0])
        )
        / scale,
    }
    div_v = get("k2_div_variable")
    checks[
        "K2 Div_par_K_Grad_par_mod = Div_par_K_Grad_par_k2 (variable K, "
        "bndry_flux = false)"
    ] = np.max(np.abs(get("k2_div_mod_variable") - div_v)) / np.max(np.abs(div_v))
    checks["K2 variable K: physical volume integral (bndry_flux = false)"] = abs(
        np.sum(dyV * div_v)
    ) / np.sum(np.abs(dyV * div_v))
    k2_b, so_b = get("k2_div_variable_bndry"), get("so_div_variable_bndry")
    checks["K2 variable K: volume integral = boundary flux (bndry_flux = true)"] = abs(
        np.sum(dyV * k2_b) - np.sum(dyV * so_b)
    ) / np.sum(np.abs(dyV * k2_b))
    if tilted:
        so = np.max(np.abs(get("div_bndry"))) / scale
        print(f"{path}: (support operator on the tilted grid, not exact: {so:.2e})")
    return report(path, checks)


LENGTH_NORMALISATION = 1.25e-3


def check_normalised(grid, reference):
    """Normalised metric (lengths / L): the K2 checks, and the scaling of
    the variable-K results with Dirichlet wall values (L^2) against the
    unnormalised run in `reference`"""
    L = LENGTH_NORMALISATION
    path = run(
        2,
        f"NYPE=2 mesh:file={grid} length_normalisation={L}",
        f"data_normalised_{pathlib.Path(grid).name.split('.')[0]}",
    )
    failures = check_k2(path, False)

    def get(name, p):
        return collect(name, path=p, info=False, xguards=False, yguards=False)[..., 0]

    checks = {}
    for name in ("k2_div_variable_bndry", "so_div_variable_bndry", "k2_div_variable"):
        ref = get(name, reference)
        checks[f"normalised metric: {name} = unnormalised * L^2"] = np.max(
            np.abs(get(name, path) - ref * L**2)
        ) / np.max(np.abs(ref * L**2))
    return failures + report(path, checks)


def has_k2(filename):
    with Dataset(filename) as ds:
        return "k2_forward_weights" in ds.variables


def make_grid(filename, Bz, family):
    # zoidberg writes K2 by default only with centroid unknowns
    k2 = {"k2": True} if "k2" in inspect.signature(build_grid_data).parameters else {}
    pol = UnstructuredPoloidalGrid.slab(
        5, 4, 1.0, 1.0, R0=1.5, jitter=0.2, jitter_dirs="z", periodic_Z=True, seed=7
    )
    make_unstructured_grid(
        filename,
        pol,
        Slab(By=1.0, Bz=Bz, Bzprime=0.0),
        ny=16,
        Ly=10.0,
        walls_y=True,
        dirichlet_walls=False,  # keep the grid of the former default
        **k2,
    )
    hook = os.environ.get("BOUT_TEST_K2_HOOK")
    if hook and not has_k2(filename):
        subprocess.run(shlex.split(hook) + [filename, family], check=True)
    return has_k2(filename)


def k2_unavailable(filename):
    message = (
        f"SKIPPED: K2 checks on {filename}: the grid has no K2 matrices "
        "(k2_forward_weights); this zoidberg does not write them"
    )
    print(message)
    if os.environ.get("BOUT_TEST_REQUIRE_K2", "0") not in ("", "0"):
        return [message + " (BOUT_TEST_REQUIRE_K2 is set)"]
    return []


def check_missing_k2(grid):
    """A grid without the K2 matrices: both entry points throw"""
    nok2 = "grid_nok2.fci.nc"
    shutil.copy(grid, nok2)
    with Dataset(nok2, "a") as ds:
        for name in list(ds.variables):
            if name.startswith("k2_"):
                ds.renameVariable(name, f"disabled_{name}")
    path = run(1, f"NYPE=1 mesh:file={nok2}", path="data_nok2")
    errors = collect("k2_missing_errors", path=path, info=False)
    return report(path, {"K2 missing matrices: clear errors (2 expected)": 2 - errors})


def truncate_variable(source, target, name):
    """Copy the grid file without the last entry of the 1D variable `name`"""
    with Dataset(source) as src, Dataset(target, "w") as dst:
        dst.setncatts({a: src.getncattr(a) for a in src.ncattrs()})
        for dim_name, dim in src.dimensions.items():
            dst.createDimension(dim_name, None if dim.isunlimited() else len(dim))
        dst.createDimension(f"{name}_short", len(src[name]) - 1)
        for var_name, var in src.variables.items():
            dims = (f"{name}_short",) if var_name == name else var.dimensions
            out = dst.createVariable(var_name, var.dtype, dims)
            out.setncatts({a: var.getncattr(a) for a in var.ncattrs()})
            out[...] = var[:-1] if var_name == name else var[...]


def check_broken_k2(grid):
    """Grids with broken K2 matrices: each run stops with its own error"""

    def version(ds):
        ds["k2_version"].assignValue(99)

    def weight(ds):
        # A weight in the column of an interior leg: not conservative
        interior = ds["forward_leg_interior_number"][:]
        columns = ds["k2_forward_columns"][:]
        entry = np.flatnonzero(np.isin(columns, interior[interior >= 0]))[0]
        ds["k2_forward_weights"][entry] += 1.0

    def column(ds):
        ds["k2_forward_columns"][0] = int(ds["n_forward_legs"][...])

    def rows_size(ds):
        pass  # the file is rewritten without the last entry of the variable

    def csr(ds):
        # rows[-1] no longer equals the number of entries
        ds["k2_forward_rows"][-1] -= 1

    cases = {
        "version": (version, "K2 matrices of version 99 in the grid file"),
        "weight": (
            weight,
            "The K2 divergence matrices of the grid file are not conservative",
        ),
        "column": (column, "k2_forward_columns: leg index"),
        "rows size": (
            rows_size,
            "k2_forward_rows has",
            "k2_forward_rows",
        ),
        "csr": (csr, "k2_forward_rows/columns/weights are not a consistent CSR matrix"),
    }
    checks = {}
    for name, (modify, message, *truncate) in cases.items():
        name = name.replace(" ", "_")
        broken = f"grid_k2_{name}.fci.nc"
        if truncate:
            truncate_variable(grid, broken, truncate[0])
        else:
            shutil.copy(grid, broken)
        with Dataset(broken, "a") as ds:
            modify(ds)
        path = f"data_k2_{name}"
        pathlib.Path(path).mkdir(exist_ok=True)
        shutil.copy("data/BOUT.inp", path)
        status, out = launch(
            f"./test_petsc_operators_unstructured -d {path} NYPE=1 mesh:file={broken}",
            nproc=1,
            pipe=True,
        )
        pathlib.Path(path, "run.log").write_text(out)
        checks[f"K2 broken {name}: stops with '{message}'"] = (
            0.0 if status != 0 and message in out else 1.0
        )
        # A caught load failure is cached: matrices unset, no second read
        path = f"data_k2_{name}_cached"
        pathlib.Path(path).mkdir(exist_ok=True)
        shutil.copy("data/BOUT.inp", path)
        status, out = launch(
            f"./test_petsc_operators_unstructured -d {path} NYPE=1 mesh:file={broken} "
            "k2_catch=true",
            nproc=1,
            pipe=True,
        )
        pathlib.Path(path, "run.log").write_text(out)
        cached = (
            collect("k2_failure_cached", path=path, info=False) if status == 0 else 0
        )
        checks[f"K2 broken {name}: failure cached, matrices not set"] = (
            0.0 if cached == 1 else 1.0
        )
        # Without K2 the matrices are not read: the run succeeds
        path = f"data_k2_{name}_unused"
        pathlib.Path(path).mkdir(exist_ok=True)
        shutil.copy("data/BOUT.inp", path)
        status, out = launch(
            f"./test_petsc_operators_unstructured -d {path} NYPE=1 mesh:file={broken} "
            "k2=false",
            nproc=1,
            pipe=True,
        )
        pathlib.Path(path, "run.log").write_text(out)
        checks[f"K2 broken {name}, K2 not used: runs without reading them"] = (
            0.0 if status == 0 and message not in out else 1.0
        )
    return report("broken K2 grids", checks)


def check_broken_dagp(grid):
    """Grids with inconsistent dagp_us_* data: creating the perpendicular
    operator stops with the message of the check that fails, on 1 rank and
    on 2 ranks (NYPE = 2)"""

    def facepoints(ds):
        ds["dagp_us_n_facepoints"].assignValue(int(ds["dagp_us_n_facepoints"][...]) + 1)

    def ncols(name):
        def modify(ds):
            ds[name].assignValue(int(ds[name][...]) + 1000000)

        return modify

    def div_ncols(ds):
        ds["dagp_us_div_ncols"].assignValue(int(ds["dagp_us_div_ncols"][...]) + 1)

    def rows_size(ds):
        pass  # the file is rewritten without the last entry of the variable

    def csr_end(name):
        # rows[-1] no longer equals the number of entries
        def modify(ds):
            ds[f"{name}_rows"][-1] -= 1

        return modify

    def csr_order(name):
        # rows[0] = 0 and rows[-1] unchanged, but row 0 ends after row 1
        # starts (rows not non-decreasing): row 0 would take the entries of
        # row 1, and row 1 would be empty
        def modify(ds):
            rows = ds[f"{name}_rows"]
            rows[1] = int(rows[2]) + 1

        return modify

    def column(name, value):
        # One column index outside [0, ncols): value(ncols)
        def modify(ds):
            ds[f"{name}_columns"][0] = value(int(ds[f"{name}_ncols"][...]))

        return modify

    with Dataset(grid) as ds:
        n_facepoints = int(ds["dagp_us_n_facepoints"][...])
        n_cells = int(ds["total_cells"][...])
    # Truncated rows arrays: one entry short
    face_rows = (
        f"_rows has {n_facepoints} entries, expected dagp_us_n_facepoints + 1 = "
        f"{n_facepoints + 1}"
    )
    cell_rows = f"_rows has {n_cells} entries, expected total_cells + 1 = {n_cells + 1}"
    csr_message = "{}_rows/columns/weights are not a consistent CSR matrix"
    cases = {
        "facepoint owner": (facepoints, "dagp_us_facepoint_owner has"),
        "gradp ncols": (ncols("dagp_us_gradp_ncols"), "dagp_us_gradp_ncols = "),
        "value ncols": (ncols("dagp_us_value_ncols"), "dagp_us_value_ncols = "),
        "div ncols": (div_ncols, "dagp_us_div_ncols = "),
        # Row counts: face-point rows (gradp, value, left, right) and cell
        # rows (div, flowR, flowZ); the optional matrices too
        "gradp rows size": (
            rows_size,
            "dagp_us_gradp" + face_rows,
            "dagp_us_gradp_rows",
        ),
        "left rows size": (
            rows_size,
            "dagp_us_left" + face_rows,
            "dagp_us_left_rows",
        ),
        "div rows size": (
            rows_size,
            "dagp_us_div" + cell_rows,
            "dagp_us_div_rows",
        ),
        "flowZ rows size": (
            rows_size,
            "dagp_us_flowZ" + cell_rows,
            "dagp_us_flowZ_rows",
        ),
        # CSR consistency
        "value csr": (csr_end("dagp_us_value"), csr_message.format("dagp_us_value")),
        "div csr order": (csr_order("dagp_us_div"), csr_message.format("dagp_us_div")),
        "right csr": (csr_end("dagp_us_right"), csr_message.format("dagp_us_right")),
        # Column ranges
        "gradp column": (
            column("dagp_us_gradp", lambda n: n),
            "dagp_us_gradp_columns: column index ",
        ),
        "div column": (
            column("dagp_us_div", lambda n: -1),
            "dagp_us_div_columns: column index -1 outside [0, dagp_us_div_ncols = ",
        ),
        "flowR column": (
            column("dagp_us_flowR", lambda n: n),
            "dagp_us_flowR_columns: column index ",
        ),
    }
    checks = {}

    def create(filename, path, nproc):
        pathlib.Path(path).mkdir(exist_ok=True)
        shutil.copy("data/BOUT.inp", path)
        for log in pathlib.Path(path).glob("BOUT.log.*"):
            log.unlink()  # no logs of an earlier run
        status, out = launch(
            f"./test_petsc_operators_unstructured -d {path} NYPE={nproc} "
            f"mesh:file={filename} dagp=true",
            nproc=nproc,
            pipe=True,
        )
        pathlib.Path(path, "run.log").write_text(out)
        # On 2 ranks every rank stops with the same error; the first rank
        # to abort can kill rank 0 before it writes to stdout, so the
        # message is looked for in the logs of all ranks too
        for log in sorted(pathlib.Path(path).glob("BOUT.log.*")):
            out += log.read_text(errors="replace")
        return status, out

    for nproc in (1, 2):
        # The unmodified grid creates the operator
        status, out = create(grid, f"data_dagp_ok_np{nproc}", nproc)
        checks[f"dagp unmodified grid, {nproc} rank(s): operator created"] = (
            0.0 if status == 0 and "dagp operator created" in out else 1.0
        )
        for name, (modify, message, *truncate) in cases.items():
            broken = f"grid_dagp_{name.replace(' ', '_')}.fci.nc"
            if truncate:
                truncate_variable(grid, broken, truncate[0])
            else:
                shutil.copy(grid, broken)
            with Dataset(broken, "a") as ds:
                modify(ds)
            status, out = create(
                broken, f"data_dagp_{name.replace(' ', '_')}_np{nproc}", nproc
            )
            checks[f"dagp broken {name}, {nproc} rank(s): stops with '{message}'"] = (
                0.0 if status != 0 and message in out else 1.0
            )
    return report("broken dagp grids", checks)


def check_fail_together(grid):
    """A column outside the range in a row of one rank only: all ranks stop with the
    same error (NYPE = 2: the first evolving cell is on rank 0, the last on rank 1)"""
    with Dataset(grid) as ds:
        last_cell = int(np.max(ds["cell_number"][:]))
        n_legs = int(ds["n_forward_legs"][...])

    def entry(ds, name, cell):
        rows = ds[f"{name}_rows"][:]
        assert rows[cell] < rows[cell + 1]  # the row has entries
        return int(rows[cell])

    def dagp(cell):
        def modify(ds):
            ds["dagp_us_div_columns"][entry(ds, "dagp_us_div", cell)] = -1

        return modify

    def k2(cell):
        def modify(ds):
            ds["k2_forward_columns"][entry(ds, "k2_forward", cell)] = n_legs

        return modify

    cases = {
        "dagp, first cell": (
            dagp(0),
            "dagp=true",
            "dagp_catch=true",
            0,
            "dagp failed",
            "dagp_us_div_columns: column index -1 outside",
        ),
        "dagp, last cell": (
            dagp(last_cell),
            "dagp=true",
            "dagp_catch=true",
            1,
            "dagp failed",
            "dagp_us_div_columns: column index -1 outside",
        ),
        "K2, first cell": (
            k2(0),
            "",
            "k2_catch=true",
            0,
            "K2 failed",
            f"k2_forward_columns: leg index {n_legs} outside",
        ),
        "K2, last cell": (
            k2(last_cell),
            "",
            "k2_catch=true",
            1,
            "K2 failed",
            f"k2_forward_columns: leg index {n_legs} outside",
        ),
    }
    checks = {}
    for name, (modify, args, catch_args, owner, prefix, message) in cases.items():
        label = name.replace(", ", "_").replace(" ", "_")
        broken = f"grid_together_{label}.fci.nc"
        shutil.copy(grid, broken)
        with Dataset(broken, "a") as ds:
            modify(ds)
        for catch in (True, False):
            path = f"data_together_{label}_{'catch' if catch else 'abort'}"
            pathlib.Path(path).mkdir(exist_ok=True)
            shutil.copy("data/BOUT.inp", path)
            for log in pathlib.Path(path).glob("BOUT.log.*"):
                log.unlink()
            command = (
                f"timeout 120 ./test_petsc_operators_unstructured -d {path} NYPE=2 "
                f"mesh:file={broken} {args} {catch_args if catch else ''}"
            )
            status, out = launch(command, nproc=2, pipe=True)
            pathlib.Path(path, "run.log").write_text(out)
            logs = [
                pathlib.Path(path, f"BOUT.log.{rank}").read_text(errors="replace")
                for rank in range(2)
            ]
            if catch:
                together = status == 0 and all(
                    f"{prefix} on rank {rank}: " in log
                    and message in log
                    and f"(first found on rank {owner})" in log
                    for rank, log in enumerate(logs)
                )
                checks[
                    f"{name}, 2 ranks: both ranks fail with '{message}' "
                    f"(found on rank {owner})"
                ] = 0.0 if together else 1.0
            else:
                # Without the catch the run stops (124 = timeout: a hang)
                stopped = status not in (0, 124) and message in out + "".join(logs)
                checks[f"{name}, 2 ranks: the run stops without a hang"] = (
                    0.0 if stopped else 1.0
                )
    return report("fail together", checks)


# K2 outputs that must not depend on the domain decomposition
K2_OUTPUTS = (
    "k2_div_bndry",
    "k2_div_nobndry",
    "k2_laplace_par",
    "k2_div_variable",
    "k2_div_variable_bndry",
)


def check_k2_decomposition(grid, reference, path):
    """K2 with the nodes split between 2 ranks (NXPE = 2) as on 1 rank"""
    path = run(2, f"NXPE=2 NYPE=1 mesh:file={grid}", path)

    def get(name, p):
        return collect(name, path=p, info=False, xguards=False, yguards=False)

    # Relative to the scale of the divergence (some results vanish)
    scale = 1.0 / get("dl", reference).min()
    checks = {}
    for name in K2_OUTPUTS:
        a = get(name, reference)
        checks[f"K2 NXPE = 2: {name} = 1 rank result"] = np.max(
            np.abs(get(name, path) - a)
        ) / max(np.max(np.abs(a)), scale)
    return report(path, checks, tolerance=1e-12)


def test_petsc_operators_unstructured():
    k2_straight = make_grid("grid.fci.nc", 0.0, "petsc_slab")
    k2_tilted = make_grid("grid_tilted.fci.nc", 0.3, "petsc_slab_tilted")
    build_and_log("Support operators on an unstructured grid")

    failures = []
    for nproc, args in ((1, "NYPE=1"), (2, "NYPE=2")):
        path = run(nproc, args)
        failures += [f"{nproc} rank(s): {f}" for f in check(path)]
        if k2_straight:
            failures += [f"{nproc} rank(s): {f}" for f in check_k2(path, False)]
    if not k2_straight:
        failures += k2_unavailable("grid.fci.nc")
    if k2_tilted:
        for nproc, args in ((1, "NYPE=1"), (2, "NYPE=2")):
            path = run(
                nproc, f"{args} mesh:file=grid_tilted.fci.nc", f"data_tilted_np{nproc}"
            )
            failures += [f"tilted {nproc} rank(s): {f}" for f in check_k2(path, True)]
        # K2 rows couple nodes on different ranks on the tilted grid
        failures += check_k2_decomposition(
            "grid_tilted.fci.nc", "data_tilted_np1", "data_k2_tilted_nxpe2"
        )
    else:
        failures += k2_unavailable("grid_tilted.fci.nc")
    failures += check_missing_k2("grid.fci.nc")
    if k2_straight:
        failures += check_k2_decomposition("grid.fci.nc", "data_np1", "data_k2_nxpe2")
        failures += check_broken_k2("grid.fci.nc")
    failures += check_broken_dagp("grid.fci.nc")
    if k2_straight:
        failures += check_fail_together("grid.fci.nc")
    for grid, ok, ref in (
        ("grid.fci.nc", k2_straight, "data_np2"),
        ("grid_tilted.fci.nc", k2_tilted, "data_tilted_np2"),
    ):
        if ok:
            failures += [f"normalised {grid}: {f}" for f in check_normalised(grid, ref)]
    assert not failures, failures
