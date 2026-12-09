# Refusals on unstructured meshes, each asserted by its message, on 1 rank
# and on 2 ranks (NYPE = 2):
#
# * mesh:paralleltransform:xzinterpolation:type other than precomputed
#   (here hermitespline) is refused when the FCI maps are made;
# * a grid with MYG = 2 is refused (only MYG = 1 is supported);
# * FCITransform::integrateParallelSlices (FCIMap::integrate) is refused;
# * Div_a_Grad_perp_FCI_unstructured with upwinding on a grid without
#   dagp_us_left/right, and its flows on a grid without dagp_us_flowR/flowZ
#   (zoidberg's default grid: both written only on request), are refused;
#   without upwinding and flows the same grid works;
# * a grid with nz != 1 (here 2) is refused at mesh load.
#
# Negative controls: on the unmodified grid (written with upwinding and
# flows) with the default options every action (none, dagp, upwind, flows)
# runs to the end. Each refused run must exit
# with an error and print the message of its refusal (looked for in stdout
# and in the BOUT.log.N of all ranks: the first rank to abort can kill rank
# 0 before it writes to stdout).

import pathlib
import re
import shutil

from boututils.run_wrapper import build_and_log, launch
from netCDF4 import Dataset
from zoidberg.unstructured import make_test_grid

GRID = "grid.fci.nc"
# zoidberg's default: without the upwinding and flow matrices
GRID_DEFAULT = "grid_default.fci.nc"


def modified_grid(kind):
    """Copy of the grid with one change"""
    name = f"grid_{kind}.fci.nc"
    shutil.copy(GRID, name)
    with Dataset(name, "a") as f:
        if kind == "myg2":
            f["MYG"][...] = 2
        elif kind == "nz2":
            f["nz"][...] = 2
        else:
            raise ValueError(kind)
    return name


def slug(name):
    """name as a directory name"""
    return re.sub(r"\W+", "_", name)


def run(path, nproc, args):
    """Exit status and the text of stdout and of the logs of all ranks"""
    pathlib.Path(path).mkdir(exist_ok=True)
    shutil.copy("data/BOUT.inp", path)
    for log in pathlib.Path(path).glob("BOUT.log.*"):
        log.unlink()  # no logs of an earlier run
    status, out = launch(
        f"./test_fci_refusals_unstructured -d {path} NYPE={nproc} {args}",
        nproc=nproc,
        pipe=True,
    )
    pathlib.Path(path, "run.log").write_text(out)
    for log in sorted(pathlib.Path(path).glob("BOUT.log.*")):
        out += log.read_text(errors="replace")
    return status, out


def test_fci_refusals_unstructured():
    make_test_grid("bout_mms_cyl", 8, filename=GRID, ny=4, upwinding=True, flows=True)
    make_test_grid("bout_mms_cyl", 8, filename=GRID_DEFAULT, ny=4)
    build_and_log("Refusals on unstructured meshes")

    controls = {
        "none": "",
        "dagp": "action=dagp",
        "upwind": "action=upwind",
        "flows": "action=flows",
        "dagp without dagp_us_left/right and flows": (
            f"action=dagp mesh:file={GRID_DEFAULT}"
        ),
    }
    refusals = {
        "interpolation type": (
            "mesh:paralleltransform:xzinterpolation:type=hermitespline",
            "Unstructured meshes require "
            "mesh:paralleltransform:xzinterpolation:type = precomputed "
            "(got 'hermitespline')",
        ),
        "MYG = 2": (
            f"mesh:file={modified_grid('myg2')}",
            "Unstructured meshes only support MYG = 1",
        ),
        "integrateParallelSlices": (
            "action=integrate",
            "FCIMap::integrate is not supported on unstructured meshes",
        ),
        "upwinding without dagp_us_left/right": (
            f"action=upwind mesh:file={GRID_DEFAULT}",
            "Upwinding on unstructured meshes needs dagp_us_left_rows in the grid "
            "file; regenerate the grid with zoidberg's "
            "build_grid_data(..., upwinding=True)",
        ),
        "flows without dagp_us_flowR/flowZ": (
            f"action=flows mesh:file={GRID_DEFAULT}",
            "The flows of Div_a_Grad_perp_FCI_unstructured need dagp_us_flowR_rows "
            "in the grid file; regenerate the grid with zoidberg's "
            "build_grid_data(..., flows=True)",
        ),
        "nz = 2": (
            f"mesh:file={modified_grid('nz2')}",
            "unstructured grids must have nz = 1 (found nz = 2)",
        ),
    }

    failures = []
    for nproc in (1, 2):
        for name, args in controls.items():
            path = f"data_ok_{slug(name)}_np{nproc}"
            status, out = run(path, nproc, args)
            action = args.split()[0].split("=")[1] if args else "none"
            ok = status == 0 and f"action {action} done" in out
            label = f"{nproc} rank(s), {name}: runs to the end"
            print(f"{label}\t... {'PASS' if ok else 'FAIL'}")
            if not ok:
                failures.append(label)
        for name, (args, message) in refusals.items():
            path = f"data_{slug(name)}_np{nproc}"
            status, out = run(path, nproc, args)
            ok = status != 0 and message in out
            label = f"{nproc} rank(s), {name}: stops with '{message}'"
            print(f"{label}\t... {'PASS' if ok else 'FAIL'}")
            if not ok:
                print("\n".join(out.splitlines()[-15:]))
                failures.append(label)
    assert not failures, failures
