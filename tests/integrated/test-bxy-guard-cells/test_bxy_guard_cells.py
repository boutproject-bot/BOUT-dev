# The magnetic field strength Bxy in the y guard cells. When the grid file
# has Bxy, its guard cells at processor boundaries and at the periodic
# branch cut must hold the values of the cells across them, as for a Bxy
# calculated from the metric: operators on field-aligned meshes use Bxy at
# the neighbours in y (the in-surface part of FV::Div_a_Grad_perp).
#
# A grid of closed flux tubes with a Bxy that varies along y is loaded on one
# processor and on two (split in y), and the Bxy that BOUT++ holds in its y
# guard cells is compared with the grid file's values around the tube.

import shutil
from pathlib import Path

import numpy as np
from boutdata.collect import collect
from boututils.run_wrapper import build_and_log, launch_safe
from netCDF4 import Dataset

NX, NY, MYG = 3, 8, 2


def test_bxy_guard_cells():
    x, y = np.meshgrid(np.arange(NX), np.arange(NY), indexing="ij")
    bxy = 1.5 + 0.1 * x + 0.3 * np.cos(2 * np.pi * y / NY)
    zeros = np.zeros(x.shape)
    values = {"dx": zeros + 1, "dy": zeros + 0.5, "d2x": zeros, "d2y": zeros}
    values |= {"zShift": zeros, "Bxy": bxy}
    with Dataset("closed.nc", "w") as d:
        d.createDimension("x", NX)
        d.createDimension("y", NY)
        # All flux tubes closed: periodic in y
        integers = {"nx": NX, "ny": NY, "nz": 1, "ixseps1": NX, "ixseps2": NX}
        for name, value in integers.items():
            d.createVariable(name, "i4")[...] = value
        d.createVariable("ShiftAngle", "f8", ("x",))[...] = np.zeros(NX)
        for name, value in values.items():
            d.createVariable(name, "f8", ("x", "y"))[...] = value
    build_and_log("Bxy in the y guard cells")

    # Around the tube: the last cells before the first, the first after the last
    expected = np.concatenate([bxy[:, -MYG:], bxy, bxy[:, :MYG]], axis=1)
    assert np.max(np.abs(expected[:, :MYG] - bxy[:, :1])) > 0.1
    for nproc in (1, 2):
        path = Path(f"data_np{nproc}")
        shutil.rmtree(path, ignore_errors=True)
        path.mkdir()
        shutil.copy("data/BOUT.inp", path)
        status, out = launch_safe(
            f"./test_bxy_guard_cells -d {path} NYPE={nproc}", nproc=nproc, pipe=True
        )
        assert status == 0, out
        held = collect("Bxy", path=str(path), info=False, xguards=True, yguards=True)
        held = np.asarray(held).reshape(NX, NY + 2 * MYG, -1)[..., 0]
        error = np.max(np.abs(held - expected))
        print(f"{nproc} processor(s): Bxy differs from the grid file by {error:.2e}")
        assert error < 1e-14
