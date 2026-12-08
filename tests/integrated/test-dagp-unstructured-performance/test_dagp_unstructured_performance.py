# Micro-benchmark of the unstructured perpendicular operator
# FV::Div_a_Grad_perp_FCI_unstructured: time per call and
# per nonzero of its matrices (face gradients, face values, divergence), on
# 1 rank. The measured values are printed to guide optimisation; the time
# is not asserted (shared CI runners make wall-clock bounds unreliable).

import netCDF4
import pytest
from boutdata.collect import collect
from boututils.run_wrapper import build_and_log, launch_safe
from zoidberg.unstructured import make_test_grid


# Slower than the 300 s pytest timeout of run_integrated_tests.sh on slow
# runners (CMakeLists.txt sets the same TIMEOUT for ctest)
@pytest.mark.timeout(600)
def test_dagp_unstructured_performance():
    # The timed calls return the flows (written only on request)
    make_test_grid("bout_mms_cyl", 64, filename="grid.fci.nc", ny=4, flows=True)
    build_and_log("Perpendicular operator benchmark")

    with netCDF4.Dataset("grid.fci.nc") as grid:
        nnz = {
            name: grid[f"dagp_us_{name}_weights"].shape[0]
            for name in ("gradp", "value", "div")
        }
        cells = int(grid["total_cells"][...])

    status, out = launch_safe(
        "./test_dagp_unstructured_performance", nproc=1, pipe=True
    )
    with open("run.log", "w") as log:
        log.write(out)
    assert status == 0, out

    t = float(collect("time_per_call", path="data", info=False))
    total = sum(nnz.values())
    ns_per_nonzero = 1e9 * t / total
    print(
        f"cells {cells}, nonzeros {nnz} (total {total}, {total / cells:.0f} per cell)"
    )
    print(
        f"time per call {1e3 * t:.3f} ms, {1e9 * t / cells:.1f} ns per cell, "
        f"{ns_per_nonzero:.2f} ns per nonzero"
    )
