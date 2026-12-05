# Batch call of the unstructured perpendicular operator
# (FV::Div_a_Grad_perp_FCI::apply, terms with the same f share one face
# gradient):
#
# * the result and the flows of every term are bitwise those of a single
#   operator() call, for 1 to 5 terms with repeated and distinct f, with and
#   without flows, with and without upwinding; the coefficients are
#   temporaries held by the terms; also an empty term list, a and f the
#   same object, one a for several terms, and flow vectors that hold other
#   fields before the call;
# * passing one flow vector only throws;
# * the same f object with other data in a second batch call gives the
#   result for the new data;
# * the default batch call (single pass over each matrix, own kernel; up to
#   4 terms at a time) agrees with the PETSc path at round-off: for every
#   result, max |difference| / max |reference| over the field <= 1e-12;
#   for both flows of a term, max |difference| / S <= 1e-12 with the flux
#   scale S = max(max |flowR|, max |flowZ|) of the reference (all cells and
#   ranks; the flowZ of the R-only field f4 nearly cancels); both are
#   finite everywhere; also for a second operator with other matrices.
#   Single calls after it are bitwise unchanged.
#
# Run on 1, 2 and 3 ranks (NXPE: the face gradients need ghost cells).

from boutdata.collect import collect
from boututils.run_wrapper import build_and_log, launch_safe
from zoidberg.unstructured import make_test_grid


def get(name):
    return collect(name, path="data", info=False)


def test_dagp_unstructured_batch():
    make_test_grid("bout_mms_cyl", 32, filename="grid.fci.nc", ny=3, wall_layout=1)
    build_and_log("Perpendicular operator batch call")

    failures = []
    for nproc in (1, 2, 3):
        status, out = launch_safe(
            f"./test_dagp_unstructured_batch NXPE={nproc}", nproc=nproc, pipe=True
        )
        with open(f"run_np{nproc}.log", "w") as log:
            log.write(out)
        assert status == 0, out
        differences = int(get("differences"))
        follows = int(get("follows_data"))
        max_result = float(get("max_result"))
        max_flow = float(get("max_flow"))
        flow_error = int(get("flow_error"))
        max_relative = float(get("max_relative_difference"))
        not_finite = int(get("not_finite"))
        print(
            f"{nproc} ranks: {differences} differences, follows data {follows}, "
            f"max |result| {max_result:.3e}, max |flow| {max_flow:.3e}, "
            f"single pass: max relative difference {max_relative:.3e}, "
            f"{not_finite} not finite"
        )
        if differences != 0:
            failures.append(f"{nproc} ranks: batch differs from single calls")
        if follows != 1:
            failures.append(f"{nproc} ranks: result does not follow the data of f")
        if not max_result > 0:
            failures.append(f"{nproc} ranks: results are zero")
        if not max_flow > 0:
            failures.append(f"{nproc} ranks: flows are zero")
        if flow_error != 1:
            failures.append(f"{nproc} ranks: one flow vector only did not throw")
        if not max_relative <= 1e-12 or not_finite != 0:
            failures.append(f"{nproc} ranks: single-pass batch call differs")
    assert not failures, failures
