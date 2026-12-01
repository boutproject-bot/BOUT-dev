# The test is split in four ctest tests (runtest --part), each well within its
# TIMEOUT; together they run the cases of the former single test.
# - main: structured-comparison cases (NXPE=2, NYPE=2), decomposition
#   independence, cylinder (perpendicular operator)
# - k2-cyl: sheared cylinder (parallel operators)
# - k2-iso: isotropic family incl. the K2 energy test
# - k2-centroid: K2 on centroid unknowns
# The parts use different data directories, grids and output files, so they can
# run in parallel.
bout_add_mms_test(
  MMS-spatial-fci-unstructured
  SOURCES fci_mms.cxx
  USE_RUNTEST USE_DATA_BOUT_INP
  REQUIRES zoidberg_unstructured_FOUND
  REQUIRES BOUT_USE_METRIC_3D
  REQUIRES BOUT_HAS_PETSC
  PROCESSORS 2
  TESTARGS --part main --dump-errors fci_operator_errors_main.json
  EXTRA_FILES data_cyl/BOUT.inp data_cyl_sheared/BOUT.inp
)
foreach(part cyl iso centroid)
  bout_add_mms_test(
    MMS-spatial-fci-unstructured-k2-${part}
    USE_RUNTEST USE_DATA_BOUT_INP
    REQUIRES zoidberg_unstructured_FOUND
    REQUIRES BOUT_USE_METRIC_3D
    REQUIRES BOUT_HAS_PETSC
    PROCESSORS 2
    TESTARGS --part k2-${part} --dump-errors fci_operator_errors_k2_${part}.json
    EXTRA_DEPENDS MMS-spatial-fci-unstructured
  )
endforeach()
# TIMEOUT 600 s: locally the parts take well below that in a Debug/CHECK=2
# build. The CI Debug/CHECK=2 runner has 2 cores and builds with OpenMP, which
# takes about twice as long. 600 s is the limit of 10 minutes per test.
# PYTHONUNBUFFERED makes the progress of runtest visible in the log if a
# timeout still occurs.
if(TEST MMS-spatial-fci-unstructured)
  set_tests_properties(
    MMS-spatial-fci-unstructured
    MMS-spatial-fci-unstructured-k2-cyl
    MMS-spatial-fci-unstructured-k2-iso
    MMS-spatial-fci-unstructured-k2-centroid
    PROPERTIES TIMEOUT 600 ENVIRONMENT PYTHONUNBUFFERED=1
  )
endif()
