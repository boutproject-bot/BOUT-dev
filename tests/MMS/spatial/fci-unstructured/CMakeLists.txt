# The test is split in two ctest tests (runtest --part), each well within its
# TIMEOUT; together they run the cases of the former single test.
# - main: structured-comparison cases (NXPE=2, NYPE=2), decomposition
#   independence, cylinder (perpendicular operator)
# - k2: sheared cylinder, isotropic family, K2 on centroid unknowns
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
bout_add_mms_test(
  MMS-spatial-fci-unstructured-k2
  USE_RUNTEST USE_DATA_BOUT_INP
  REQUIRES zoidberg_unstructured_FOUND
  REQUIRES BOUT_USE_METRIC_3D
  REQUIRES BOUT_HAS_PETSC
  PROCESSORS 2
  TESTARGS --part k2 --dump-errors fci_operator_errors_k2.json
  EXTRA_DEPENDS MMS-spatial-fci-unstructured
)
if(TEST MMS-spatial-fci-unstructured)
  set_tests_properties(
    MMS-spatial-fci-unstructured MMS-spatial-fci-unstructured-k2 PROPERTIES TIMEOUT 300
  )
endif()
