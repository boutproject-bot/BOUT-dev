bout_add_integrated_test(
  test-fv-par-reconstruct-targets
  SOURCES test_fv_par_reconstruct_targets.cxx
  USE_RUNTEST
  REQUIRES BOUT_HAS_PETSC
  REQUIRES BOUT_USE_METRIC_3D
  REQUIRES zoidberg_unstructured_FOUND
  PROCESSORS 2
)
