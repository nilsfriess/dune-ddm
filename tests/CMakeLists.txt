# Unit tests of dune-ddm. Every test gets the label ddm, which creates the target build_ddm_tests: build_tests would
# also build the tests of the DUNE modules in the superbuild. Build and run with
#
#     cmake --build build --target build_ddm_tests && ctest --test-dir build -L ddm
dune_add_test(SOURCES test_multivec.cc LINK_LIBRARIES duneddm LABELS ddm)
dune_add_test(SOURCES test_vec.cc LINK_LIBRARIES duneddm LABELS ddm)
dune_add_test(SOURCES test_eigensolver.cc LINK_LIBRARIES duneddm LABELS ddm)
dune_add_test(SOURCES test_default_direct_solver.cc LINK_LIBRARIES duneddm LABELS ddm)
# dune_add_test() only adds the tests with MPI_RANKS > 1 if HAVE_MPI is set, but dune-common only sets it in its own
# directory. Allow up to 4 ranks (the default is 2).
set(HAVE_MPI ${MPI_FOUND})
set(DUNE_MAX_TEST_CORES 4)
dune_add_test(SOURCES test_logger.cc LINK_LIBRARIES duneddm LABELS ddm MPI_RANKS 1 2 4 TIMEOUT 20)
dune_add_test(SOURCES test_local_subdomains.cc LINK_LIBRARIES duneddm LABELS ddm MPI_RANKS 1 2 4 TIMEOUT 120)
dune_add_test(SOURCES test_coarse_solver.cc LINK_LIBRARIES duneddm LABELS ddm MPI_RANKS 1 2 4 TIMEOUT 60)
if(TARGET PkgConfig::PETSc)
  dune_add_test(SOURCES test_petsc.cc LINK_LIBRARIES duneddm LABELS ddm MPI_RANKS 1 2 4 TIMEOUT 60)
endif()

dune_add_test(SOURCES test_example_runner.cc LINK_LIBRARIES duneddm LABELS ddm TIMEOUT 20)
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/first.ini" "[grid]\nrefine = 2\n[solver]\nmaxit = 10\nrestart = 30\n")
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/second.ini" "[solver]\nmaxit = 20\n[timing]\ndiagnostics = true\n")
dune_add_test(NAME test_example_config TARGET test_example_runner LABELS ddm TIMEOUT 20
              CMD_ARGS -solver.restart 5 -config "first.ini second.ini" -timing.barriers true)
dune_add_test(NAME test_example_missing_config TARGET test_example_runner LABELS ddm TIMEOUT 20
              CMD_ARGS -config missing.ini)
set_tests_properties(test_example_missing_config PROPERTIES PASS_REGULAR_EXPRESSION "rank 0: .*Could not open configuration file missing.ini")

foreach(barriers IN ITEMS false true)
  dune_add_test(NAME test_example_abort_${barriers} TARGET test_example_runner LABELS ddm MPI_RANKS 2 TIMEOUT 20
                CMD_ARGS -fail true -timing.barriers ${barriers})
  set_tests_properties(test_example_abort_${barriers}-mpi-2 PROPERTIES PASS_REGULAR_EXPRESSION "rank 1: deliberate setup failure")
endforeach()
