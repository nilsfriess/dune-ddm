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
dune_add_test(SOURCES test_logger.cc LINK_LIBRARIES duneddm LABELS ddm MPI_RANKS 1 2 4 TIMEOUT 60)
dune_add_test(SOURCES test_communication.cc LINK_LIBRARIES duneddm LABELS ddm MPI_RANKS 1 2 4 TIMEOUT 60)
dune_add_test(SOURCES test_aggregation.cc LINK_LIBRARIES duneddm LABELS ddm MPI_RANKS 1 2 4 TIMEOUT 60)
dune_add_test(SOURCES test_coarse_level.cc LINK_LIBRARIES duneddm LABELS ddm MPI_RANKS 1 2 4 TIMEOUT 60)
dune_add_test(SOURCES test_next_level.cc LINK_LIBRARIES duneddm LABELS ddm MPI_RANKS 1 2 4 TIMEOUT 120)
dune_add_test(SOURCES test_multilevel.cc LINK_LIBRARIES duneddm LABELS ddm MPI_RANKS 1 2 4 TIMEOUT 120)
dune_add_test(SOURCES test_coarse_elements.cc LINK_LIBRARIES duneddm LABELS ddm MPI_RANKS 1 2 4 TIMEOUT 60)
dune_add_test(SOURCES test_local_subdomains.cc LINK_LIBRARIES duneddm LABELS ddm MPI_RANKS 1 2 4 TIMEOUT 120)
dune_add_test(SOURCES test_extract_block.cc LINK_LIBRARIES duneddm LABELS ddm MPI_RANKS 1 2 4 TIMEOUT 60)
dune_add_test(SOURCES test_block_triangular.cc LINK_LIBRARIES duneddm LABELS ddm MPI_RANKS 1 2 4 TIMEOUT 60)
