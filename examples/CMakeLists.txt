# Tests of the examples: every line `// RUN: <arguments>` in the source of an example is a test that runs the example
# with these arguments, once with every rank count in DDM_EXAMPLE_RANKS. The tests have the label examples:
#
#     cmake --build build && ctest --test-dir build -L examples
#
# A test is called <program>/<line>/np<ranks>, e.g. ex0/1/np4 for the first RUN line of ex0.cc with 4 ranks, and passes
# if the program returns 0. It runs in its own directory build/examples/runs/<program>-<line>-np<ranks>, which links to
# examples/ and data/, so that the arguments can use paths relative to the repository root. ctest reads the RUN lines
# each time it starts (example_tests.cmake), so a new line needs no re-run of CMake.
#
# A line `// RUN(<feature>): <arguments>` needs an optional dependency, e.g. `// RUN(petsc):` PETSc. Without it, its tests
# are disabled (ctest lists them as not run). The features are those in DDM_EXAMPLE_FEATURES below.
set(DDM_EXAMPLE_RANKS "2;4" CACHE STRING "Rank counts of the example tests (ctest -L examples)")

# ddm_example_tests(<program> <source>): the RUN lines of <source> are tests of the program <program>
set(ddm_example_tests_calls "")
function(ddm_example_tests program source)
  string(APPEND ddm_example_tests_calls
    "ddm_add_example_tests(${program} \"$<TARGET_FILE:${program}>\" \"${CMAKE_CURRENT_SOURCE_DIR}/${source}\")\n")
  set(ddm_example_tests_calls "${ddm_example_tests_calls}" PARENT_SCOPE)
endfunction()

if (${dune-pdelab_FOUND})
   # 2d diffusion example with a high-contrast coefficient, the first example to read
   add_executable(ex0 ex0.cc)
   target_link_libraries(ex0 PUBLIC duneddm)
   target_link_dune_default_libraries(ex0)
   ddm_example_tests(ex0 ex0.cc)

   # The same problem in 3d, for experiments
   add_executable(ex0_3d ex0.cc)
   target_compile_definitions(ex0_3d PRIVATE EX0_DIM=3)
   target_link_libraries(ex0_3d PUBLIC duneddm)
   target_link_dune_default_libraries(ex0_3d)

   # 3d linear elasticity example
   add_executable(ex1 ex1.cc)
   target_link_libraries(ex1 PUBLIC duneddm)
   target_link_dune_default_libraries(ex1)
   ddm_example_tests(ex1 ex1.cc)

   # 2d convection-diffusion example
   add_executable(ex2 ex2.cc)
   target_link_libraries(ex2 PUBLIC duneddm)
   target_link_dune_default_libraries(ex2)
   ddm_example_tests(ex2 ex2.cc)
   target_compile_definitions(ex2 PRIVATE DDM_DATA_DIR="${PROJECT_SOURCE_DIR}/data")

   # 2d diffusion example with DG
   add_executable(ex3 ex3.cc)
   target_link_libraries(ex3 PUBLIC duneddm)
   target_link_dune_default_libraries(ex3)
   ddm_example_tests(ex3 ex3.cc)

   # 2d Helmholtz example
   add_executable(ex4 ex4.cc)
   target_link_libraries(ex4 PUBLIC duneddm)
   target_link_dune_default_libraries(ex4)
   ddm_example_tests(ex4 ex4.cc)

   # 2d Helmholtz example on the BP 2004 velocity model, which it reads from data/
   add_executable(ex5 ex5.cc)
   target_link_libraries(ex5 PUBLIC duneddm)
   target_link_dune_default_libraries(ex5)
   target_compile_definitions(ex5 PRIVATE DDM_DATA_DIR="${PROJECT_SOURCE_DIR}/data")

   # 3d convection-diffusion example with a swirling flow and a high-contrast coefficient
   add_executable(ex6 ex6.cc)
   target_link_libraries(ex6 PUBLIC duneddm)
   target_link_dune_default_libraries(ex6)
   ddm_example_tests(ex6 ex6.cc)

   # Convection-diffusion example with a recirculating flow around cooling fins in 2d (ex9) and 3d (ex9_3d), reads the
   # meshes from data/
   add_executable(ex9 ex9.cc)
   add_executable(ex9_3d ex9.cc)
   target_compile_definitions(ex9_3d PRIVATE DDM_EX9_DIM=3)
   foreach(target ex9 ex9_3d)
      target_link_libraries(${target} PUBLIC duneddm)
      target_link_dune_default_libraries(${target})
      target_compile_definitions(${target} PRIVATE DDM_DATA_DIR="${PROJECT_SOURCE_DIR}/data")
   endforeach()
   # Only the 2d program: the 3d mesh is not in the repository
   ddm_example_tests(ex9 ex9.cc)
endif()

# The optional dependencies that were found, for the RUN(<feature>) lines
set(ddm_example_features "")
if(TARGET PkgConfig::PETSc)
  list(APPEND ddm_example_features petsc)
endif()
get_target_property(ddm_definitions duneddm COMPILE_DEFINITIONS)
if("DUNE_DDM_HAVE_MKL_PARDISO=1" IN_LIST ddm_definitions)
  list(APPEND ddm_example_features mkl)
endif()
if("DUNE_DDM_HAVE_STRUMPACK=1" IN_LIST ddm_definitions)
  list(APPEND ddm_example_features strumpack)
endif()

if(ddm_example_tests_calls AND MPIEXEC_EXECUTABLE)
  # file(GENERATE), because the paths of the programs ($<TARGET_FILE:...>) are only known when the build files are written
  file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/example_tests_include.cmake" CONTENT
"set(DDM_EXAMPLE_RANKS [==[${DDM_EXAMPLE_RANKS}]==])
set(DDM_EXAMPLE_MPIEXEC [==[${MPIEXEC_EXECUTABLE};${MPIEXEC_NUMPROC_FLAG}]==])
set(DDM_EXAMPLE_PREFLAGS [==[${MPIEXEC_PREFLAGS}]==])
set(DDM_EXAMPLE_POSTFLAGS [==[${MPIEXEC_POSTFLAGS}]==])
set(DDM_EXAMPLE_SOURCE_DIR [==[${PROJECT_SOURCE_DIR}]==])
set(DDM_EXAMPLE_RUN_DIR [==[${CMAKE_CURRENT_BINARY_DIR}/runs]==])
set(DDM_EXAMPLE_FEATURES [==[${ddm_example_features}]==])
include([==[${CMAKE_CURRENT_SOURCE_DIR}/example_tests.cmake]==])
${ddm_example_tests_calls}")
  set_property(DIRECTORY APPEND PROPERTY TEST_INCLUDE_FILES "${CMAKE_CURRENT_BINARY_DIR}/example_tests_include.cmake")
endif()
