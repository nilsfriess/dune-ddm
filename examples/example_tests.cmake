# Read by ctest each time it starts, through the file that examples/CMakeLists.txt generates and registers in
# TEST_INCLUDE_FILES. That is why a new `// RUN:` line in an example is a test without re-running CMake.
#
# The generated file sets
#   DDM_EXAMPLE_RANKS       the rank counts, every RUN line runs once with each
#   DDM_EXAMPLE_MPIEXEC     mpiexec, followed by MPIEXEC_NUMPROC_FLAG
#   DDM_EXAMPLE_PREFLAGS    MPIEXEC_PREFLAGS, e.g. --oversubscribe
#   DDM_EXAMPLE_POSTFLAGS   MPIEXEC_POSTFLAGS
#   DDM_EXAMPLE_SOURCE_DIR  the repository root, the run directories link to its examples/ and data/
#   DDM_EXAMPLE_RUN_DIR     where the run directories are created
#   DDM_EXAMPLE_FEATURES    the optional dependencies that were found, e.g. petsc, mkl and strumpack
# and then calls ddm_add_example_tests() for every example.

# ddm_add_example_tests(<program> <executable> <source>): one test per RUN line of <source> and rank count, named
# <program>/<line>/np<ranks>. The line numbers count the RUN lines of the file, starting at 1. A line
# `// RUN(<feature>): <arguments>` needs the optional dependency <feature> (one of DDM_EXAMPLE_FEATURES); without it, its
# tests are disabled, so that ctest lists them as not run and the numbers of the other lines stay the same.
function(ddm_add_example_tests program executable source)
  file(STRINGS "${source}" run_lines REGEX "^// RUN(\\([a-z_]+\\))?:")
  set(line 0)
  foreach(run_line IN LISTS run_lines)
    math(EXPR line "${line} + 1")
    set(disabled FALSE)
    if(run_line MATCHES "^// RUN\\(([a-z_]+)\\):")
      list(FIND DDM_EXAMPLE_FEATURES "${CMAKE_MATCH_1}" index)
      if(index EQUAL -1)
        set(disabled TRUE)
      endif()
    endif()
    string(REGEX REPLACE "^// RUN(\\([a-z_]+\\))?:" "" args "${run_line}")
    # Split like a shell does, so that "16 16" stays one argument
    separate_arguments(args UNIX_COMMAND "${args}")
    foreach(ranks IN LISTS DDM_EXAMPLE_RANKS)
      set(name "${program}/${line}/np${ranks}")
      # Its own directory per test, so that tests running at the same time don't overwrite each other's output. The links
      # let the arguments use paths relative to the repository root.
      set(dir "${DDM_EXAMPLE_RUN_DIR}/${program}-${line}-np${ranks}")
      file(MAKE_DIRECTORY "${dir}")
      foreach(link IN ITEMS examples data)
        file(CREATE_LINK "${DDM_EXAMPLE_SOURCE_DIR}/${link}" "${dir}/${link}" SYMBOLIC)
      endforeach()
      add_test("${name}" ${DDM_EXAMPLE_MPIEXEC} ${ranks} ${DDM_EXAMPLE_PREFLAGS} "${executable}" ${DDM_EXAMPLE_POSTFLAGS} ${args})
      # PROCESSORS: ctest -j N never runs more ranks than N at the same time
      set_tests_properties("${name}" PROPERTIES
        LABELS examples
        WORKING_DIRECTORY "${dir}"
        PROCESSORS ${ranks}
        DISABLED ${disabled}
        TIMEOUT 300
        ENVIRONMENT "OMP_NUM_THREADS=1;MKL_NUM_THREADS=1")
    endforeach()
  endforeach()
endfunction()
