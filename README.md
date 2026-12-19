# dune-ddm — Domain decomposition methods in Dune
This library implements domain decomposition preconditioners using spectral coarse spaces for robust preconditioning of linear systems that arise from finite element discretisations of multiscale PDEs.

## Building

The library `dune-ddm` is based on [DUNE](https://www.dune-project.org/). It includes all necessary DUNE dependencies and many other dependencies as git submodules. To download and build all dependencies it is enough to run:

```sh
git clone --recurse-submodules --shallow-submodules <repo-url> dune-ddm
cd dune-ddm
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make
```
During CMake configuration, this will also build a few dependencies (METIS, ParMETIS, SuiteSparse, STRUMPACK, Eigen, and Spectra).

If you already cloned without `--recurse-submodules`, fetch the submodules with:

```sh
git submodule update --init --recursive --depth 1
```

## Running examples

From the source directory, try the 2D diffusion problem in `ex0` with different preconditioners.

```sh
build/examples/ex0 -grid.cells "32 32"
mpirun -np 4 build/examples/ex0 -config examples/ini/methods/geneo.ini -solver.verbosity 1
mpirun -np 4 build/examples/ex0 -config examples/ini/methods/nicolaides.ini -solver.verbosity 1
```

All examples accept `-config` with one INI file or a quoted, space-separated list of files.
Later files override earlier files. Command-line options override all files, in any argument order.
For example, save the following as `problem.ini` to change the grid and the conductivity inside the channels.

```ini
[grid]
cells = 32 32

[problem]
kappa_max = 1000
```

```sh
mpirun -np 4 build/examples/ex0 -config "problem.ini examples/ini/methods/geneo.ini" -problem.kappa_max 100
```

The [method files](examples/ini/methods) configure the preconditioner and leave the choice of LU backend to the library.
See the header of each example for problem-specific options and data requirements.

## Tests and setup diagnostics

To build and run only the dune-ddm tests from the source directory, use

```sh
cmake --build build --target build_ddm_tests
ctest --test-dir build -L '^ddm$' --output-on-failure
```

To collect setup diagnostics on four MPI ranks, run

```sh
LOG_LEVEL=trace mpirun -np 4 build/examples/ex2 \
  -config examples/ini/methods/msgfem_saddle_point.ini -grid.cells "32 32" \
  -timing.diagnostics true -output.json ex2.json -output.vtk false
```

`LOG_LEVEL=debug` prints progress on each rank during assembly, factorisation and Lanczos.
`trace` also prints the first unconverged shift-invert Ritz pair's relative residual at each restart.
Use per-rank logs when diagnosing a timeout. The JSON file is written only after the solve.

`-timing.diagnostics true` adds per-rank statistics to the JSON output.
Lanczos counts operator applications by column.
RSS snapshots show current resident memory on Linux and the process peak so far.
In `ex2`, `ex6` and `ex9`, `Run/true relative residual` measures the unpreconditioned residual
after the timed solve (absolute for a zero right-hand side). Leave diagnostics off for timing runs.

## Documentation

To build the API documentation with Doxygen (and Graphviz for the class diagrams) from the source directory, use

```sh
cmake --build build --target docs
```

and open `doc/html/index.html`. Doxygen's warnings are printed to the terminal.
`cmake --build build --target docs-coverage` lists the classes and functions that have no documentation comment yet.
