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

## Tests and setup diagnostics

To build and run only the dune-ddm tests from the source directory, use

```sh
cmake --build build --target build_ddm_tests
ctest --test-dir build -L '^ddm$' --output-on-failure
```

For example, on four MPI ranks with MKL PARDISO available, run

```sh
LOG_LEVEL=trace mpirun -np 4 build/examples/ex2 \
  -config "examples/ini/ex2.ini examples/ini/methods/msgfem_saddle_point.ini" \
  -timing.diagnostics true -output.json ex2.json
```

`LOG_LEVEL=debug` prints progress on each rank during assembly, factorisation and Lanczos.
`trace` also prints the first unconverged shift-invert Ritz pair's relative residual at each restart.
Use per-rank logs when diagnosing a timeout. The JSON file is written only after the solve.

`-timing.diagnostics true` adds per-rank statistics to the JSON output. For example,
`fine/0/PARDISO/factor nnz` and `coarse space/0/Lanczos/PARDISO/factor nnz` refer to
different factors on local subdomain 0. Lanczos counts operator applications by column.
RSS snapshots show current resident memory on Linux and the process peak so far.
In `ex2`, `ex6` and `ex9`, `Run/true relative residual` measures the unpreconditioned residual
after the timed solve (absolute for a zero right-hand side). Leave diagnostics off for timing runs.
