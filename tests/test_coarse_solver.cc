// Unit tests of the coarse solvers (see create_coarse_solver()): every type solves a small coarse problem with a
// known solution. Rank p holds 2 + p rows in two row blocks: the first row couples with our rows and those of rank p - 1,
// the other rows with ours and those of rank p + 1. The matrix is nonsymmetric with a dominant diagonal.
// Run on 1, 2 and 4 ranks.

#include "ddm/impl/prec/coarse_solver.hh"
#include "ddm/mat/mat.hh"
#include "ddm/mat/pattern.hh"
#include "test_helpers.hh"

#include <algorithm>
#include <cmath>
#include <dune/common/parallel/mpihelper.hh>
#include <dune/common/parametertree.hh>
#include <dune/common/test/testsuite.hh>
#include <map>
#include <memory>
#include <mpi.h>
#include <numeric>
#include <string>
#include <vector>

#if DUNE_DDM_HAVE_PETSC
#include "ddm/petsc.hh"
#endif

namespace {
using namespace ddm;
using namespace ddm::test;
using Dune::TestSuite;

double entry(Index i, Index j)
{
  return i == j ? 20.0 : 1.0 / static_cast<double>(1 + i + 2 * j);
}

double solution(Index i)
{
  return 1.0 + static_cast<double>(i % 7);
}

struct Problem {
  CoarseRows<double> rows;
  std::vector<double> rhs; // our entries of A_0 x
};

Problem make_problem()
{
  int rank = 0;
  int size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  const auto first = [](int p) {
    return static_cast<Index>(p * (p + 3) / 2);
  }; // sum of 2 + q for q < p
  const auto range = [&](int p, std::vector<Index>& cols) {
    if (p < 0 || p >= size) return;
    for (Index c = first(p); c < first(p + 1); ++c) cols.push_back(c);
  };

  Problem problem;
  problem.rows.first_row = first(rank);
  problem.rows.n_rows = 2 + rank;
  for (int b = 0; b < 2; ++b) {
    const Index row0 = problem.rows.first_row + (b == 0 ? 0 : 1);
    const Index n = b == 0 ? 1 : problem.rows.n_rows - 1;
    auto& block = problem.rows.blocks.emplace_back();
    if (b == 0) range(rank - 1, block.cols);
    range(rank, block.cols);
    if (b == 1) range(rank + 1, block.cols);

    Matrix<double> values(n, std::ssize(block.cols));
    for (Index r = 0; r < n; ++r) {
      double sum = 0;
      for (Index k = 0; k < std::ssize(block.cols); ++k) {
        values(r, k) = entry(row0 + r, block.cols[k]);
        sum += values(r, k) * solution(block.cols[k]);
      }
      problem.rhs.push_back(sum);
    }
    block.values = make_multivec<double>(n, std::ssize(block.cols));
    from_eigen(*block.values, values);
  }
  return problem;
}

TestSuite test_solve(const std::string& name, const std::map<std::string, std::string>& config_entries)
{
  TestSuite t(name);
  const auto problem = make_problem();
  Dune::ParameterTree config;
  for (const auto& [key, value] : config_entries) config[key] = value;

  Pattern pattern(1, 1); // only the type of its local matrix is used
  pattern.add(0, 0);
  pattern.finalize();
  const auto A = create_mat<double>(Dune::ParameterTree{}, pattern);

  auto solver = create_coarse_solver<double>(config, MPI_COMM_WORLD, problem.rows, *A);
  auto c = create_vec<double>({}, problem.rows.n_rows);
  from_eigen(c, Vector<double>(Eigen::Map<const Vector<double>>(problem.rhs.data(), std::ssize(problem.rhs))));
  solver->solve(c);

  const auto x = to_eigen(c);
  double error = 0;
  for (Index i = 0; i < problem.rows.n_rows; ++i) error = std::max(error, std::abs(x(i) - solution(problem.rows.first_row + i)));
  MPI_Allreduce(MPI_IN_PLACE, &error, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  t.check(error < 1e-10) << "max error " << error;
  return t;
}
} // namespace

int main(int argc, char** argv)
{
  Dune::MPIHelper::instance(argc, argv);
#if DUNE_DDM_HAVE_PETSC
  if (PetscInitialize(&argc, &argv, nullptr, nullptr) != PETSC_SUCCESS) return 1;
#endif

  int size = 1;
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  TestSuite t;
  t.subTest(test_solve("rank0", {}));
#if DUNE_DDM_HAVE_PETSC
#ifdef PETSC_HAVE_MUMPS
  constexpr bool parallel_lu = true;
#else
  constexpr bool parallel_lu = false;
#endif
  if (parallel_lu || size == 1) t.subTest(test_solve("petsc default", {{"type", "petsc"}})); // LU of a parallel matrix needs MUMPS
  t.subTest(test_solve("petsc telescope", {{"type", "petsc"}, {"petsc.pc_type", "telescope"}, {"petsc.pc_telescope_reduction_factor", std::to_string(size)}, {"petsc.telescope_pc_type", "lu"}}));
  t.subTest(test_solve("petsc gmres", {{"type", "petsc"}, {"petsc.ksp_type", "gmres"}, {"petsc.ksp_rtol", "1e-12"}, {"petsc.pc_type", "jacobi"}}));

  // The solvers are destroyed by now, PETSc objects must not outlive PetscFinalize()
  if (PetscFinalize() != PETSC_SUCCESS) return 1;
#endif
  return t.exit();
}
