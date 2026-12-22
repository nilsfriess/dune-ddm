// Unit tests of the PETSc preconditioner.
// - Sequential matrix: PETSc's LU and Jacobi against the ones of dune-ddm, also after update(). The default PC of PETSc
//   is ILU(0), which differs from both, so they also show that the options reach PETSc.
// - Parallel matrix (a MATIS): PETSc's Jacobi against dune-ddm's, also after update(), and a solve with a tight inner
//   Krylov solver (PCKSP), without a preconditioner and with BDDC, whose result must solve the system.
// - PCHPDDM with our Neumann matrices (hpddm_overlap), if PETSc was built with HPDDM: the two-level method must converge
//   in a few iterations.
// Run on 1, 2 and 4 ranks; with 1 rank the "parallel" matrix is sequential.

#include "ddm/communication.hh"
#include "ddm/communication_nodes.hh"
#include "ddm/mat/mat.hh"
#include "ddm/mat/pattern.hh"
#include "ddm/petsc.hh"
#include "ddm/prec/prec.hh"
#include "ddm/solver/solver.hh"
#include "test_helpers.hh"

#include <array>
#include <cstdint>
#include <dune/common/parallel/mpihelper.hh>
#include <dune/common/parametertree.hh>
#include <dune/common/test/testsuite.hh>
#include <functional>
#include <memory>
#include <mpi.h>
#include <span>
#include <string>
#include <vector>

namespace {
using namespace ddm;
using namespace ddm::test;
using Dune::TestSuite;

// A nonsymmetric sequential matrix on an n x n grid: the 5-point Laplacian plus an upwind convection term in x, so that
// a transposed copy would show
std::shared_ptr<Mat<double>> convection_diffusion(Index n)
{
  const auto idx = [n](Index i, Index j) { return i * n + j; };
  Pattern pattern(n * n, n * n);
  for (Index i = 0; i < n; ++i)
    for (Index j = 0; j < n; ++j) {
      pattern.add(idx(i, j), idx(i, j));
      if (i > 0) pattern.add(idx(i, j), idx(i - 1, j));
      if (i < n - 1) pattern.add(idx(i, j), idx(i + 1, j));
      if (j > 0) pattern.add(idx(i, j), idx(i, j - 1));
      if (j < n - 1) pattern.add(idx(i, j), idx(i, j + 1));
    }
  pattern.finalize();

  auto A = create_mat<double>(Dune::ParameterTree{}, pattern);
  const auto add = [&A](Index row, Index col, double v) { A->add_values(std::span(&row, 1), std::span(&col, 1), std::span(&v, 1)); };
  for (Index i = 0; i < n; ++i)
    for (Index j = 0; j < n; ++j) {
      add(idx(i, j), idx(i, j), 5.0);
      if (i > 0) add(idx(i, j), idx(i - 1, j), -1.0);
      if (i < n - 1) add(idx(i, j), idx(i + 1, j), -1.0);
      if (j > 0) add(idx(i, j), idx(i, j - 1), -2.0);
      if (j < n - 1) add(idx(i, j), idx(i, j + 1), -1.0);
    }
  A->assemble();
  return A;
}

/* A parallel Q1 Laplacian on the unit square with n x n elements and Dirichlet conditions on the left edge, as in
 * test_local_subdomains.cc. The rows of elements are split into strips, one per rank. A rank holds the vertices of its
 * elements, numbered row by row; the owner of a vertex is the lowest rank that holds it.
 */
std::shared_ptr<Mat<double>> parallel_laplacian(int n)
{
  int rank = 0;
  int size = 1;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);

  // The rows of elements [first, last) of this rank, and the vertices of their rows [first, last]
  const int first = rank * n / size;
  const int last = (rank + 1) * n / size;
  const Index N = static_cast<Index>(last - first + 1) * (n + 1);
  const auto row = [&](Index k) { return first + static_cast<int>(k / (n + 1)); };
  const auto col = [&](Index k) { return static_cast<int>(k % (n + 1)); };

  std::vector<CommunicationNodes> nodes(static_cast<std::size_t>(N));
  for (Index k = 0; k < N; ++k)
    nodes[static_cast<std::size_t>(k)] = {.rank = (rank > 0 && row(k) == first) ? rank - 1 : rank, .gid = std::int64_t{row(k)} * (n + 1) + col(k)};
  auto comm = std::make_shared<Communication>(MPI_COMM_WORLD, nodes);

  // The local indices of the vertices of element (ex, ey), counterclockwise from the lower left one
  const auto element = [&](int ex, int ey) {
    const Index k = static_cast<Index>(ey - first) * (n + 1) + ex;
    return std::array<Index, 4>{k, k + 1, k + n + 2, k + n + 1};
  };

  Pattern pattern(N, N, 9);
  for (int ey = first; ey < last; ++ey)
    for (int ex = 0; ex < n; ++ex)
      for (auto i : element(ex, ey))
        for (auto j : element(ex, ey)) pattern.add(i, j);
  pattern.finalize();
  Dune::ParameterTree config;
  config["record_values"] = "true"; // for the Neumann matrices of PCHPDDM
  auto A = create_mat<double>(config, pattern, std::move(comm));

  std::array<double, 16> K{4, -1, -2, -1, -1, 4, -1, -2, -2, -1, 4, -1, -1, -2, -1, 4};
  for (auto& v : K) v /= 6;
  for (int ey = first; ey < last; ++ey)
    for (int ex = 0; ex < n; ++ex) {
      const auto dofs = element(ex, ey);
      A->add_values(dofs, dofs, K);
    }
  A->assemble();

  std::vector<Index> dirichlet;
  for (Index k = 0; k < N; ++k)
    if (col(k) == 0) dirichlet.push_back(k);
  A->zero_rows(dirichlet);
  return A;
}

// A random vector, consistent for a parallel matrix
Vec<double> random_vector(const Mat<double>& A)
{
  auto r = A.create_range_vector();
  from_eigen(r, Vector<double>(random_matrix<double>(r.size(), 1, 1)));
  if (A.communication()) A.communication()->broadcast(r);
  return r;
}

// The config of a preconditioner of PETSc with PC type `pc_type`
Dune::ParameterTree petsc_config(const std::string& pc_type)
{
  Dune::ParameterTree config;
  config["type"] = "petsc";
  config["petsc.pc_type"] = pc_type;
  return config;
}

// Whether `P` and `Q` give the same result for a random vector
bool same_apply(Prec<double>& P, Prec<double>& Q, const Mat<double>& A)
{
  const auto r = random_vector(A);
  auto z = A.create_domain_vector();
  auto w = A.create_domain_vector();
  P.apply(z, r);
  Q.apply(w, r);
  return approx(to_eigen(z), to_eigen(w));
}

// PETSc's pc_type `pc_type` against dune-ddm's preconditioner `ddm_type` on the matrix `A`, before and after update()
// with a shifted diagonal
TestSuite test_against(const std::string& name, const std::string& pc_type, const std::string& ddm_type, std::shared_ptr<Mat<double>> A)
{
  TestSuite t(name);
  Dune::ParameterTree ddm_config;
  ddm_config["type"] = ddm_type;
  auto P = create_prec<double>(petsc_config(pc_type), A);
  auto Q = create_prec<double>(ddm_config, A);
  t.check(same_apply(*P, *Q, *A)) << "differs from " << ddm_type;

  for (Index i = 0; i < A->rows(); ++i) {
    const double one = 1.0;
    A->add_values(std::span(&i, 1), std::span(&i, 1), std::span(&one, 1));
  }
  A->assemble();
  P->update();
  Q->update();
  t.check(same_apply(*P, *Q, *A)) << "differs from " << ddm_type << " after update()";
  return t;
}

// PCKSP with GMRES to a relative residual of 1e-12, preconditioned with the PC type `inner_pc`: the result must solve
// the system with the parallel Laplacian
TestSuite test_solve(const std::string& inner_pc)
{
  TestSuite t("solve with " + inner_pc);
  const auto A = parallel_laplacian(8);
  auto config = petsc_config("ksp");
  config["petsc.ksp_ksp_type"] = "gmres";
  config["petsc.ksp_ksp_rtol"] = "1e-12";
  config["petsc.ksp_ksp_gmres_restart"] = "200";
  config["petsc.ksp_pc_type"] = inner_pc;
  auto P = create_prec<double>(config, A);
  t.check(P->category() == A->category()) << "the solver category differs from the matrix's";

  const auto r = random_vector(*A);
  auto z = A->create_domain_vector();
  P->apply(z, r);
  auto residual = A->create_range_vector();
  A->apply(z, residual);
  residual -= r;
  const auto& comm = *A->communication();
  t.check(comm.norm(residual) <= 1e-10 * comm.norm(r)) << "relative residual " << comm.norm(residual) / comm.norm(r);
  return t;
}

#ifdef PETSC_HAVE_HPDDM
// FGMRES with PCHPDDM, GenEO with the Neumann matrices on the subdomains with `overlap` layers
TestSuite test_hpddm(int overlap)
{
  TestSuite t("hpddm with overlap " + std::to_string(overlap));
  const auto A = parallel_laplacian(16);
  auto config = petsc_config("hpddm");
  config["mat_type"] = "aij";
  config["hpddm_overlap"] = std::to_string(overlap);
  config["petsc.pc_hpddm_levels_1_pc_type"] = "asm";
  config["petsc.pc_hpddm_levels_1_pc_asm_overlap"] = std::to_string(overlap);
  config["petsc.pc_hpddm_levels_1_sub_pc_type"] = "lu";
  config["petsc.pc_hpddm_levels_1_eps_nev"] = "4";
  config["petsc.pc_hpddm_coarse_pc_type"] = "lu";
  auto P = create_prec<double>(config, A);

  Dune::ParameterTree solver_config;
  solver_config["type"] = "fgmres";
  solver_config["reduction"] = "1e-8";
  auto solver = create_solver<double>(solver_config, A, P);
  auto r = random_vector(*A);
  auto z = A->create_domain_vector();
  solver->solve(r, z);
  const auto& result = solver->last_result();
  t.check(result.converged && result.iterations <= 15) << result.iterations << " iterations, reduction " << result.reduction;
  return t;
}
#endif
} // namespace

int main(int argc, char** argv)
{
  const auto& helper = Dune::MPIHelper::instance(argc, argv);
  if (PetscInitialize(&argc, &argv, nullptr, nullptr) != PETSC_SUCCESS) return 1;

  TestSuite t;
  t.subTest(test_against("lu", "lu", "lu", convection_diffusion(8)));
  t.subTest(test_against("jacobi", "jacobi", "jacobi", convection_diffusion(8)));
  t.subTest(test_against("parallel jacobi", "jacobi", "jacobi", parallel_laplacian(8)));
  t.subTest(test_solve("none"));
  if (helper.size() > 1) t.subTest(test_solve("bddc")); // BDDC needs a MATIS
#ifdef PETSC_HAVE_HPDDM
  if (helper.size() > 1)
    for (int overlap : {1, 2}) t.subTest(test_hpddm(overlap));
#endif

  // The preconditioners are destroyed by now, PETSc objects must not outlive PetscFinalize()
  if (PetscFinalize() != PETSC_SUCCESS) return 1;
  return t.exit();
}
