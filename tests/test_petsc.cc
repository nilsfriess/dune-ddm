// Unit tests of the PETSc preconditioner on a sequential matrix: PETSc's LU and Jacobi against the ones of dune-ddm,
// also after update(). The default PC of PETSc is ILU(0), which differs from both, so they also show that the options
// reach PETSc.

#include "ddm/mat/mat.hh"
#include "ddm/mat/pattern.hh"
#include "ddm/petsc.hh"
#include "ddm/prec/prec.hh"
#include "test_helpers.hh"

#include <dune/common/parallel/mpihelper.hh>
#include <dune/common/parametertree.hh>
#include <dune/common/test/testsuite.hh>
#include <memory>
#include <span>
#include <string>

namespace {
using namespace ddm;
using namespace ddm::test;
using Dune::TestSuite;

// A nonsymmetric matrix on an n x n grid: the 5-point Laplacian plus an upwind convection term in x, so that a
// transposed copy would show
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
  auto r = A.create_range_vector();
  from_eigen(r, Vector<double>(random_matrix<double>(r.size(), 1, 1)));
  auto z = A.create_domain_vector();
  auto w = A.create_domain_vector();
  P.apply(z, r);
  Q.apply(w, r);
  return approx(to_eigen(z), to_eigen(w));
}

// PETSc's pc_type `pc_type` against dune-ddm's preconditioner `ddm_type`, before and after update() with a shifted
// diagonal
TestSuite test_against(const std::string& pc_type, const std::string& ddm_type)
{
  TestSuite t(pc_type);
  auto A = convection_diffusion(8);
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
} // namespace

int main(int argc, char** argv)
{
  Dune::MPIHelper::instance(argc, argv);
  if (PetscInitialize(&argc, &argv, nullptr, nullptr) != PETSC_SUCCESS) return 1;

  TestSuite t;
  t.subTest(test_against("lu", "lu"));
  t.subTest(test_against("jacobi", "jacobi"));

  // The preconditioners are destroyed by now, PETSc objects must not outlive PetscFinalize()
  if (PetscFinalize() != PETSC_SUCCESS) return 1;
  return t.exit();
}
