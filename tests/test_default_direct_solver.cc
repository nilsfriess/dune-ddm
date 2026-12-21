// Tests of the default solver of create_subproblem_solver(): Cholesky for a matrix that is declared Hermitian, with LU as
// the fallback, and LU otherwise, each from the package set with set_default_direct_solver(). Every solver must solve
// A x = b and A^H x = b.

#include "ddm/impl/prec/cholmod.hh"
#include "ddm/impl/prec/pardiso.hh"
#include "ddm/impl/prec/umfpack.hh"
#include "ddm/index.hh"
#include "ddm/mat/mat.hh"
#include "ddm/mat/pattern.hh"
#include "ddm/prec/prec.hh"
#include "ddm/solver/solver.hh"
#include "ddm/vec/vec.hh"

#include <algorithm>
#include <cmath>
#include <complex>
#include <dune/common/exceptions.hh>
#include <dune/common/math.hh>
#include <dune/common/parallel/mpihelper.hh>
#include <dune/common/parametertree.hh>
#include <dune/common/test/testsuite.hh>
#include <memory>
#include <span>
#include <string>
#include <type_traits>

namespace {
using namespace ddm;

// The sequential tridiagonal matrix with n rows, diag on the diagonal, upper above and lower below it
template <class T>
std::shared_ptr<Mat<T>> tridiagonal(Index n, T lower, T diag, T upper, bool hermitian)
{
  Pattern pattern(n, n, 3);
  for (Index i = 0; i < n; ++i)
    for (Index j = std::max<Index>(i - 1, 0); j <= std::min<Index>(i + 1, n - 1); ++j) pattern.add(i, j);
  pattern.finalize();
  auto A = create_mat<T>(Dune::ParameterTree{}, pattern);
  for (Index i = 0; i < n; ++i)
    for (Index j = std::max<Index>(i - 1, 0); j <= std::min<Index>(i + 1, n - 1); ++j) {
      const T v = i == j ? diag : (j < i ? lower : upper);
      A->add_values(std::span(&i, 1), std::span(&j, 1), std::span(&v, 1));
    }
  A->assemble();
  A->set_hermitian(hermitian);
  return A;
}

// Checks that the default solver of A = tridiagonal(20, lower, diag, upper, hermitian) with the preconditioner config prec
// uses the preconditioner P and solves with A and A^H
template <class P, class T>
void check_solver(Dune::TestSuite& t, const std::string& name, T lower, T diag, T upper, bool hermitian, const Dune::ParameterTree& prec = {})
{
  const auto A = tridiagonal<T>(20, lower, diag, upper, hermitian);
  const auto A_H = tridiagonal<T>(20, Dune::conjugateComplex(upper), Dune::conjugateComplex(diag), Dune::conjugateComplex(lower), hermitian);
  const auto solver = create_subproblem_solver<T>(Dune::ParameterTree{}, prec, A);
  t.check(dynamic_cast<const P*>(solver->prec().get()) != nullptr, name + ": wrong factorization");

  auto [x, b] = A->create_vectors();
  {
    auto view = x.host_view(ddm::write);
    for (Index i = 0; i < A->rows(); ++i) view[i] = T(1.0 + i % 3);
  }
  auto error = A->create_domain_vector();
  A->apply(x, b);
  solver->solve(b, error);
  error -= x;
  t.check(error.two_norm() < 1e-10, name + ": wrong solution");

  A_H->apply(x, b);
  error.zero();
  solver->solve_transposed(b, error);
  error -= x;
  t.check(error.two_norm() < 1e-10, name + ": wrong solution of the transposed system");
}

template <class LU, class Cholesky, class T>
void check_package(Dune::TestSuite& t, const std::string& package)
{
  const T off = std::is_same_v<T, double> ? T(-1) : std::sqrt(T(-1)) * T(0.5) - T(0.5); // not real for complex T
  const std::string name = "`" + package + "`, " + (std::is_same_v<T, double> ? "real" : "complex");
  set_default_direct_solver(package);
  check_solver<LU>(t, name + ", nonsymmetric", T(-1), T(4), T(-2), false);
  check_solver<Cholesky>(t, name + ", positive definite", off, T(4), Dune::conjugateComplex(off), true);
  check_solver<LU>(t, name + ", indefinite", off, T(-4), Dune::conjugateComplex(off), true);
  set_default_direct_solver("");
}

template <class T>
void check_packages(Dune::TestSuite& t)
{
  check_package<UMFPACKPrec<T>, CholmodPrec<T>, T>(t, "");
  check_package<UMFPACKPrec<T>, CholmodPrec<T>, T>(t, "umfpack");
  check_package<UMFPACKPrec<T>, CholmodPrec<T>, T>(t, "cholmod");
#ifdef DUNE_DDM_HAVE_MKL_PARDISO
  check_package<PardisoLU<T>, PardisoCholesky<T>, T>(t, "pardiso");

  // A configured type is kept
  set_default_direct_solver("pardiso");
  Dune::ParameterTree umfpack;
  umfpack["type"] = "umfpack";
  check_solver<UMFPACKPrec<T>>(t, "configured type", T(-1), T(4), T(-1), true, umfpack);
  set_default_direct_solver("");
#endif
}
} // namespace

int main(int argc, char** argv)
{
  Dune::MPIHelper::instance(argc, argv);
  Dune::TestSuite t;
  check_packages<double>(t);
  check_packages<std::complex<double>>(t);

  bool threw = false;
  try {
    set_default_direct_solver("unknown");
  }
  catch (const Dune::InvalidStateException&) {
    threw = true;
  }
  t.check(threw, "an unknown package is accepted");
  t.check(default_direct_solver().empty(), "an unknown package changes the default");
  return t.exit();
}
