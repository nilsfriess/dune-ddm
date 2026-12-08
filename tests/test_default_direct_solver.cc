// Tests of set_default_direct_solver(): the preconditioner type "lu", the default of create_subproblem_solver(), stands
// for the type that was set, while an explicitly configured type is kept.

#include "ddm/impl/prec/jacobiprec.hh"
#include "ddm/impl/prec/umfpack.hh"
#include "ddm/index.hh"
#include "ddm/mat/mat.hh"
#include "ddm/mat/pattern.hh"
#include "ddm/prec/prec.hh"
#include "ddm/solver/solver.hh"

#include <algorithm>
#include <dune/common/exceptions.hh>
#include <dune/common/parallel/mpihelper.hh>
#include <dune/common/parametertree.hh>
#include <dune/common/test/testsuite.hh>
#include <memory>
#include <span>

namespace {
using namespace ddm;

// The 1D Laplacian with n rows, sequential
std::shared_ptr<Mat<double>> laplacian(Index n)
{
  Pattern pattern(n, n, 3);
  for (Index i = 0; i < n; ++i)
    for (Index j = std::max<Index>(i - 1, 0); j <= std::min<Index>(i + 1, n - 1); ++j) pattern.add(i, j);
  pattern.finalize();
  auto A = create_mat<double>(Dune::ParameterTree{}, pattern);
  for (Index i = 0; i < n; ++i)
    for (Index j = std::max<Index>(i - 1, 0); j <= std::min<Index>(i + 1, n - 1); ++j) {
      const double v = i == j ? 2.0 : -1.0;
      A->add_values(std::span(&i, 1), std::span(&j, 1), std::span(&v, 1));
    }
  A->assemble();
  return A;
}

// The preconditioner of the default subproblem solver of A, with the preconditioner config prec
template <class P>
bool default_prec_is(const std::shared_ptr<Mat<double>>& A, const Dune::ParameterTree& prec = {})
{
  const auto solver = create_subproblem_solver<double>(Dune::ParameterTree{}, prec, A);
  return dynamic_cast<const P*>(solver->prec().get()) != nullptr;
}
} // namespace

int main(int argc, char** argv)
{
  Dune::MPIHelper::instance(argc, argv);
  Dune::TestSuite t;
  const auto A = laplacian(10);

  t.check(default_direct_solver().empty(), "the default direct solver is not set initially");
  t.check(default_prec_is<UMFPACKPrec<double>>(A), "lu is not UMFPACK by default");

  set_default_direct_solver("jacobi");
  t.check(default_prec_is<JacobiPrec<double>>(A), "lu does not create the type that was set");
  Dune::ParameterTree umfpack;
  umfpack["type"] = "umfpack";
  t.check(default_prec_is<UMFPACKPrec<double>>(A, umfpack), "an explicitly configured type is replaced");

  set_default_direct_solver("");
  t.check(default_prec_is<UMFPACKPrec<double>>(A), "lu is not UMFPACK again after resetting the default");

  bool threw = false;
  try {
    set_default_direct_solver("lu");
  }
  catch (const Dune::InvalidStateException&) {
    threw = true;
  }
  t.check(threw, "setting lu as its own replacement does not throw");
  return t.exit();
}
