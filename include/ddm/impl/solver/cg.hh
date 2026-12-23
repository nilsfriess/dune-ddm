#pragma once

#include "ddm/check.hh"
#include "ddm/logger.hh"
#include "ddm/mat/mat.hh"
#include "ddm/prec/prec.hh"
#include "ddm/solver/solver.hh"
#include "scalar_product.hh"

#include <dune/common/parametertree.hh>
#include <dune/istl/solvers.hh>
#include <memory>
#include <utility>

namespace ddm {
/** Preconditioned conjugate gradients, with ISTL's CGSolver. Needs a symmetric (Hermitian) positive definite matrix and
 *  preconditioner, e.g. TwoLevelSchwarzPrec with `fine.variant = additive` and `coarse_mode = additive`. The reduction is
 *  in the norm of the residual b - A x, as for flexible GMRES.
 *
 *  @config `type = cg`, in addition to the keys of all solvers (see Solver)
 *  - `condition_estimate`: estimate the condition number of the preconditioned matrix from the CG coefficients, and print
 *                          it if verbosity > 0 (default false). ISTL needs ARPACK++ for this, without it, it only warns
 *
 *  @ingroup solvers
 */
template <class T>
class CGSolver final : public Solver<T> {
  using DuneSolver = Dune::CGSolver<Vec<T>>;

public:
  CGSolver(const Dune::ParameterTree& config, std::shared_ptr<const Mat<T>> A, std::shared_ptr<Prec<T>> P)
      : Solver<T>(config, std::move(A), std::move(P))
      , solve_event_(Logger::get().registerOrGetEvent("CG", "solve"))
  {
    DDM_CHECK(this->prec() != nullptr, "cg: needs a preconditioner");
    std::shared_ptr<Dune::ScalarProduct<Vec<T>>> sp;
    if (this->mat()->sequential()) sp = std::make_shared<Dune::ScalarProduct<Vec<T>>>();
    else sp = std::make_shared<ConsistentScalarProduct<T>>(this->mat()->communication());

    condition_estimate_ = config.get("condition_estimate", false);
    solver_ = std::make_unique<DuneSolver>(this->mat(), sp, this->prec(), this->reduction(), this->maxit(), this->verbosity(), condition_estimate_);
  }

private:
  void do_solve(const Vec<T>& b, Vec<T>& x) override
  {
    Logger::ScopedLog sl{solve_event_};
    Vec<T> bcopy = b; // Dune solvers don't take b as const
    Dune::InverseOperatorResult res;
    solver_->apply(x, bcopy, res);
    this->set_result({.iterations = res.iterations, .converged = res.converged, .reduction = res.reduction, .rate = res.conv_rate, .elapsed = res.elapsed});
  }

  void do_info() const override
  {
    logger::info("CG solver (using DUNE ISTL's CGSolver)");
    logger::info("Condition estimate: {}", condition_estimate_);
  }

  std::unique_ptr<DuneSolver> solver_;
  Logger::Event* solve_event_;
  bool condition_estimate_;
};
} // namespace ddm
