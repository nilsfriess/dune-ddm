#pragma once

#include "ddm/logger.hh"
#include "ddm/mat/mat.hh"
#include "ddm/prec/prec.hh"
#include "ddm/solver/solver.hh"
#include "scalar_product.hh"

#include <dune/common/parametertree.hh>
#include <dune/istl/solver.hh>
#include <memory>
#include <utility>

namespace ddm {
namespace detail {
/// DUNE ISTL's LoopSolver with a damping factor: x += damping * P (b - A x). The output and the statistics are those of
/// ISTL's iterative solvers.
template <class X>
class DampedLoopSolver final : public Dune::IterativeSolver<X, X> {
  using Base = Dune::IterativeSolver<X, X>;
  using Iteration = typename Base::template Iteration<unsigned int>;

public:
  using typename Base::real_type;
  using typename Base::scalar_real_type;
  using Base::apply;

  DampedLoopSolver(std::shared_ptr<const Dune::LinearOperator<X, X>> op, std::shared_ptr<const Dune::ScalarProduct<X>> sp, std::shared_ptr<Dune::Preconditioner<X, X>> prec,
                   scalar_real_type damping, scalar_real_type reduction, int maxit, int verbose)
      : Base(std::move(op), std::move(sp), std::move(prec), reduction, maxit, verbose)
      , damping_(damping)
  {
  }

  void apply(X& x, X& b, Dune::InverseOperatorResult& res) override
  {
    Iteration iteration(*this, res);
    this->_prec->pre(x, b);
    this->_op->applyscaleadd(-1, x, b); // b is the residual from here on
    real_type def = this->_sp->norm(b);
    if (iteration.step(0, def)) {
      this->_prec->post(x);
      return;
    }
    X v(x);
    for (int i = 1; i <= this->_maxit; ++i) {
      v = 0;
      this->_prec->apply(v, b);
      v *= damping_;
      x += v;
      this->_op->applyscaleadd(-1, v, b);
      def = this->_sp->norm(b);
      if (iteration.step(i, def)) break;
    }
    this->_prec->post(x);
  }

private:
  scalar_real_type damping_;
};
} // namespace detail

/** Preconditioned Richardson iteration x_{k+1} = x_k + damping * P (b - A x_k). The reduction is in the norm of the
 *  residual b - A x, as for flexible GMRES. Without the acceleration of a Krylov method, its mean reduction per
 *  iteration shows how well the preconditioner alone contracts the error: for large iteration counts, it tends to the
 *  spectral radius of I - damping * P A. Additive preconditioners (e.g. SchwarzPrec with variant additive) need a
 *  damping below 1 to converge, the restricted variant with the deflated coarse correction converges without.
 *
 *  @config `type = richardson`, in addition to the keys of all solvers (see Solver)
 *  - `damping`: the factor of the correction (default 1)
 *
 *  @ingroup solvers
 */
template <class T>
class RichardsonSolver final : public Solver<T> {
  using DuneSolver = detail::DampedLoopSolver<Vec<T>>;

public:
  RichardsonSolver(const Dune::ParameterTree& config, std::shared_ptr<const Mat<T>> A, std::shared_ptr<Prec<T>> P)
      : Solver<T>(config, std::move(A), std::move(P))
      , damping_(config.get("damping", 1.))
      , solve_event_(Logger::get().registerOrGetEvent("Richardson", "solve"))
  {
    DDM_CHECK(this->prec() != nullptr, "richardson: needs a preconditioner");
    DDM_CHECK(damping_ > 0, "richardson: damping must be positive, got {}", damping_);
    std::shared_ptr<Dune::ScalarProduct<Vec<T>>> sp;
    if (this->mat()->sequential()) sp = std::make_shared<Dune::ScalarProduct<Vec<T>>>();
    else sp = std::make_shared<ConsistentScalarProduct<T>>(this->mat()->communication());
    solver_ = std::make_unique<DuneSolver>(this->mat(), sp, this->prec(), damping_, this->reduction(), this->maxit(), this->verbosity());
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
    logger::info("Richardson solver");
    logger::info("Damping: {}", damping_);
  }

  double damping_;
  std::unique_ptr<DuneSolver> solver_;
  Logger::Event* solve_event_;
};
} // namespace ddm
