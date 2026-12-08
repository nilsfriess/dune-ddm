#pragma once

#include "ddm/mat/mat.hh"
#include "ddm/prec/prec.hh"
#include "ddm/solver/solver.hh"
#include "ddm/logger.hh"
#include "scalar_product.hh"

#include <dune/common/parametertree.hh>
#include <dune/istl/solvers.hh>
#include <memory>
#include <utility>

namespace ddm {
/** Restarted GMRES (solver type gmres), or with flexible = true restarted flexible GMRES (solver type fgmres). GMRES is
 *  left preconditioned and minimises the preconditioned residual, FGMRES is right preconditioned and minimises the
 *  residual itself; it also allows a preconditioner that changes from one application to the next (e.g. one with
 *  inner iterative solves, see BlockTriangularPrec). The reduction is in the norm of the residual each one minimises.
 *
 *  Config: restart (default 30), and the options of Solver
 */
template <class T>
class GMResSolver final : public Solver<T> {
  using DuneSolver = Dune::RestartedGMResSolver<Vec<T>, Vec<T>>;
  using DuneFlexibleSolver = Dune::RestartedFlexibleGMResSolver<Vec<T>, Vec<T>>;

public:
  GMResSolver(const Dune::ParameterTree& config, std::shared_ptr<const Mat<T>> A, std::shared_ptr<Prec<T>> P, bool flexible = false)
      : Solver<T>(config, std::move(A), std::move(P))
      , solve_event_(Logger::get().registerOrGetEvent("GMRES", "solve"))
      , flexible_(flexible)
  {
    std::shared_ptr<Dune::ScalarProduct<Vec<T>>> sp;
    if (this->mat()->sequential()) sp = std::make_shared<Dune::ScalarProduct<Vec<T>>>();
    else sp = std::make_shared<ConsistentScalarProduct<T>>(this->mat()->communication());

    restart_ = config.get("restart", 30);
    if (flexible_) solver = std::make_unique<DuneFlexibleSolver>(this->mat(), sp, this->prec(), this->reduction(), restart_, this->maxit(), this->verbosity());
    else solver = std::make_unique<DuneSolver>(this->mat(), sp, this->prec(), this->reduction(), restart_, this->maxit(), this->verbosity());
  }

private:
  void do_solve(const Vec<T>& b, Vec<T>& x) override
  {
    Logger::ScopedLog sl{solve_event_};
    Vec<T> bcopy = b; // Dune solvers don't take b as const, so we have to copy here...
    Dune::InverseOperatorResult res;
    solver->apply(x, bcopy, res);
    this->set_result({.iterations = res.iterations, .converged = res.converged, .reduction = res.reduction, .rate = res.conv_rate, .elapsed = res.elapsed});
  }

  void do_info() const override
  {
    if (flexible_) logger::info("Flexible GMRes solver (using DUNE ISTL's RestartedFlexibleGMResSolver)");
    else logger::info("GMRes solver (using DUNE ISTL's RestartedGMResSolver)");
    logger::info("Restart: {}", restart_);
  }

  std::unique_ptr<DuneSolver> solver;
  Logger::Event* solve_event_;
  bool flexible_;
  int restart_;
};
} // namespace ddm
