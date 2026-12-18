#pragma once

#include "ddm/check.hh"
#include "ddm/mat/mat.hh"
#include "ddm/multivec/multivec.hh"
#include "ddm/prec/prec.hh"
#include "ddm/solver/solver.hh"
#include "ddm/vec/vec.hh"

#include <memory>

namespace ddm {
/** A solver that applies its preconditioner once: `x = P^{-1} b`, the initial guess is not used.
 *
 *  Usually the preconditioner is a direct solver, e.g. `type = lu`, so that the solve is exact.
 *
 *  @config `type = direct`, only the keys of all solvers (see Solver)
 *
 *  @ingroup solvers
 */
template <class T>
class DirectSolver final : public Solver<T> {
public:
  DirectSolver(const Dune::ParameterTree& config, std::shared_ptr<const Mat<T>> A, std::shared_ptr<Prec<T>> P)
      : Solver<T>(config, std::move(A), std::move(P))
  {
    DDM_CHECK(this->prec() != nullptr, "The DirectSolver class must be used with a preconditioner");
  }

private:
  void do_solve_multi(const MultiVec<T>& b, MultiVec<T>& x) override
  {
    this->prec()->apply(x, b);
  }

  void do_solve_transposed_multi(const MultiVec<T>& b, MultiVec<T>& x) override
  {
    this->prec()->apply_transposed(x, b);
  }

  void do_solve(const Vec<T>& b, Vec<T>& x) override
  {
    this->prec()->apply(x, b);
  }

  void do_solve_transposed(const Vec<T>& b, Vec<T>& x) override
  {
    this->prec()->apply_transposed(x, b);
  }

  void do_info() const override
  {
    logger::info("Direct solver (applies the preconditioner once)");
  }
};
} // namespace ddm
