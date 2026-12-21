#pragma once

#include "ddm/backend_id.hh"
#include "ddm/check.hh"
#include "ddm/logger.hh"
#include "ddm/mat/mat.hh"
#include "ddm/multivec/multivec.hh"
#include "ddm/prec/prec.hh"
#include "ddm/registry.hh"
#include "ddm/vec/vec.hh"

#include <dune/common/exceptions.hh>
#include <dune/common/parametertree.hh>
#include <memory>
#include <string>
#include <string_view>
#include <utility>

namespace ddm {
/** Base class of all solvers of a linear system A x = b.
 *
 *  A solver is created with create_solver() from a config whose `type` key names the implementation, e.g. `gmres` for
 *  GMResSolver, together with the matrix and an optional preconditioner.
 *
 *  @config all solvers, e.g. the subtree `solver`
 *  - `reduction`: relative reduction of the residual norm at which an iterative solver stops (default 1e-8)
 *  - `maxit`:     maximum number of iterations (default 5000)
 *  - `verbosity`: output level of an iterative solver, only used on rank 0 (default 0)
 *  - `info`:      call info() before every solve (default false)
 *
 *  To add a solver, derive from this class, implement do_solve() and do_info(), and register a factory with
 *  register_solver(). The public functions check their arguments before they call the implementation.
 *
 *  @ingroup solvers
 */
template <class T>
class Solver {
public:
  using value_type = T; ///< the scalar type

  virtual ~Solver() = default;
  Solver(const Solver&) = delete;
  Solver& operator=(const Solver&) = delete;

  /// Statistics of the last solve() with a single right-hand side. Iterative solvers set them, the others keep the
  /// defaults.
  struct Result {
    int iterations = 0;    ///< the number of iterations
    bool converged = true; ///< whether the solver reached the reduction
    double reduction = 0; ///< reduction of the residual norm, in the norm the solver uses
    double rate = 0;      ///< mean reduction per iteration
    double elapsed = 0;   ///< in seconds
  };
  /// The statistics of the last solve() with a single right-hand side
  const Result& last_result() const { return result_; }

  /// Solves `A x = b`, `x` is used as the initial guess
  void solve(const Vec<T>& b, Vec<T>& x)
  {
    check_solve_args(b.multivec(), x.multivec(), "solve()");
    if (info_) info();
    do_solve(b, x);
  }

  /// Solves `A X = B` column by column, `X` is used as the initial guess
  void solve(const MultiVec<T>& B, MultiVec<T>& X)
  {
    check_solve_args(B, X, "solve()");
    if (info_) info();
    do_solve_multi(B, X);
  }

  /// Solves `A^T x = b`, `x` is used as the initial guess. Not every solver supports this, the others throw.
  void solve_transposed(const Vec<T>& b, Vec<T>& x)
  {
    check_solve_args(b.multivec(), x.multivec(), "solve_transposed()");
    if (info_) info();
    do_solve_transposed(b, x);
  }

  /// Solves `A^T X = B` column by column, `X` is used as the initial guess. Not every solver supports this, the others
  /// throw.
  void solve_transposed(const MultiVec<T>& B, MultiVec<T>& X)
  {
    check_solve_args(B, X, "solve_transposed()");
    if (info_) info();
    do_solve_transposed_multi(B, X);
  }

  /// The system matrix A
  const std::shared_ptr<const Mat<T>>& mat() const
  {
    return A_;
  }

  /// The preconditioner, `nullptr` if the solver is unpreconditioned
  const std::shared_ptr<Prec<T>>& prec() const
  {
    return P_;
  }

  /// Prints information about the solver, the preconditioner and the system matrix on rank 0. Called before every
  /// solve if the config sets `info = true`.
  void info() const
  {
    logger::info("Linear solver info (only info on rank 0 is printed)");
    {
      logger::increase_indent();
      logger::info("General solver info");
      {
        logger::increase_indent();
        logger::info("Reduction:       {}", reduction());
        logger::info("Max. iterations: {}", maxit());
        logger::info("Verbosity:       {}", verbosity());
        logger::decrease_indent();
      }
      logger::info("Specific solver info");
      {
        logger::increase_indent();
        do_info();
        logger::decrease_indent();
      }
      logger::info("Preconditioner info");
      {
        logger::increase_indent();
        if (this->prec()) this->prec()->info();
        else logger::info("no preconditioner used");
        logger::decrease_indent();
      }
      logger::info("System matrix info");
      {
        logger::increase_indent();
        this->mat()->info();
        logger::decrease_indent();
      }
      logger::decrease_indent();
    }
  }

  /// The config value `reduction`: the relative reduction of the residual norm at which an iterative solver stops
  double reduction() const
  {
    return reduction_;
  }
  /// The config value `maxit`: the maximum number of iterations
  int maxit() const
  {
    return maxit_;
  }
  /// The config value `verbosity` on rank 0, 0 on the other ranks
  int verbosity() const
  {
    return verbosity_;
  }

protected:
  /// Reads the config values of all solvers (see the class description). `A` must be square, `P` may be `nullptr`.
  Solver(const Dune::ParameterTree& config, std::shared_ptr<const Mat<T>> A, std::shared_ptr<Prec<T>> P)
      : A_(std::move(A))
      , P_(std::move(P))
  {
    DDM_CHECK(A_ != nullptr, "solver: matrix is nullptr");
    DDM_CHECK(A_->rows() == A_->cols(), "solver: matrix must be square, but is {}x{}", A_->rows(), A_->cols());
    if (P_) DDM_CHECK(P_->mat()->rows() == A_->rows(), "solver: preconditioner size {} does not match matrix size {}", P_->mat()->rows(), A_->rows());

    info_ = config.get("info", false);
    reduction_ = config.get("reduction", 1e-8);
    maxit_ = config.get("maxit", 5000);
    verbosity_ = config.get("verbosity", 0);
    if (!this->mat()->sequential() && this->mat()->communication()->rank() != 0) verbosity_ = 0;
  }

  /// For implementations: stores the statistics of a solve, see last_result()
  void set_result(const Result& result) { result_ = result; }

private:
  // Also used for the transposed solves, which is only correct because the matrix is square (see the constructor)
  void check_solve_args(const MultiVec<T>& b, const MultiVec<T>& x, std::string_view op) const
  {
    DDM_CHECK(!b.overlaps(x), "solver: {} requires distinct vectors b and x", op);
    DDM_CHECK(b.cols() == x.cols(), "solver: {} requires multivectors with the same number of columns, but b has {} and x has {}", op, b.cols(), x.cols());
    DDM_CHECK(A_->is_assembled(), "solver: {} called with unassembled matrix", op);
    DDM_CHECK(b.rows() == A_->rows() && x.rows() == A_->cols(), "solver: {} size mismatch, matrix is {}x{}, but b has size {} and x has size {}", op, A_->rows(), A_->cols(), b.rows(), x.rows());
    DDM_CHECK(b.backend() == A_->backend() && x.backend() == A_->backend(), "solver: {} backend mismatch, matrix is {}, b is {}, x is {}", op, to_string(A_->backend()), to_string(b.backend()),
              to_string(x.backend()));
  }

  // Calls solve_column(b, x) for every column b of B and the corresponding column x of X
  template <class F>
  static void for_each_column(const MultiVec<T>& B, MultiVec<T>& X, F&& solve_column)
  {
    for (Index j = 0; j < B.cols(); ++j) {
      const auto b = column(B, j);
      auto x = column(X, j);
      solve_column(b, x);
    }
  }

  /// Implements solve() for one vector. Every solver implements this.
  virtual void do_solve(const Vec<T>& b, Vec<T>& x) = 0;

  /// Implements solve() for a multivector. The default applies do_solve() to each column, solvers that can do better
  /// override this.
  virtual void do_solve_multi(const MultiVec<T>& B, MultiVec<T>& X)
  {
    for_each_column(B, X, [this](const Vec<T>& b, Vec<T>& x) { do_solve(b, x); });
  }

  /// Implements solve_transposed() for one vector. The default throws.
  virtual void do_solve_transposed(const Vec<T>&, Vec<T>&) { DDM_CHECK(false, "solver: solve_transposed() is not supported by this solver"); }

  /// Implements solve_transposed() for a multivector. The default applies do_solve_transposed() to each column.
  virtual void do_solve_transposed_multi(const MultiVec<T>& B, MultiVec<T>& X)
  {
    for_each_column(B, X, [this](const Vec<T>& b, Vec<T>& x) { do_solve_transposed(b, x); });
  }

  /// Implements the part of info() that is specific to the solver
  virtual void do_info() const = 0;

  std::shared_ptr<const Mat<T>> A_;
  std::shared_ptr<Prec<T>> P_;

  bool info_; // Call info() on each solve
  Result result_;

  // Solver parameter that (probably) every solver needs
  double reduction_;
  int maxit_;
  int verbosity_;
};

/// The Registry of the solver types. A factory receives the config, the matrix and the preconditioner.
/// @ingroup extending
template <class T>
using SolverRegistry = Registry<std::shared_ptr<Solver<T>>, std::shared_ptr<const Mat<T>>, std::shared_ptr<Prec<T>>>;

/// Registers a solver type that works for any backend
/// @ingroup extending
template <class T>
void register_solver(std::string name, typename SolverRegistry<T>::Factory factory)
{
  SolverRegistry<T>::instance().add(std::move(name), std::move(factory));
}

/** Registers a solver type that is only used for matrices of the given backend. It takes precedence over one with the
 *  same name that is registered for any backend.
 *
 *  @ingroup extending
 */
template <class T>
void register_solver(std::string name, BackendId backend, typename SolverRegistry<T>::Factory factory)
{
  SolverRegistry<T>::instance().add(std::move(name), backend, std::move(factory));
}

/** Creates the solver of type `config["type"]` for the matrix `A` and the preconditioner `P`.
 *
 *  The type defaults to `gmres`. `P` may be `nullptr` for an unpreconditioned solver, and is usually made with
 *  create_prec(). The solver reads its own options from `config`, see Solver for those of all solvers.
 *
 *  @ingroup solvers
 */
template <class T>
std::shared_ptr<Solver<T>> create_solver(const Dune::ParameterTree& config, std::shared_ptr<const Mat<T>> A, std::shared_ptr<Prec<T>> P = nullptr)
{
  initialize();
  DDM_CHECK(A != nullptr, "solver: matrix is nullptr");
  const auto backend = A->backend(); // before A is moved into the argument list
  return SolverRegistry<T>::instance().create_for_backend("solver", config, "gmres", backend, std::move(A), std::move(P));
}

/** Creates the solver for a subproblem (a subdomain or coarse problem) from the config of the solver and of its
 *  preconditioner.
 *
 *  Unlike create_solver(), the default is an exact solve: the solver type defaults to `direct`. If the solver is
 *  `direct`, the preconditioner type defaults to
 *  - `cholesky` if `A` is declared Hermitian (see Mat::set_hermitian()). If that fails, e.g. because `A` is not
 *    positive definite, this logs a warning and uses `lu`
 *  - `lu` otherwise
 *
 *  set_default_direct_solver() chooses the package behind both types.
 *
 *  @ingroup solvers
 */
template <class T>
std::shared_ptr<Solver<T>> create_subproblem_solver(const Dune::ParameterTree& solver_config, const Dune::ParameterTree& prec_config, std::shared_ptr<const Mat<T>> A)
{
  auto solver = solver_config;
  if (!solver.hasKey("type")) solver["type"] = "direct";

  auto prec = prec_config;
  if (!prec.hasKey("type") && solver["type"] == "direct") {
    DDM_CHECK(A != nullptr, "solver: matrix is nullptr");
    if (A->hermitian()) {
      prec["type"] = "cholesky";
      try {
        return create_solver<T>(solver, A, create_prec<T>(prec, A));
      }
      catch (const Dune::Exception& e) {
        logger::warn_all("subproblem solver: the Cholesky factorization of a matrix of size {} failed, using LU instead (set the preconditioner type to lu to skip Cholesky): {}", A->rows(), e.what());
      }
    }
    prec["type"] = "lu";
  }

  auto P = create_prec<T>(prec, A);
  return create_solver<T>(solver, std::move(A), std::move(P));
}
} // namespace ddm
