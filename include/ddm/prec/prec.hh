#pragma once

#include "ddm/backend_id.hh"
#include "ddm/check.hh"
#include "ddm/index.hh"
#include "ddm/mat/mat.hh"
#include "ddm/multivec/multivec.hh"
#include "ddm/registry.hh"
#include "ddm/vec/vec.hh"

#include <dune/common/parametertree.hh>
#include <dune/istl/preconditioner.hh>
#include <dune/istl/solvercategory.hh>
#include <memory>
#include <string>
#include <string_view>
#include <utility>

namespace ddm {
/** Base class of all preconditioners: applies the inverse of an approximation P of the matrix A.
 *
 *  A preconditioner is created with create_prec() from a config whose `type` key names the implementation, e.g.
 *  `schwarz` for SchwarzPrec. It is also an ISTL preconditioner, so it can be passed to ISTL's solvers.
 *
 *  To add a preconditioner, derive from this class, implement do_apply(), do_update() and do_info(), and register a
 *  factory with register_prec(). The public functions check their arguments before they call the implementation.
 *
 *  @ingroup precs
 */
template <class T>
class Prec : public Dune::Preconditioner<Vec<T>, Vec<T>> {
public:
  using value_type = T; ///< the scalar type

  virtual ~Prec() = default;
  Prec(const Prec&) = delete;
  Prec& operator=(const Prec&) = delete;

  /// Does nothing, for ISTL's solvers
  void pre(Vec<T>&, Vec<T>&) override {}
  /// Does nothing, for ISTL's solvers
  void post(Vec<T>&) override {}

  /// The ISTL solver category: sequential by default, parallel implementations override this
  Dune::SolverCategory::Category category() const override
  {
    return Dune::SolverCategory::sequential;
  }

  /// `z = P^{-1} r`. `z` and `r` must be distinct.
  void apply(Vec<T>& z, const Vec<T>& r) final
  {
    check_apply_args(z.multivec(), r.multivec(), "apply()");
    do_apply(z, r);
  }

  /// `Z = P^{-1} R`, column by column
  void apply(MultiVec<T>& Z, const MultiVec<T>& R)
  {
    check_apply_args(Z, R, "apply()");
    do_apply_multi(Z, R);
  }

  /// `z = P^{-T} r`. Not every preconditioner supports this, the others throw.
  void apply_transposed(Vec<T>& z, const Vec<T>& r)
  {
    check_apply_args(z.multivec(), r.multivec(), "apply_transposed()");
    do_apply_transposed(z, r);
  }

  /// `Z = P^{-T} R`, column by column. Not every preconditioner supports this, the others throw.
  void apply_transposed(MultiVec<T>& Z, const MultiVec<T>& R)
  {
    check_apply_args(Z, R, "apply_transposed()");
    do_apply_transposed_multi(Z, R);
  }

  /// Recomputes the preconditioner after the values (but not the pattern) of the matrix changed
  void update()
  {
    DDM_CHECK(A_->is_assembled(), "prec: update() called with unassembled matrix");
    do_update();
  }

  /// The matrix A that the preconditioner approximates
  const std::shared_ptr<const Mat<T>>& mat() const
  {
    return A_;
  }

  /// Prints the type and the settings of the preconditioner
  void info() const
  {
    do_info();
  }

protected:
  /// `A` must be square
  explicit Prec(std::shared_ptr<const Mat<T>> A)
      : A_(std::move(A))
  {
    DDM_CHECK(A_ != nullptr, "prec: matrix is nullptr");
    DDM_CHECK(A_->rows() == A_->cols(), "prec: matrix must be square, but is {}x{}", A_->rows(), A_->cols());
  }

private:
  // Also used for the transposed applications, which is only correct because the matrix is square (see the
  // constructor)
  void check_apply_args(const MultiVec<T>& z, const MultiVec<T>& r, std::string_view op) const
  {
    DDM_CHECK(!r.overlaps(z), "prec: {} requires distinct vectors r and z", op);
    DDM_CHECK(r.cols() == z.cols(), "prec: {} requires multivectors with the same number of columns, but r has {} and z has {}", op, r.cols(), z.cols());
    DDM_CHECK(r.rows() == A_->rows() && z.rows() == A_->rows(), "prec: {} size mismatch, matrix is {}x{}, but r has size {} and z has size {}", op, A_->rows(), A_->cols(), r.rows(), z.rows());
    DDM_CHECK(r.backend() == A_->backend() && z.backend() == A_->backend(), "prec: {} backend mismatch, matrix is {}, r is {}, z is {}", op, to_string(A_->backend()), to_string(r.backend()),
              to_string(z.backend()));
  }

  // Calls apply_column(z, r) for every column z of Z and the corresponding column r of R
  template <class F>
  static void for_each_column(MultiVec<T>& Z, const MultiVec<T>& R, F&& apply_column)
  {
    for (Index j = 0; j < R.cols(); ++j) {
      auto z = column(Z, j);
      const auto r = column(R, j);
      apply_column(z, r);
    }
  }

  /// Implements apply() for one vector. Every preconditioner implements this.
  virtual void do_apply(Vec<T>& z, const Vec<T>& r) = 0;

  /// Implements apply() for a multivector. The default applies do_apply() to each column, preconditioners that can do
  /// better override this.
  virtual void do_apply_multi(MultiVec<T>& Z, const MultiVec<T>& R)
  {
    for_each_column(Z, R, [this](Vec<T>& z, const Vec<T>& r) { do_apply(z, r); });
  }

  /// Implements apply_transposed() for one vector. The default throws.
  virtual void do_apply_transposed(Vec<T>&, const Vec<T>&)
  {
    DDM_CHECK(false, "prec: apply_transposed() is not supported by this preconditioner");
  }

  /// Implements apply_transposed() for a multivector. The default applies do_apply_transposed() to each column.
  virtual void do_apply_transposed_multi(MultiVec<T>& Z, const MultiVec<T>& R)
  {
    for_each_column(Z, R, [this](Vec<T>& z, const Vec<T>& r) { do_apply_transposed(z, r); });
  }

  /// Implements update()
  virtual void do_update() = 0;

  /// Implements info()
  virtual void do_info() const = 0;

  std::shared_ptr<const Mat<T>> A_;
};

/// The Registry of the preconditioner types. A factory receives the config and the matrix.
/// @ingroup extending
template <class T>
using PrecRegistry = Registry<std::shared_ptr<Prec<T>>, std::shared_ptr<const Mat<T>>>;

/// Registers a preconditioner type that works for any backend
/// @ingroup extending
template <class T>
void register_prec(std::string name, typename PrecRegistry<T>::Factory factory)
{
  PrecRegistry<T>::instance().add(std::move(name), std::move(factory));
}

/** Registers a preconditioner type that is only used for matrices of the given backend. It takes precedence over one
 *  with the same name that is registered for any backend.
 *
 *  @ingroup extending
 */
template <class T>
void register_prec(std::string name, BackendId backend, typename PrecRegistry<T>::Factory factory)
{
  PrecRegistry<T>::instance().add(std::move(name), backend, std::move(factory));
}

/** Sets the package of the preconditioner types `lu` and `cholesky`, the exact solvers of all subproblems whose
 *  preconditioner type is not configured (see create_subproblem_solver()).
 *
 *  | `package`   | `lu`                                  | `cholesky`      |
 *  |-------------|---------------------------------------|-----------------|
 *  | empty       | UMFPACKPrec (float: STRUMPACK if found) | CholmodPrec   |
 *  | `umfpack`   | UMFPACKPrec                           | default         |
 *  | `strumpack` | StrumpackPrec                         | default         |
 *  | `cholmod`   | default                               | CholmodPrec     |
 *  | `pardiso`   | PardisoLU                             | PardisoCholesky |
 *
 *  Throws if the package is unknown or dune-ddm was built without it. The factorizations get the config of the `lu` or
 *  `cholesky` they stand for. Not thread-safe: set it before creating preconditioners, e.g. with the option
 *  `default_direct_solver` of the examples.
 *
 *  @ingroup lu
 */
void set_default_direct_solver(std::string package);

/// The package set with set_default_direct_solver(), empty if none was set
/// @ingroup lu
const std::string& default_direct_solver();

/** Creates the preconditioner of type `config["type"]` for the matrix `A`.
 *
 *  The type defaults to `none`, i.e. no preconditioning. The preconditioner reads its own options from `config`. If a
 *  type is registered for the backend of `A` (see register_prec()), that implementation is used.
 *
 *  @ingroup precs
 */
template <class T>
std::shared_ptr<Prec<T>> create_prec(const Dune::ParameterTree& config, std::shared_ptr<const Mat<T>> A)
{
  initialize();
  DDM_CHECK(A != nullptr, "prec: matrix is nullptr");
  const auto backend = A->backend(); // before A is moved into the argument list
  return PrecRegistry<T>::instance().create_for_backend("prec", config, "none", backend, std::move(A));
}
} // namespace ddm
