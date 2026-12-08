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
template <class T>
class Prec : public Dune::Preconditioner<Vec<T>, Vec<T>> {
public:
  using value_type = T;

  virtual ~Prec() = default;
  Prec(const Prec&) = delete;
  Prec& operator=(const Prec&) = delete;

  void pre(Vec<T>&, Vec<T>&) override {}
  void post(Vec<T>&) override {}

  // Sequential by default, parallel implementations override this
  Dune::SolverCategory::Category category() const override
  {
    return Dune::SolverCategory::sequential;
  }

  // z = P^{-1} r
  void apply(Vec<T>& z, const Vec<T>& r) final
  {
    check_apply_args(z.multivec(), r.multivec(), "apply()");
    do_apply(z, r);
  }

  // Z = P^{-1} R column by column
  void apply(MultiVec<T>& Z, const MultiVec<T>& R)
  {
    check_apply_args(Z, R, "apply()");
    do_apply_multi(Z, R);
  }

  // z = P^{-T} r. Not every preconditioner supports this, the others throw
  void apply_transposed(Vec<T>& z, const Vec<T>& r)
  {
    check_apply_args(z.multivec(), r.multivec(), "apply_transposed()");
    do_apply_transposed(z, r);
  }

  // Z = P^{-T} R column by column. Not every preconditioner supports this, the others throw
  void apply_transposed(MultiVec<T>& Z, const MultiVec<T>& R)
  {
    check_apply_args(Z, R, "apply_transposed()");
    do_apply_transposed_multi(Z, R);
  }

  // Recomputes the preconditioner after the values (but not the pattern) of the matrix changed
  void update()
  {
    DDM_CHECK(A_->is_assembled(), "prec: update() called with unassembled matrix");
    do_update();
  }

  const std::shared_ptr<const Mat<T>>& mat() const
  {
    return A_;
  }

  // Print info about the preconditioner
  void info() const
  {
    do_info();
  }

protected:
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

  // Every preconditioner implements the application to one vector
  virtual void do_apply(Vec<T>& z, const Vec<T>& r) = 0;

  // Preconditioners that can do better than one application per column override this
  virtual void do_apply_multi(MultiVec<T>& Z, const MultiVec<T>& R)
  {
    for_each_column(Z, R, [this](Vec<T>& z, const Vec<T>& r) { do_apply(z, r); });
  }

  virtual void do_apply_transposed(Vec<T>&, const Vec<T>&)
  {
    DDM_CHECK(false, "prec: apply_transposed() is not supported by this preconditioner");
  }

  virtual void do_apply_transposed_multi(MultiVec<T>& Z, const MultiVec<T>& R)
  {
    for_each_column(Z, R, [this](Vec<T>& z, const Vec<T>& r) { do_apply_transposed(z, r); });
  }
  virtual void do_update() = 0;
  virtual void do_info() const = 0;

  std::shared_ptr<const Mat<T>> A_;
};

template <class T>
using PrecRegistry = Registry<std::shared_ptr<Prec<T>>, std::shared_ptr<const Mat<T>>>;

// Registers a prec that works for any backend
template <class T>
void register_prec(std::string name, typename PrecRegistry<T>::Factory factory)
{
  PrecRegistry<T>::instance().add(std::move(name), std::move(factory));
}

// Registers a prec that is only used for matrices of the given backend. It takes precedence over one with the same
// name that is registered for any backend.
template <class T>
void register_prec(std::string name, BackendId backend, typename PrecRegistry<T>::Factory factory)
{
  PrecRegistry<T>::instance().add(std::move(name), backend, std::move(factory));
}

/** Sets the preconditioner type that the type "lu" creates, i.e. the exact solver of all subproblems whose
 *  preconditioner type is not configured (see create_subproblem_solver()): the subdomain, coarse and shift-invert solves
 *  and the blocks of BlockTriangularPrec. Empty (the default) for the LU decomposition of the backend (UMFPACK, STRUMPACK
 *  for float). The solver gets the config of the "lu" it replaces, so its own options can still be set there, e.g.
 *  prec.coarse_space.eigensolver.prec.mtype for PARDISO. Not thread-safe: set it before creating preconditioners, e.g.
 *  from the option default_direct_solver of the examples (see read_config() in examples/run.hh).
 */
void set_default_direct_solver(std::string type);

// The type set with set_default_direct_solver(), empty for the LU decomposition of the backend
const std::string& default_direct_solver();

template <class T>
std::shared_ptr<Prec<T>> create_prec(const Dune::ParameterTree& config, std::shared_ptr<const Mat<T>> A)
{
  initialize();
  DDM_CHECK(A != nullptr, "prec: matrix is nullptr");
  const auto backend = A->backend(); // before A is moved into the argument list
  return PrecRegistry<T>::instance().create_for_backend("prec", config, "none", backend, std::move(A));
}
} // namespace ddm
