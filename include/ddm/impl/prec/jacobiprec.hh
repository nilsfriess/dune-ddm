#pragma once

#include "ddm/mat/mat.hh"
#include "ddm/prec/prec.hh"
#include "ddm/vec/vec.hh"

#include <dune/common/parametertree.hh>
#include <memory>
#include <utility>

namespace ddm {
/** The Jacobi preconditioner: divides by the diagonal of the global matrix, or by 1 where it is zero.
 *
 *  @config `type = jacobi`, no keys
 *
 *  @ingroup precs
 */
template <class T>
class JacobiPrec final : public Prec<T> {
public:
  JacobiPrec(const Dune::ParameterTree& /*config*/, std::shared_ptr<const Mat<T>> A)
      : Prec<T>(std::move(A))
      , diag(this->mat()->create_range_vector())
  {
    do_update();
  }

private:
  void do_apply(Vec<T>& z, const Vec<T>& r) override { r.pointwise_mult(diag, z); }

  void do_update() override
  {
    this->mat()->get_diag(diag);
    auto diag_view = diag.host_view(read_write);
    for (auto& d : diag_view) d = (d == T(0)) ? T(1) : T(1) / d;
  }

  void do_info() const override { logger::info("Jacobi preconditioner"); }

  Vec<T> diag;
};
} // namespace ddm
