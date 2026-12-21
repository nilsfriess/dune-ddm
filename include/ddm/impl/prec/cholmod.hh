#pragma once

#include "ddm/check.hh"
#include "ddm/impl/mat/istlmat.hh"
#include "ddm/impl/multivec/istlmultivec.hh"
#include "ddm/index.hh"
#include "ddm/logger.hh"
#include "ddm/mat/local_mat.hh"
#include "ddm/mat/mat.hh"
#include "ddm/multivec/multivec.hh"
#include "ddm/prec/prec.hh"
#include "ddm/vec/vec.hh"

#include <algorithm>
#include <cholmod.h>
#include <cstddef>
#include <cstdint>
#include <dune/common/math.hh>
#include <dune/common/parametertree.hh>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace ddm {
/** The sparse Cholesky factorization L L^H of CHOLMOD, for Hermitian (symmetric) positive definite matrices.
 *  Sequential matrices only. CHOLMOD uses BLAS for the dense blocks of a supernodal factorization, and solves for all
 *  columns of a multivector at once.
 *
 *  The matrix must be declared Hermitian (see Mat::set_hermitian()), since CHOLMOD reads only its lower triangle. The
 *  constructor and update() throw if it is not declared Hermitian or not positive definite. Since the matrix is
 *  Hermitian, apply_transposed() is apply().
 *
 *  @config `type = cholmod`
 *  - `ordering`:           the fill-reducing ordering, `auto` (CHOLMOD's default: AMD, and METIS as well if AMD gives
 *                          much fill-in, keeping the better one), `amd`, `metis` or `nesdis` (CHOLMOD's nested
 *                          dissection, based on METIS) (default `auto`, which is AMD for the 2D GenEO eigenproblems
 *                          and METIS for the 3D ones; METIS alone costs more than it saves in 2D, AMD gives twice the
 *                          factorization time in 3D)
 *
 *  @ingroup lu
 */
template <class T>
class CholmodPrec final : public Prec<T> {
  using Real = typename Vec<T>::real_type;
  static constexpr int xtype = std::is_same_v<T, Real> ? CHOLMOD_REAL : CHOLMOD_COMPLEX;
  static constexpr int dtype = std::is_same_v<Real, float> ? CHOLMOD_SINGLE : CHOLMOD_DOUBLE;

public:
  CholmodPrec(const Dune::ParameterTree& config, std::shared_ptr<const Mat<T>> A)
      : Prec<T>(std::move(A))
      , factorize_event_(Logger::get().registerOrGetEvent("CHOLMOD", "factorize"))
      , solve_event_(Logger::get().registerOrGetEvent("CHOLMOD", "solve"))
      , solve_multi_event_(Logger::get().registerOrGetEvent("CHOLMOD", "solve_multi"))
  {
    // TODO(20261126-093233): It should be possible to mark a preconditioner or solver as "sequential" on a higher level
    DDM_CHECK(this->mat()->sequential(), "CHOLMOD is a sequential solver");
    set_ordering(config.get<std::string>("ordering", "auto"));
    do_update();
  }

private:
  void do_apply(Vec<T>& z, const Vec<T>& r) override
  {
    Logger::ScopedLog sl{solve_event_};
    solve(1, as_istl(r).data().data(), as_istl(z).data().data());
  }

  void do_apply_multi(MultiVec<T>& Z, const MultiVec<T>& R) override
  {
    Logger::ScopedLog sl{solve_multi_event_};
    if (R.cols() == 0) return;
    solve(R.cols(), as_istl(R).data().data(), as_istl(Z).data().data());
  }

  void do_apply_transposed(Vec<T>& z, const Vec<T>& r) override
  {
    do_apply(z, r);
  }

  void do_apply_transposed_multi(MultiVec<T>& Z, const MultiVec<T>& R) override
  {
    do_apply_multi(Z, R);
  }

  /// Factorizes the matrix. The first call also analyses it (ordering and symbolic factorization), later ones reuse the
  /// analysis.
  void do_update() override
  {
    Logger::ScopedLog sl{factorize_event_};
    DDM_CHECK(this->mat()->hermitian(), "CHOLMOD: the matrix must be declared Hermitian (symmetric), see Mat::set_hermitian()");
    set_matrix(this->mat()->local());
    if (n_ == 0) return;

    auto A = sparse();
    if (cm_.L == nullptr) {
      cm_.L = cholmod_l_analyze(&A, &cm_.common);
      DDM_CHECK(cm_.L != nullptr, "CHOLMOD: analysis failed with status {} (n = {}, nnz = {})", cm_.common.status, n_, values_.size());
    }
    cholmod_l_factorize(&A, cm_.L, &cm_.common);
    DDM_CHECK(cm_.common.status != CHOLMOD_NOT_POSDEF, "CHOLMOD: the matrix is not positive definite (failed at column {} of {})", cm_.L->minor, n_);
    DDM_CHECK(cm_.common.status == CHOLMOD_OK, "CHOLMOD: factorization failed with status {} (n = {}, nnz = {})", cm_.common.status, n_, values_.size());
    auto& log = Logger::get();
    Logger::DiagnosticScope scope("CHOLMOD");
    logger::debug_all("{}factorized: n={} nnz (lower triangle)={} factor nnz={} flops={:.3e} ordering={} supernodal={}", log.diagnostic_prefix(), n_, values_.size(),
                      cm_.common.lnz, cm_.common.fl, ordering_name(cm_.L->ordering), cm_.L->is_super != 0);
    log.diagnostic("dofs", n_);
    log.diagnostic("factor nnz", cm_.common.lnz);
  }

  void do_info() const override
  {
    logger::info("CHOLMOD solver");
  }

  void set_ordering(const std::string& ordering)
  {
    if (ordering == "auto") return; // CHOLMOD's default, nmethods = 0
    const int method = ordering == "amd" ? CHOLMOD_AMD : ordering == "metis" ? CHOLMOD_METIS : ordering == "nesdis" ? CHOLMOD_NESDIS : -1;
    DDM_CHECK(method >= 0, "CHOLMOD: unknown ordering '{}', expected auto, amd, metis or nesdis", ordering);
    cm_.common.nmethods = 1;
    cm_.common.method[0].ordering = method;
  }

  static const char* ordering_name(int ordering)
  {
    switch (ordering) {
    case CHOLMOD_NATURAL: return "natural";
    case CHOLMOD_GIVEN: return "given";
    case CHOLMOD_AMD: return "amd";
    case CHOLMOD_METIS: return "metis";
    case CHOLMOD_NESDIS: return "nesdis";
    case CHOLMOD_COLAMD: return "colamd";
    default: return "other";
    }
  }

  // Stores the lower triangle of A in CSC form. Column i of it holds the entries A(j, i) = conj(A(i, j)) for j >= i,
  // i.e. the conjugated entries of row i of the upper triangle of the CSR form.
  void set_matrix(const LocalMat<T>& A)
  {
    n_ = A.rows();
    col_ptr_.assign(1, 0);
    row_idx_.clear();
    values_.clear();
    if (n_ == 0) return;

    const auto csr = A.host_csr();
    for (Index i = 0; i < n_; ++i) {
      for (Index k = csr.row_ptr[i]; k < csr.row_ptr[i + 1]; ++k)
        if (csr.cols[k] >= i) {
          row_idx_.push_back(csr.cols[k]);
          values_.push_back(Dune::conjugateComplex(csr.values[k]));
        }
      col_ptr_.push_back(static_cast<std::int64_t>(row_idx_.size()));
    }
  }

  // A view of the matrix of set_matrix() for CHOLMOD
  cholmod_sparse sparse()
  {
    cholmod_sparse A{};
    A.nrow = static_cast<std::size_t>(n_);
    A.ncol = static_cast<std::size_t>(n_);
    A.nzmax = values_.size();
    A.p = col_ptr_.data();
    A.i = row_idx_.data();
    A.x = values_.data();
    A.stype = -1; // only the lower triangle is stored
    A.itype = CHOLMOD_LONG;
    A.xtype = xtype;
    A.dtype = dtype;
    A.sorted = 1;
    A.packed = 1;
    return A;
  }

  // Solves with nrhs right-hand sides, stored one after the other in b, for x
  void solve(Index nrhs, const T* b, T* x)
  {
    if (n_ == 0) return;
    cholmod_dense B{};
    B.nrow = static_cast<std::size_t>(n_);
    B.ncol = static_cast<std::size_t>(nrhs);
    B.nzmax = B.nrow * B.ncol;
    B.d = B.nrow;
    B.x = const_cast<T*>(b); // CHOLMOD does not write to B
    B.xtype = xtype;
    B.dtype = dtype;
    const int ok = cholmod_l_solve2(CHOLMOD_A, cm_.L, &B, nullptr, &cm_.X, nullptr, &cm_.Y, &cm_.E, &cm_.common);
    DDM_CHECK(ok && cm_.common.status == CHOLMOD_OK, "CHOLMOD: solve failed with status {}", cm_.common.status);
    std::copy_n(static_cast<const T*>(cm_.X->x), B.nzmax, x);
  }

  // CHOLMOD's settings and workspace, the factorization, and the solution and workspaces of cholmod_l_solve2(), which
  // it reuses while the number of right-hand sides stays the same. A member of its own, so that they are freed when
  // the constructor throws.
  struct State {
    cholmod_common common{};
    cholmod_factor* L = nullptr;
    cholmod_dense* X = nullptr;
    cholmod_dense* Y = nullptr;
    cholmod_dense* E = nullptr;

    State()
    {
      cholmod_l_start(&common);
      common.print = 0; // the checks of CholmodPrec report the errors
      // L L^H for all matrices. By default, CHOLMOD computes L D L^H without pivoting for very sparse ones, which does not
      // report matrices that are not positive definite
      common.final_ll = 1;
    }
    State(const State&) = delete;
    State& operator=(const State&) = delete;
    ~State()
    {
      cholmod_l_free_dense(&X, &common);
      cholmod_l_free_dense(&Y, &common);
      cholmod_l_free_dense(&E, &common);
      cholmod_l_free_factor(&L, &common);
      cholmod_l_finish(&common);
    }
  };

  Logger::Event* factorize_event_;
  Logger::Event* solve_event_;
  Logger::Event* solve_multi_event_;

  // The lower triangle of the matrix in CSC form, see set_matrix()
  Index n_ = 0;
  std::vector<std::int64_t> col_ptr_;
  std::vector<std::int64_t> row_idx_;
  std::vector<T> values_;

  State cm_;
};
} // namespace ddm
