#pragma once

#include "ddm/backend_id.hh"
#include "ddm/check.hh"
#include "ddm/impl/multivec/istlmultivec.hh"
#include "ddm/index.hh"
#include "ddm/mat/local_mat.hh"
#include "ddm/mat/pattern.hh"

#include <algorithm>
#include <array>
#include <cstddef>
#include <dune/istl/experimental/bcrsmatrix.hh>
#include <memory>
#include <span>
#include <type_traits>

namespace ddm {
template <class T>
class IstlMat;

/// The ISTL matrix behind `A`. Only valid if `A.backend()` is BackendId::istl.
/// @ingroup istl_backend
template <class T>
IstlMat<T>& as_istl(LocalMat<T>& A)
{
  return static_cast<IstlMat<T>&>(A);
}

/// The ISTL matrix behind `A`. Only valid if `A.backend()` is BackendId::istl.
/// @ingroup istl_backend
template <class T>
const IstlMat<T>& as_istl(const LocalMat<T>& A)
{
  return static_cast<const IstlMat<T>&>(A);
}

/** The local matrix of the ISTL backend: an ISTL BCRSMatrix in host memory that shares the pattern.
 *
 *  @config `type = istl` in the config of a matrix (the default), only the keys of Mat
 *
 *  @ingroup istl_backend
 */
template <class T>
class IstlMat final : public LocalMat<T> {
public:
  using Native = Dune::Experimental::BCRSMatrix<T, std::make_unsigned_t<Index>>;

  explicit IstlMat(const Dune::ParameterTree& config, const Pattern& pattern)
      : LocalMat<T>(config, pattern)
      , A_(pattern.ranges())
  {
  }

  Index rows() const override
  {
    return static_cast<Index>(A_.N());
  }

  Index cols() const override
  {
    return static_cast<Index>(A_.M());
  }

  BackendId backend() const override
  {
    return BackendId::istl;
  }

  Vec<T> create_domain_vector() const override
  {
    return Vec<T>(std::make_unique<IstlMultiVec<T>>(cols(), 1));
  }

  Vec<T> create_range_vector() const override
  {
    return Vec<T>(std::make_unique<IstlMultiVec<T>>(rows(), 1));
  }

  const Native& native() const
  {
    return A_;
  }

private:
  void do_add_values(std::span<const Index> rows, std::span<const Index> cols, std::span<const T> vals) override
  {
    for (std::size_t r = 0; r < rows.size(); ++r) {
      auto row = A_[static_cast<std::size_t>(rows[r])];
      for (std::size_t c = 0; c < cols.size(); ++c) {
        auto it = row.find(static_cast<std::size_t>(cols[c]));
        DDM_CHECK(it != row.end(), "istl mat: add_values() entry ({}, {}) not in pattern", rows[r], cols[c]);
        *it += vals[r + c * rows.size()];
      }
    }
  }

  /// Does nothing: the values are added to the ISTL matrix in host memory in place
  void do_assemble() override {}

  void do_zero_rows(std::span<const Index> rows, T diag) override
  {
    for (auto i : rows) {
      auto row = A_[static_cast<std::size_t>(i)];
      auto diag_it = row.find(static_cast<std::size_t>(i));
      DDM_CHECK(diag_it != row.end(), "istl mat: zero_rows() diagonal entry ({}, {}) not in pattern", i, i);
      for (auto it = row.begin(); it != row.end(); ++it) *it = T{0};
      *diag_it = diag;
    }
  }

  void do_zero_rows_and_cols(std::span<const Index> idx, T diag) override
  {
    std::vector<bool> zero(A_.N(), false);
    for (auto i : idx) zero[i] = true;

    for (auto ri = A_.begin(); ri != A_.end(); ++ri)
      for (auto ci = ri->begin(); ci != ri->end(); ++ci)
        if (zero[ri.index()] || zero[ci.index()]) *ci = T{0};

    for (auto i : idx) {
      auto row = A_[i];
      auto diag_it = row.find(i);
      DDM_CHECK(diag_it != row.end(), "istl mat: zero_rows_and_cols() diagonal entry ({}, {}) not in pattern", i, i);
      *diag_it = diag;
    }
  }

  void do_mv(const Vec<T>& x, Vec<T>& y) const override
  {
    mv_data(as_istl(x).data().data(), as_istl(y).data().data());
  }

  void do_usmv(T alpha, const Vec<T>& x, Vec<T>& y) const override
  {
    const auto x_data = as_istl(x).data();
    auto y_data = as_istl(y).data();
    for (auto ri = A_.begin(); ri != A_.end(); ++ri) {
      auto& y_i = y_data[ri.index()];
      for (auto ci = ri->begin(); ci != ri->end(); ++ci) y_i += alpha * *ci * x_data[ci.index()];
    }
  }

  // Four columns at a time, so that each row of A is read once for all of them
  void do_spmm(const MultiVec<T>& X, MultiVec<T>& Y) const override
  {
    const T* x = as_istl(X).data().data();
    T* y = as_istl(Y).data().data();
    const std::size_t x_rows = X.rows();
    const std::size_t y_rows = Y.rows();
    const auto cols = static_cast<std::size_t>(X.cols());
    std::size_t j = 0;
    for (; j + 4 <= cols; j += 4) spmm_columns<4>(x + j * x_rows, x_rows, y + j * y_rows, y_rows);
    switch (cols - j) {
    case 3: spmm_columns<3>(x + j * x_rows, x_rows, y + j * y_rows, y_rows); break;
    case 2: spmm_columns<2>(x + j * x_rows, x_rows, y + j * y_rows, y_rows); break;
    case 1: mv_data(x + j * x_rows, y + j * y_rows); break;
    default: break;
    }
  }

  void do_get_diag(Vec<T>& diag) const override
  {
    diag.zero();
    auto istl_diag = as_istl(diag).data();
    for (std::size_t r = 0; r < A_.N(); ++r) {
      auto row = A_[r];
      auto it = row.find(r);
      if (it != row.end()) istl_diag[r] = *it;
    }
  }

  std::unique_ptr<MultiVec<T>> do_create_domain_multivector(Index m) const override
  {
    return std::make_unique<IstlMultiVec<T>>(this->cols(), m);
  }
  std::unique_ptr<MultiVec<T>> do_create_range_multivector(Index m) const override
  {
    return std::make_unique<IstlMultiVec<T>>(this->rows(), m);
  }
  std::shared_ptr<LocalMat<T>> do_create_like(const Dune::ParameterTree& config, const Pattern& pattern) const override
  {
    return std::make_shared<IstlMat<T>>(config, pattern);
  }
  std::shared_ptr<LocalMat<T>> do_clone() const override
  {
    return std::make_shared<IstlMat<T>>(*this);
  }

  HostCsr<T> do_host_csr() const override
  {
    HostCsr<T> csr;
    csr.row_ptr.reserve(A_.N() + 1);
    csr.row_ptr.push_back(0);
    for (auto ri = A_.begin(); ri != A_.end(); ++ri) {
      for (auto ci = ri->begin(); ci != ri->end(); ++ci) {
        csr.cols.push_back(static_cast<Index>(ci.index()));
        csr.values.push_back(*ci);
      }
      csr.row_ptr.push_back(static_cast<Index>(csr.cols.size()));
    }
    return csr;
  }

  void do_info() const override
  {
    logger::info("ISTL matrix of size {}x{}", rows(), cols());
    logger::info("Nonzero entries {}", A_.nonzeroes());
  }

  void do_scale(const Vec<T>& d) override
  {
    const auto d_istl = as_istl(d).data();
    for (auto ri = A_.begin(); ri != A_.end(); ++ri)
      for (auto ci = ri->begin(); ci != ri->end(); ++ci) *ci *= d_istl[ri.index()] * d_istl[ci.index()];
  }

  // y = A x for the entries of a vector or of a column of a multivector
  void mv_data(const T* x, T* y) const
  {
    for (std::size_t i = 0; i < A_.N(); ++i) {
      const auto row = A_[i];
      T y_i{0};
      for (auto ci = row.begin(); ci != row.end(); ++ci) y_i += *ci * x[ci.index()];
      y[i] = y_i;
    }
  }

  // Y = A X for NC columns, where x and y point to the first column of X and Y and their columns are x_rows and y_rows
  // apart
  template <std::size_t NC>
  void spmm_columns(const T* x, std::size_t x_rows, T* y, std::size_t y_rows) const
  {
    for (std::size_t i = 0; i < A_.N(); ++i) {
      const auto row = A_[i];
      std::array<T, NC> y_i{};
      for (auto ci = row.begin(); ci != row.end(); ++ci) {
        const T a = *ci;
        const std::size_t c = ci.index();
        for (std::size_t k = 0; k < NC; ++k) y_i[k] += a * x[k * x_rows + c];
      }
      for (std::size_t k = 0; k < NC; ++k) y[k * y_rows + i] = y_i[k];
    }
  }

  Native A_;
};
} // namespace ddm
