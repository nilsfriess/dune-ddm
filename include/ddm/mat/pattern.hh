#pragma once

#include "ddm/check.hh"
#include "ddm/index.hh"

#include <dune/istl/experimental/sparseindexranges.hh>

#include <cstddef>
#include <memory>
#include <type_traits>

namespace ddm {
/** A sparsity pattern in CSR form, built by adding (row, col) pairs in any order (duplicates are ignored), followed by
 *  finalize().
 *
 *  A thin wrapper around ISTL's UnsequencedSparseIndexRangeBuilder and SparseIndexRanges, so that the rest of
 *  dune-ddm does not depend on that API directly. A pattern is also used as a graph on the indices, e.g. for the
 *  overlap extension. A finalized pattern can be copied, and the copies share the CSR data.
 *
 *  @code
 *  ddm::Pattern pattern(n, n, 3);
 *  for (ddm::Index i = 0; i < n; ++i)
 *    for (auto j : {i - 1, i, i + 1})
 *      if (0 <= j && j < n) pattern.add(i, j);
 *  pattern.finalize();
 *  @endcode
 *
 *  @ingroup linalg
 */
class Pattern {
public:
  /// The ISTL representation of the finalized pattern. ISTL only supports unsigned index types.
  using ranges_type = Dune::Experimental::SparseIndexRanges<std::make_unsigned_t<Index>>;

  /// An empty pattern of size `rows` x `cols`. `avg_per_row` is a hint for the initial reservation.
  Pattern(Index rows, Index cols, Index avg_per_row = 0)
      : rows_(rows)
      , cols_(cols)
  {
    DDM_CHECK(rows >= 0 && cols >= 0 && avg_per_row >= 0, "pattern: negative sizes {}x{}, avg_per_row {}", rows, cols, avg_per_row);
    builder_ = std::make_unique<builder_type>(rows, cols, avg_per_row);
  }

  /// Adds the entry (`i`, `j`). Not allowed after finalize().
  void add(Index i, Index j)
  {
    DDM_CHECK(builder_ != nullptr, "pattern: add() called after finalize()");
    DDM_CHECK(0 <= i && i < rows_ && 0 <= j && j < cols_, "pattern: add() index ({}, {}) out of range for {}x{} pattern", i, j, rows_, cols_);
    builder_->addIndex(static_cast<std::size_t>(i), static_cast<std::size_t>(j));
  }

  /// A copy of a finalized pattern that shares the CSR data
  Pattern(const Pattern& other)
      : rows_(other.rows_)
      , cols_(other.cols_)
      , ranges_(other.ranges())
  {
  }

  /// Copies a finalized pattern, sharing the CSR data
  Pattern& operator=(const Pattern& other)
  {
    rows_ = other.rows_;
    cols_ = other.cols_;
    builder_.reset();
    ranges_ = other.ranges();
    return *this;
  }

  Pattern(Pattern&&) = default;
  Pattern& operator=(Pattern&&) = default;

  /// Builds the CSR data from the added entries. Called once, after the last add().
  void finalize()
  {
    DDM_CHECK(builder_ != nullptr, "pattern: finalize() called twice");
    ranges_ = std::make_shared<const ranges_type>(std::move(*builder_));
    builder_.reset();
  }

  /// Whether finalize() has been called
  bool is_finalized() const { return ranges_ != nullptr; }

  /// The number of rows
  Index rows() const { return rows_; }
  /// The number of columns
  Index cols() const { return cols_; }
  /// The number of entries. Requires a finalized pattern.
  Index nnz() const { return static_cast<Index>(ranges()->count()); }

  /// The column indices of row `i`, in ascending order. Iterating it yields the indices as unsigned integers. Requires a
  /// finalized pattern.
  auto row(Index i) const
  {
    DDM_ASSERT(0 <= i && i < rows_, "pattern: row {} out of range for {} rows", i, rows_);
    return (*ranges())[static_cast<std::size_t>(i)];
  }

  /// The ISTL representation of the finalized pattern, e.g. for IstlMat to share it without copying
  const std::shared_ptr<const ranges_type>& ranges() const
  {
    DDM_CHECK(ranges_ != nullptr, "pattern: used before finalize()");
    return ranges_;
  }

private:
  using builder_type = Dune::Experimental::UnsequencedSparseIndexRangeBuilder<>;

  Index rows_;
  Index cols_;
  std::unique_ptr<builder_type> builder_; // the builder is neither copyable nor movable
  std::shared_ptr<const ranges_type> ranges_;
};
} // namespace ddm
