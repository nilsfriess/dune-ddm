#pragma once

#include "ddm/check.hh"
#include "ddm/index.hh"
#include "ddm/mat/local_mat.hh"
#include "ddm/mat/pattern.hh"
#include "ddm/matrix_partition.hh"
#include "ddm/overlap.hh"

#include <algorithm>
#include <memory>
#include <numeric>
#include <span>
#include <utility>
#include <vector>

namespace ddm {
/** A part of the overlapping subdomain of an Overlap, e.g. a ring along its boundary. Matrices and vectors on a region
 *  are numbered by the region: region index r is the subdomain index subdomain_index(r). The region indices are in the
 *  same order as their subdomain indices.
 *
 *  @ingroup subdomains
 */
class Region {
public:
  /// All indices of a subdomain with `subdomain_size` indices, e.g. of the overlapping subdomain or of a local subdomain
  /// in its own numbering
  static Region whole_subdomain(Index subdomain_size)
  {
    Region r;
    r.indices_.resize(subdomain_size);
    std::iota(r.indices_.begin(), r.indices_.end(), Index{0});
    r.subdomain_size_ = subdomain_size;
    r.is_subdomain_ = true;
    return r;
  }

  /// The given indices of an overlapping subdomain with `subdomain_size` indices. They must be ascending.
  static Region from_indices(Index subdomain_size, std::vector<Index> indices)
  {
    DDM_CHECK(std::ranges::is_sorted(indices) && std::ranges::adjacent_find(indices) == indices.end(), "Region::from_indices: the indices must be ascending");
    DDM_CHECK(indices.empty() || (indices.front() >= 0 && indices.back() < subdomain_size), "Region::from_indices: the indices must be in [0, {})", subdomain_size);
    Region r;
    r.indices_ = std::move(indices);
    r.subdomain_size_ = subdomain_size;
    return r;
  }

  /// Whether the region was created with whole_subdomain()
  bool is_subdomain() const
  {
    return is_subdomain_;
  }

  /// The number of indices in the region
  Index size() const
  {
    return std::ssize(indices_);
  }

  /// The number of indices in the overlapping subdomain the region was created for
  Index subdomain_size() const
  {
    return subdomain_size_;
  }

  /// The subdomain index of every region index, ascending
  std::span<const Index> indices() const
  {
    return indices_;
  }

  /// The subdomain index of a region index
  Index subdomain_index(Index region_index) const
  {
    DDM_ASSERT(0 <= region_index && region_index < size(), "Region: region index {} out of range for {} indices", region_index, size());
    return indices_[region_index];
  }

  /// The region index of a subdomain index, -1 if it is not in the region. This is a binary search in the indices, so
  /// a loop over all indices of a region should rather fill a map from subdomain to region indices first, as
  /// submatrix() does.
  Index region_index(Index subdomain_index) const
  {
    DDM_ASSERT(0 <= subdomain_index && subdomain_index < subdomain_size_, "Region: subdomain index {} out of range for {} indices", subdomain_index, subdomain_size_);
    if (is_subdomain_) return subdomain_index;
    const auto it = std::ranges::lower_bound(indices_, subdomain_index);
    if (it != indices_.end() && *it == subdomain_index) return static_cast<Index>(it - indices_.begin());
    else return -1;
  }

  /// Maps subdomain indices to region indices, e.g. to get the Dirichlet dofs in the numbering of the region. Indices
  /// that are not in the region are left out, the others keep their order.
  std::vector<Index> region_indices(std::span<const Index> subdomain_indices) const
  {
    std::vector<Index> result;
    for (auto i : subdomain_indices)
      if (const auto k = region_index(i); k >= 0) result.push_back(k);
    return result;
  }

  /** Converts `inner`, a region of this region (created for size() indices), to a region of the subdomain this region
   *  was created for.
   *
   *  The result has the same indices in the same order, e.g. a ring of a local subdomain as a region of the
   *  overlapping subdomain of the rank.
   */
  Region to_subdomain(const Region& inner) const
  {
    DDM_CHECK(inner.subdomain_size() == size(), "Region::to_subdomain: inner was created for {} indices, but this region has {}", inner.subdomain_size(), size());
    std::vector<Index> indices;
    indices.reserve(inner.size());
    for (auto k : inner.indices()) indices.push_back(subdomain_index(k));
    return from_indices(subdomain_size(), std::move(indices));
  }

private:
  std::vector<Index> indices_; ///< region index -> subdomain index
  Index subdomain_size_ = 0;
  bool is_subdomain_ = false;
};

/** A local subdomain, i.e. one of several subdomains on one rank: a region of the rank's overlapping index set and the
 *  layer of each of its indices.
 *
 *  @ingroup subdomains
 */
struct LocalSubdomain {
  Region region;          ///< the indices of the local subdomain in the overlapping index set
  std::vector<int> layer; ///< for every region index: 0 in the core, k for the indices added in round k (at most ovlp.layers)
};

/** Splits the overlapping subdomain of ovlp into `parts` local subdomains. A is the matrix on the overlapping index set
 *  (e.g. from overlapping_matrix()), only its pattern is used. This doesn't return the matrices, it only returns the
 *  regions. Use submatrix() or submatrices() to extract the submatrices of the regions.
 *
 *  1. METIS partitions the original indices of ovlp (the first ovlp.n_original) into `parts` disjoint sets, see
 *     partition_matrix_graph().
 *  2. Minimal overlap: neighbouring parts share the indices on their interface. For every edge (i, j) of the graph with
 *     part(i) < part(j), i is also added to part j. These are the cores of the local subdomains. They overlap like the
 *     original index sets of the ranks from a partition of the elements, which share the dofs on their interface.
 *  3. Every core is extended by ovlp.layers layers along the rows of A (as in extend_overlap()). The cores only contain
 *     original indices, so the extension does not leave the overlapping index set.
 *
 *  With parts == 1, the result is the whole overlapping subdomain with the layers of ovlp.
 *
 *  @ingroup subdomains
 */
template <class T>
std::vector<LocalSubdomain> partition_matrix_with_overlap(const LocalMat<T>& A, const Overlap& ovlp, int parts)
{
  const auto n_ext = static_cast<Index>(ovlp.layer.size());
  DDM_CHECK(parts >= 1, "partition_matrix_with_overlap: need at least one part, got {}", parts);
  DDM_CHECK(A.rows() == n_ext && A.cols() == n_ext, "partition_matrix_with_overlap: matrix is {}x{}, but the overlapping index set has {} indices", A.rows(), A.cols(), n_ext);
  if (parts == 1) return {LocalSubdomain{Region::whole_subdomain(n_ext), ovlp.layer}};

  const auto& pattern = A.pattern();
  const Index n = ovlp.n_original;
  const auto part = partition_matrix_graph(A, n, parts);

  // The cores: the parts with minimal overlap. An index can be added to a core several times, the duplicates are
  // removed below
  std::vector<std::vector<Index>> cores(parts);
  for (Index i = 0; i < n; ++i) {
    cores[part[i]].push_back(i);
    for (auto j : pattern.row(i))
      if (static_cast<Index>(j) < n && part[j] > part[i]) cores[part[j]].push_back(i);
  }

  // Extend every core by breadth-first search. dist is -1 for the indices not reached yet, it is reset after each core
  std::vector<LocalSubdomain> result;
  result.reserve(parts);
  std::vector<int> dist(n_ext, -1);
  for (auto& core : cores) {
    std::ranges::sort(core);
    core.erase(std::unique(core.begin(), core.end()), core.end());
    DDM_CHECK(!core.empty(), "partition_matrix_with_overlap: METIS returned an empty part ({} parts of {} indices)", parts, n);

    std::vector<Index> indices = core;
    for (auto i : core) dist[i] = 0;
    std::vector<Index> frontier = std::move(core);
    for (int round = 1; round <= ovlp.layers; ++round) {
      std::vector<Index> added;
      for (auto i : frontier)
        for (auto j : pattern.row(i))
          if (dist[j] < 0) {
            dist[j] = round;
            added.push_back(static_cast<Index>(j));
          }
      indices.insert(indices.end(), added.begin(), added.end());
      frontier = std::move(added);
    }

    std::ranges::sort(indices);
    std::vector<int> layer(indices.size());
    for (std::size_t k = 0; k < indices.size(); ++k) layer[k] = dist[indices[k]];
    for (auto i : indices) dist[i] = -1;
    result.push_back({Region::from_indices(n_ext, std::move(indices)), std::move(layer)});
  }
  return result;
}

namespace detail {
/* The restriction of A to r, as returned by submatrix() and submatrices(), from the entries csr = A.host_csr().
 * region_index is scratch: it must have one entry per index of the subdomain r was created for (r.subdomain_size()),
 * all of them -1. It is filled for the indices of r and reset before returning.
 */
template <class T>
std::shared_ptr<LocalMat<T>> extract_submatrix(const LocalMat<T>& A, const HostCsr<T>& csr, const Region& r, std::vector<Index>& region_index)
{
  DDM_CHECK(A.rows() == r.subdomain_size() && A.cols() == r.subdomain_size(), "submatrix: matrix is {}x{}, but the region was created for {} indices", A.rows(), A.cols(), r.subdomain_size());
  DDM_CHECK(std::ssize(region_index) == r.subdomain_size(), "submatrix: region_index has {} entries, but the region was created for {} indices", region_index.size(), r.subdomain_size());
  for (Index k = 0; k < r.size(); ++k) region_index[r.subdomain_index(k)] = k;

  // Calls f(row, col, value) for all entries in rows and columns of the region, in the numbering of the region
  const auto for_each_entry = [&](auto&& f) {
    for (Index k = 0; k < r.size(); ++k) {
      const auto i = r.subdomain_index(k);
      for (auto p = csr.row_ptr[i]; p < csr.row_ptr[i + 1]; ++p)
        if (const auto c = region_index[csr.cols[p]]; c >= 0) f(k, c, csr.values[p]);
    }
  };

  Pattern pattern(r.size(), r.size());
  for_each_entry([&](Index k, Index c, T) { pattern.add(k, c); });
  pattern.finalize();

  auto S = A.create_like(pattern);
  for_each_entry([&](Index k, Index c, T v) { S->add_values(std::span(&k, 1), std::span(&c, 1), std::span(&v, 1)); });
  S->assemble();
  S->set_hermitian(A.hermitian()); // a principal submatrix

  for (auto i : r.indices()) region_index[i] = -1;
  return S;
}
} // namespace detail

/** Returns the restriction of A to the region r: the rows and columns of the indices in r, numbered by r. A is a
 *  matrix on the overlapping subdomain r was created for, the result has the same type, and it is declared Hermitian
 *  if A is (see LocalMat::set_hermitian()). The backend of A must support host_csr(). This copies all entries of A, so
 *  for many regions of the same matrix use submatrices().
 *
 *  @ingroup subdomains
 */
template <class T>
std::shared_ptr<LocalMat<T>> submatrix(const LocalMat<T>& A, const Region& r)
{
  std::vector<Index> region_index(A.rows(), -1);
  return detail::extract_submatrix(A, A.host_csr(), r, region_index);
}

/** Returns submatrix(A, sd.region) for every local subdomain sd in subdomains, in the same order. The entries of A are
 *  copied once for all of them, so the cost grows with the size of A plus the sizes of the regions.
 *
 *  @ingroup subdomains
 */
template <class T>
std::vector<std::shared_ptr<LocalMat<T>>> submatrices(const LocalMat<T>& A, std::span<const LocalSubdomain> subdomains)
{
  const auto csr = A.host_csr();
  std::vector<Index> region_index(A.rows(), -1);
  std::vector<std::shared_ptr<LocalMat<T>>> result;
  result.reserve(subdomains.size());
  for (const auto& sd : subdomains) result.push_back(detail::extract_submatrix(A, csr, sd.region, region_index));
  return result;
}
} // namespace ddm
