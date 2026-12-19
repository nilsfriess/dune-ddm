#pragma once

#include "ddm/check.hh"
#include "ddm/index.hh"
#include "ddm/mat/local_mat.hh"
#include "metis.h"

#include <vector>

namespace ddm {
/** Partitions the graph of the rows and columns 0, ..., n - 1 of the sequential matrix A into `parts` connected parts
 *  with METIS. Returns the part (0, ..., parts - 1) of each of these rows. Only the pattern of A is used.
 *
 *  @ingroup subdomains
 */
template <class T>
std::vector<int> partition_matrix_graph(const LocalMat<T>& A, Index n, int parts)
{
  DDM_CHECK(0 <= n && n <= A.rows() && n <= A.cols(), "partition_matrix_graph: {} rows requested of a {}x{} matrix", n, A.rows(), A.cols());
  const auto& pattern = A.pattern();

  // The graph in the format METIS understands, without the diagonal
  // TODO(20261127-155359): For DG, METIS can cut through elements, partition the elements instead
  // TODO(20261127-123537): This assumes that the graph of A is symmetric
  std::vector<idx_t> xadj(n + 1);
  std::vector<idx_t> adjncy;
  xadj[0] = 0;
  for (Index i = 0; i < n; ++i) {
    for (auto j : pattern.row(i))
      if (static_cast<Index>(j) != i && static_cast<Index>(j) < n) adjncy.push_back(static_cast<idx_t>(j));
    xadj[i + 1] = static_cast<idx_t>(adjncy.size());
  }

  idx_t nvtxs = n;
  idx_t ncon = 1;
  idx_t nparts = parts;
  idx_t edgecut;
  std::vector<idx_t> part(n);

  idx_t options[METIS_NOPTIONS];
  METIS_SetDefaultOptions(options);
  options[METIS_OPTION_CONTIG] = 1;

  auto ok = METIS_PartGraphKway(&nvtxs, &ncon, xadj.data(), adjncy.data(), nullptr, nullptr, nullptr, &nparts, nullptr, nullptr, options, &edgecut, part.data());
  DDM_CHECK(ok == METIS_OK, "partition_matrix_graph: METIS_PartGraphKway failed");
  return {part.begin(), part.end()};
}
} // namespace ddm
