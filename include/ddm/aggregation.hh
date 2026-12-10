#pragma once

/** @file aggregation.hh
 *  @brief The aggregation of the blocks of a coarse space into the subdomains of the next level of a multilevel
 *  method.
 *
 *  A block is the coarse basis of one local subdomain (see CoarseSpace). The blocks of all ranks are partitioned into
 *  aggregates, and each aggregate becomes a local subdomain of the next level. The partition is computed on the block
 *  graph (see block_graph()), not on the coarse matrix.
 */

#include "ddm/check.hh"
#include "ddm/coarse_elements.hh"
#include "ddm/coarse_space.hh"
#include "ddm/index.hh"
#include "ddm/logger.hh"
#include "ddm/sparse_exchange.hh"

#include <algorithm>
#include <compare>
#include <map>
#include <vector>

namespace ddm {
namespace detail {
// Tag for the messages of block_graph(), distinct from the ones of the other exchanges
inline constexpr int block_graph_tag = 120;

// The directed edge from -> to of the block graph
struct BlockEdge {
  Index from;
  Index to;

  auto operator<=>(const BlockEdge&) const = default;
};
} // namespace detail

/** The block graph of a coarse space: one vertex per block of all ranks (numbered by BlockNumbering), and an edge
 *  between two blocks if some element of any rank has both in its key, i.e. if both are nonzero on a common element.
 *  It is the sparsity graph of the coarse matrix with one vertex per block instead of one per basis vector.
 *
 *  Every rank holds the neighbour lists of its own blocks, in the distributed format of ParMETIS: the neighbours of
 *  our block k (global block numbering.first_block(rank) + k) are adjncy[xadj[k]], ..., adjncy[xadj[k + 1] - 1], as
 *  global block ids, ascending. No block is its own neighbour.
 */
struct BlockGraph {
  std::vector<Index> xadj;
  std::vector<Index> adjncy;
};

/** The block graph of the coarse space cs (see BlockGraph), with keys = element_keys() of the matrix of cs. Every rank
 *  knows the edges of the keys of its elements and sends each edge to the owner of its blocks; the owner removes the
 *  duplicates. Collective.
 */
template <class T>
BlockGraph block_graph(const CoarseSpace<T>& cs, const ElementKeys& keys)
{
  Logger::ScopedLog sl{Logger::get().registerOrGetEvent("Aggregation", "block graph")};
  const auto& numbering = cs.numbering();
  const auto& comm = *cs.overlap()->comm;
  const int rank = comm.rank();
  const auto first_block = numbering.first_block(rank);

  // Both directions of the edges of our keys, for the owner of the block they start at. The same edge can come from
  // several keys, so the duplicates are removed before sending.
  std::map<int, std::vector<detail::BlockEdge>> send;
  for (const auto& key : keys.keys)
    for (auto i : key)
      for (auto j : key)
        if (i != j) send[numbering.owner(i)].push_back({i, j});
  for (auto& [owner, edges] : send) {
    std::ranges::sort(edges);
    edges.erase(std::ranges::unique(edges).begin(), edges.end());
  }
  const auto received = sparse_exchange(comm.communication_pattern().communicator(), detail::block_graph_tag, send);

  std::vector<std::vector<Index>> neighbours(numbering.n_blocks(rank));
  for (const auto& [sender, edges] : received)
    for (const auto& edge : edges) {
      DDM_ASSERT(numbering.owner(edge.from) == rank, "block_graph: rank {} sent the edge {} -> {} to rank {}, which does not own block {}", sender, edge.from, edge.to, rank, edge.from);
      neighbours[edge.from - first_block].push_back(edge.to);
    }

  BlockGraph graph;
  graph.xadj.reserve(neighbours.size() + 1);
  graph.xadj.push_back(0);
  for (auto& list : neighbours) {
    std::ranges::sort(list);
    list.erase(std::ranges::unique(list).begin(), list.end());
    graph.adjncy.insert(graph.adjncy.end(), list.begin(), list.end());
    graph.xadj.push_back(std::ssize(graph.adjncy));
  }
  return graph;
}
} // namespace ddm
