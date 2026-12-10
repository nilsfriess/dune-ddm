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
#include <dune/common/parallel/mpitraits.hh>
#include <format>
#include <fstream>
#include <map>
#include <mpi.h>
#include <numeric>
#include <span>
#include <string>
#include <utility>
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

/** Writes the block graph of all ranks in the Graphviz format to filename, on rank 0 of the communicator of cs; draw
 *  it e.g. with `neato -Tpdf filename -o graph.pdf`. Every block is a vertex labelled with its id and its owner rank.
 *  It is filled with a colour per owner rank, or per aggregate if aggregates (the aggregate of each of our blocks) is
 *  given; the 12 colours of the scheme set312 repeat. Meant for small graphs. Collective.
 */
template <class T>
void write_block_graph_dot(const CoarseSpace<T>& cs, const BlockGraph& graph, const std::string& filename, std::span<const Index> aggregates = {})
{
  const auto& numbering = cs.numbering();
  const auto& comm = *cs.overlap()->comm;
  MPI_Comm mpi_comm = comm.communication_pattern().communicator();
  const auto index_type = Dune::MPITraits<Index>::getType();
  const int rank = comm.rank();
  const auto n_blocks = numbering.n_blocks(rank);
  DDM_CHECK(aggregates.empty() || std::ssize(aggregates) == n_blocks, "write_block_graph_dot: {} aggregates for {} blocks", aggregates.size(), n_blocks);

  // Our blocks, one after the other: the colour, the number of neighbours and the neighbours
  std::vector<Index> local;
  for (Index k = 0; k < n_blocks; ++k) {
    local.push_back(aggregates.empty() ? rank : aggregates[k]);
    local.push_back(graph.xadj[k + 1] - graph.xadj[k]);
    local.insert(local.end(), graph.adjncy.begin() + graph.xadj[k], graph.adjncy.begin() + graph.xadj[k + 1]);
  }

  const int local_size = std::ssize(local);
  std::vector<int> sizes(rank == 0 ? comm.size() : 0);
  MPI_Gather(&local_size, 1, MPI_INT, sizes.data(), 1, MPI_INT, 0, mpi_comm);
  std::vector<int> displs(sizes.size());
  std::exclusive_scan(sizes.begin(), sizes.end(), displs.begin(), 0);
  std::vector<Index> all(rank == 0 ? displs.back() + sizes.back() : 0);
  MPI_Gatherv(local.data(), local_size, index_type, all.data(), sizes.data(), displs.data(), index_type, 0, mpi_comm);
  if (rank != 0) return;

  std::ofstream out(filename);
  DDM_CHECK(out.good(), "write_block_graph_dot: cannot write {}", filename);
  out << "graph blocks {\n  node [style=filled, colorscheme=set312];\n";

  // The blocks arrive in rank order, which is the order of their ids. Every edge is written once, from its smaller
  // block.
  std::vector<std::pair<Index, Index>> edges;
  for (Index b = 0, k = 0; b < numbering.block_offsets.back(); ++b) {
    const auto colour = all[k++];
    const auto n = all[k++];
    out << std::format("  {} [label=\"{}\\nrank {}\", fillcolor={}];\n", b, b, numbering.owner(b), colour % 12 + 1);
    for (Index m = 0; m < n; ++m, ++k)
      if (b < all[k]) edges.emplace_back(b, all[k]);
  }
  for (const auto& [i, j] : edges) out << std::format("  {} -- {};\n", i, j);
  out << "}\n";
}
} // namespace ddm
