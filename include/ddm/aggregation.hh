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
#include "ddm/unique_comm.hh"
#include "parmetis.h"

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

/** A partition of the blocks of all ranks into aggregates, the subdomains of the next level (see aggregate_blocks()).
 *  It is distributed like the blocks: every rank only knows the aggregates of its own blocks. The hosts of the
 *  aggregates are not part of it (see aggregate_hosts()).
 *
 *  Example: rank 0 has the blocks 0 and 1, rank 1 the blocks 2, 3 and 4, and the aggregates are {0, 2} and {1, 3, 4}.
 *  Then count is 2 on both ranks, of_block is [0, 1] on rank 0 and [0, 1, 1] on rank 1.
 */
struct Aggregates {
  Index count = 0;             ///< the number of aggregates of all ranks, the same on every rank; they are numbered 0, ..., count - 1 and none is empty
  std::vector<Index> of_block; ///< the aggregate of each of our blocks: of_block[k] is the one of block numbering.first_block(rank) + k
};

namespace detail {
/** Renumbers the aggregates in aggregate_of (the aggregate of each of our blocks, in [0, n_parts)) so that the
 *  non-empty ones of all ranks become 0, 1, ..., in their order, and returns their number. Collective.
 */
inline Index remove_empty_aggregates(std::vector<Index>& aggregate_of, Index n_parts, MPI_Comm comm)
{
  std::vector<Index> blocks(n_parts, 0);
  for (auto a : aggregate_of) {
    DDM_ASSERT(0 <= a && a < n_parts, "remove_empty_aggregates: aggregate {} is not in [0, {})", a, n_parts);
    ++blocks[a];
  }
  MPI_Allreduce(MPI_IN_PLACE, blocks.data(), n_parts, Dune::MPITraits<Index>::getType(), MPI_SUM, comm);

  std::vector<Index> new_number(n_parts, -1);
  Index count = 0;
  for (Index a = 0; a < n_parts; ++a)
    if (blocks[a] > 0) new_number[a] = count++;
  for (auto& a : aggregate_of) a = new_number[a];
  return count;
}
} // namespace detail

/** Partitions the blocks of all ranks into aggregates of about aggregate_size blocks with ParMETIS, on the block graph
 *  graph of cs (see block_graph()). ParMETIS balances the number of coarse basis vectors of the aggregates (the vertex
 *  weight of a block is its number of vectors) and cuts few edges. With aggregate size 1, every block is an aggregate
 *  (aggregate = block id). Every rank needs at least one block. The result only depends on the input and the number
 *  of ranks. Collective.
 *
 *  ParMETIS may return empty parts; these are removed, so there can be fewer than ceil(blocks / aggregate_size)
 *  aggregates. This happens for aggregates of two or three blocks, or graphs of a few blocks: ParMETIS partitions
 *  graphs of less than 10000 vertices with METIS's k-way method, which then often leaves parts empty (16 blocks in a
 *  4 x 4 grid, aggregate size 2: 3 instead of 8 aggregates). From four blocks per aggregate on, it gives all of them.
 *
 *  An aggregate need not be connected in the block graph, and this is not checked.
 */
template <class T>
Aggregates aggregate_blocks(const CoarseSpace<T>& cs, const BlockGraph& graph, Index aggregate_size)
{
  Logger::ScopedLog sl{Logger::get().registerOrGetEvent("Aggregation", "partition")};
  const auto& numbering = cs.numbering();
  const auto& comm = *cs.overlap()->comm;
  MPI_Comm mpi_comm = comm.communication_pattern().communicator();
  const int rank = comm.rank();
  const auto first_block = numbering.first_block(rank);
  const auto n_blocks = numbering.n_blocks(rank);
  const auto n_total = numbering.block_offsets.back();
  DDM_CHECK(aggregate_size > 0, "aggregate_blocks: the aggregate size is {}, it has to be positive", aggregate_size);
  DDM_CHECK(n_blocks > 0, "aggregate_blocks: rank {} has no blocks, but ParMETIS needs at least one vertex on every rank", rank);
  DDM_CHECK(numbering.vector_offsets.back() > 0, "aggregate_blocks: the coarse space is empty");

  if (aggregate_size == 1) {
    Aggregates aggregates{.count = n_total, .of_block = std::vector<Index>(n_blocks)};
    std::iota(aggregates.of_block.begin(), aggregates.of_block.end(), first_block);
    return aggregates;
  }

  // ParMETIS's index type idx_t need not be Index
  std::vector<idx_t> vtxdist(numbering.block_offsets.begin(), numbering.block_offsets.end());
  std::vector<idx_t> xadj(graph.xadj.begin(), graph.xadj.end());
  std::vector<idx_t> adjncy(graph.adjncy.begin(), graph.adjncy.end());
  adjncy.push_back(0); // not part of the graph: ParMETIS rejects a null pointer, which data() of an empty vector may be
  std::vector<idx_t> vwgt(n_blocks);
  for (Index k = 0; k < n_blocks; ++k) vwgt[k] = numbering.n_vectors(first_block + k);

  idx_t wgtflag = 2; // vertex weights only
  idx_t numflag = 0;
  idx_t ncon = 1;
  idx_t nparts = (n_total + aggregate_size - 1) / aggregate_size;
  std::vector<real_t> tpwgts(nparts, real_t(1) / real_t(nparts));
  real_t ubvec = 1.05;
  idx_t options[3] = {0, 0, 0}; // the defaults, with a fixed seed
  idx_t edgecut = 0;
  std::vector<idx_t> part(n_blocks);
  const auto status =
      ParMETIS_V3_PartKway(vtxdist.data(), xadj.data(), adjncy.data(), vwgt.data(), nullptr, &wgtflag, &numflag, &ncon, &nparts, tpwgts.data(), &ubvec, options, &edgecut, part.data(), &mpi_comm);
  DDM_CHECK(status == METIS_OK, "aggregate_blocks: ParMETIS_V3_PartKway failed");

  Aggregates aggregates{.count = 0, .of_block = std::vector<Index>(part.begin(), part.end())};
  aggregates.count = detail::remove_empty_aggregates(aggregates.of_block, nparts, mpi_comm);
  return aggregates;
}

/** The host of every aggregate of cs (see aggregate_blocks()), the rank that will hold it on the next level: among the
 *  ranks that own one of its blocks, the one with the most of its coarse basis vectors, the smallest of them if several
 *  have as many. So a rank hosts at most as many aggregates as it owns blocks. Every rank gets the hosts of all
 *  aggregates. Throws on all ranks if an aggregate has no blocks. Collective.
 */
template <class T>
std::vector<int> aggregate_hosts(const CoarseSpace<T>& cs, const Aggregates& aggregates)
{
  Logger::ScopedLog sl{Logger::get().registerOrGetEvent("Aggregation", "hosts")};
  const auto& numbering = cs.numbering();
  const auto& comm = *cs.overlap()->comm;
  const int rank = comm.rank();
  const auto first_block = numbering.first_block(rank);
  DDM_CHECK(std::ssize(aggregates.of_block) == numbering.n_blocks(rank), "aggregate_hosts: {} aggregates for {} blocks", aggregates.of_block.size(), numbering.n_blocks(rank));

  // Our vectors of every aggregate, -1 if we own none of its blocks. MPI_MAXLOC picks the largest number and, for
  // equal numbers, the smallest rank. The layout is the one of MPI_LONG_INT.
  struct Share {
    long vectors;
    int rank;
  };
  std::vector<Share> shares(aggregates.count, Share{.vectors = -1, .rank = rank});
  for (Index k = 0; k < std::ssize(aggregates.of_block); ++k) {
    auto& share = shares[aggregates.of_block[k]];
    share.vectors = std::max(share.vectors, 0L) + numbering.n_vectors(first_block + k);
  }
  MPI_Allreduce(MPI_IN_PLACE, shares.data(), aggregates.count, MPI_LONG_INT, MPI_MAXLOC, comm.communication_pattern().communicator());

  // All ranks see the same shares, so they all throw
  const auto empty = std::ranges::find(shares, -1L, &Share::vectors);
  DDM_CHECK(empty == shares.end(), "aggregate_hosts: aggregate {} has no blocks", empty - shares.begin());

  std::vector<int> hosts(aggregates.count);
  std::ranges::transform(shares, hosts.begin(), &Share::rank);
  return hosts;
}

/** The communicator of the next level: the ranks of comm that host an aggregate (hosts are the hosts of all aggregates,
 *  see aggregate_hosts()), in their order in comm, so the new rank of a host is the number of hosts with a smaller
 *  rank. MPI_COMM_NULL on the other ranks. It is freed when the result is destroyed (see UniqueComm), so keep it as
 *  long as the next level uses it; a Communication built on it no longer needs it. Collective.
 */
inline UniqueComm split_hosts(MPI_Comm comm, std::span<const int> hosts)
{
  int rank = 0;
  MPI_Comm_rank(comm, &rank);
  const bool host = std::ranges::find(hosts, rank) != hosts.end();
  MPI_Comm next = MPI_COMM_NULL;
  MPI_Comm_split(comm, host ? 0 : MPI_UNDEFINED, rank, &next);
  return UniqueComm(next);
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
