// Tests of the aggregation of the multilevel methods: the block graph, its Graphviz output, the aggregates, their hosts
// and the communicator of the hosts. Run on 1, 2 and 4 ranks.

#include "ddm/aggregation.hh"
#include "ddm/coarse_elements.hh"
#include "ddm/coarse_space.hh"
#include "ddm/impl/multivec/istlmultivec.hh"
#include "ddm/impl/prec/galerkin.hh"
#include "ddm/index.hh"
#include "ddm/logger.hh"
#include "ddm/unique_comm.hh"
#include "laplacian.hh"

#include <algorithm>
#include <array>
#include <cstddef>
#include <dune/common/exceptions.hh>
#include <dune/common/parallel/mpihelper.hh>
#include <dune/common/parallel/mpitraits.hh>
#include <dune/common/test/testsuite.hh>
#include <format>
#include <fstream>
#include <functional>
#include <memory>
#include <mpi.h>
#include <numeric>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace {
using namespace ddm;
using namespace ddm::testing;
using Dune::TestSuite;

int mpi_size()
{
  int size = 1;
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  return size;
}

// The concatenation of v over all ranks, in rank order. Collective
std::vector<Index> all_gather(const std::vector<Index>& v)
{
  const auto index_type = Dune::MPITraits<Index>::getType();
  const int n = std::ssize(v);
  std::vector<int> counts(mpi_size());
  MPI_Allgather(&n, 1, MPI_INT, counts.data(), 1, MPI_INT, MPI_COMM_WORLD);
  std::vector<int> displs(counts.size());
  std::exclusive_scan(counts.begin(), counts.end(), displs.begin(), 0);
  std::vector<Index> all(displs.back() + counts.back());
  MPI_Allgatherv(v.data(), n, index_type, all.data(), counts.data(), displs.data(), index_type, MPI_COMM_WORLD);
  return all;
}

BlockGraph graph_of(const Mat<double>& A, const CoarseSpace<double>& cs)
{
  return block_graph(cs, element_keys(A, detail::nonzero_rows(cs, detail::neighbour_basis(cs))));
}

/* block_graph() for the coarse space cs of case c, gathered on all ranks, against a reference from the keys of all
 * ranks: an edge between every two different blocks of a key. The reference is symmetric, has sorted neighbour lists
 * and no block is its own neighbour, so the comparison checks these as well. Collective
 */
TestSuite test_block_graph(const Mat<double>& A, const CoarseSpaceCase& c, const CoarseSpace<double>& cs, int overlap, int local_subdomains)
{
  TestSuite t(std::format("block graph, {}, overlap {}, {} local subdomains", c.name, overlap, local_subdomains));
  const int rank = mpi_rank();
  const auto& numbering = cs.numbering();
  const auto n_total = numbering.block_offsets.back();
  const auto keys = element_keys(A, detail::nonzero_rows(cs, detail::neighbour_basis(cs)));
  const auto graph = block_graph(cs, keys);

  const auto n_blocks = numbering.n_blocks(rank);
  t.require(std::ssize(graph.xadj) == n_blocks + 1 && graph.xadj.front() == 0 && graph.xadj.back() == std::ssize(graph.adjncy),
            std::format("rank {}: xadj has {} entries for {} blocks and {} neighbours", rank, graph.xadj.size(), n_blocks, graph.adjncy.size()));

  // The reference, from the keys of all ranks. A key is sent as its size followed by its blocks.
  std::vector<Index> flat_keys;
  for (const auto& key : keys.keys) {
    flat_keys.push_back(std::ssize(key));
    flat_keys.insert(flat_keys.end(), key.begin(), key.end());
  }
  std::vector<std::set<Index>> expected(n_total);
  const auto all_keys = all_gather(flat_keys);
  for (std::size_t k = 0; k < all_keys.size();) {
    const auto size = all_keys[k++];
    for (Index a = 0; a < size; ++a)
      for (Index b = 0; b < size; ++b)
        if (a != b) expected[all_keys[k + a]].insert(all_keys[k + b]);
    k += size;
  }

  // The graph of all ranks. A block is sent as its id, its number of neighbours and the neighbours.
  std::vector<Index> flat_graph;
  for (Index k = 0; k < n_blocks; ++k) {
    flat_graph.push_back(numbering.first_block(rank) + k);
    flat_graph.push_back(graph.xadj[k + 1] - graph.xadj[k]);
    flat_graph.insert(flat_graph.end(), graph.adjncy.begin() + graph.xadj[k], graph.adjncy.begin() + graph.xadj[k + 1]);
  }
  std::vector<std::vector<Index>> got(n_total);
  const auto all_graph = all_gather(flat_graph);
  for (std::size_t k = 0; k < all_graph.size();) {
    const auto block = all_graph[k++];
    const auto n = all_graph[k++];
    got[block].assign(all_graph.begin() + k, all_graph.begin() + k + n);
    k += n;
  }

  int wrong = 0;
  int edges = 0;
  std::string first_wrong;
  for (Index b = 0; b < n_total; ++b) {
    const std::vector<Index> e(expected[b].begin(), expected[b].end());
    edges += std::ssize(e);
    if (got[b] != e && wrong++ == 0) first_wrong = std::format("block {} has the neighbours {}, expected {}", b, logger::join(got[b]), logger::join(e));
  }
  t.check(wrong == 0, std::format("rank {}: {} of {} blocks have wrong neighbours, e.g. {}", rank, wrong, n_total, first_wrong));

  // Guards against a test that passes because there are no edges
  t.check(n_total == 1 || edges > 0, std::format("rank {}: {} blocks, but no edges", rank, n_total));
  return t;
}
/* write_block_graph_dot() for the coarse space cs: on rank 0, the file has one vertex per block, labelled with the
 * block and its owner rank, one line per undirected edge, and the vertices are coloured by owner rank, or by aggregate
 * if the aggregates are given. Collective
 */
TestSuite test_write_block_graph_dot(const Mat<double>& A, const CoarseSpace<double>& cs)
{
  TestSuite t("write_block_graph_dot");
  const int rank = mpi_rank();
  const auto& numbering = cs.numbering();
  const auto n_total = numbering.block_offsets.back();
  const auto graph = graph_of(A, cs);
  long edges = std::ssize(graph.adjncy);
  MPI_Allreduce(MPI_IN_PLACE, &edges, 1, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);
  edges /= 2; // every edge is in the lists of both its blocks

  // Some aggregates, to check the colours: two consecutive blocks each
  std::vector<Index> aggregates(numbering.n_blocks(rank));
  for (Index k = 0; k < std::ssize(aggregates); ++k) aggregates[k] = (numbering.first_block(rank) + k) / 2;

  const std::string by_rank = "test_aggregation_by_rank.dot";
  const std::string by_aggregate = "test_aggregation_by_aggregate.dot";
  write_block_graph_dot(cs, graph, by_rank);
  write_block_graph_dot(cs, graph, by_aggregate, aggregates);
  if (rank != 0) return t;

  for (const auto& [file, colour_of] : {std::pair{by_rank, std::function<Index(Index)>{[&](Index b) {
                                                    return Index{numbering.owner(b)};
                                                  }}},
                                        std::pair{by_aggregate, std::function<Index(Index)>{[](Index b) {
                                                    return b / 2;
                                                  }}}}) {
    std::ifstream in(file);
    t.require(in.good(), std::format("{} cannot be read", file));
    std::stringstream content;
    content << in.rdbuf();
    const auto text = content.str();

    long edge_lines = 0;
    std::istringstream lines(text);
    for (std::string line; std::getline(lines, line);) edge_lines += line.find(" -- ") != std::string::npos ? 1 : 0;
    t.check(edge_lines == edges, std::format("{}: {} edges, expected {}", file, edge_lines, edges));

    for (Index b = 0; b < n_total; ++b) {
      const auto vertex = std::format("  {} [label=\"{}\\nrank {}\", fillcolor={}];", b, b, numbering.owner(b), colour_of(b) % 12 + 1);
      t.check(text.find(vertex) != std::string::npos, std::format("{}: the vertex line '{}' is missing", file, vertex));
    }
  }
  return t;
}
/* remove_empty_aggregates() with hand-made parts: rank r has the blocks r, size + r and 2 size + r, in the parts
 * 3 r + 1, 3 r + 1 and 3 size + 2 of 3 size + 4 parts. The non-empty parts 1, 4, ..., 3 (size - 1) + 1 and 3 size + 2
 * become 0, ..., size, in their order. Collective
 */
TestSuite test_remove_empty_aggregates()
{
  TestSuite t("remove_empty_aggregates");
  const int rank = mpi_rank();
  const int size = mpi_size();
  std::vector<Index> parts{3 * rank + 1, 3 * rank + 1, 3 * size + 2};
  const auto count = detail::remove_empty_aggregates(parts, 3 * size + 4, MPI_COMM_WORLD);
  t.check(count == size + 1, std::format("rank {}: {} aggregates, expected {}", rank, count, size + 1));
  const std::vector<Index> expected{rank, rank, size};
  t.check(parts == expected, std::format("rank {}: the aggregates are {}, expected {}", rank, logger::join(parts), logger::join(expected)));
  return t;
}

/* aggregate_blocks() for the coarse space cs of case c into aggregates of aggregate_size blocks: on all ranks, every
 * block gets an aggregate in [0, count), every aggregate is non-empty, there are at most ceil(blocks / aggregate_size)
 * of them (exactly that many for aggregate size 1 or if all blocks fit into one), and a second call gives the same
 * aggregates. Collective
 */
TestSuite test_aggregate_blocks(const Mat<double>& A, const CoarseSpaceCase& c, const CoarseSpace<double>& cs, int overlap, int local_subdomains, Index aggregate_size)
{
  TestSuite t(std::format("aggregate_blocks, {}, overlap {}, {} local subdomains, aggregate size {}", c.name, overlap, local_subdomains, aggregate_size));
  const int rank = mpi_rank();
  const auto& numbering = cs.numbering();
  const auto n_total = numbering.block_offsets.back();
  const auto graph = graph_of(A, cs);
  const auto aggregates = aggregate_blocks(cs, graph, aggregate_size);

  t.require(std::ssize(aggregates.of_block) == numbering.n_blocks(rank), std::format("rank {}: {} aggregates for {} blocks", rank, aggregates.of_block.size(), numbering.n_blocks(rank)));
  Index min_count = aggregates.count;
  Index max_count = aggregates.count;
  const auto index_type = Dune::MPITraits<Index>::getType();
  MPI_Allreduce(MPI_IN_PLACE, &min_count, 1, index_type, MPI_MIN, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, &max_count, 1, index_type, MPI_MAX, MPI_COMM_WORLD);
  t.require(min_count == max_count, std::format("rank {}: the ranks have between {} and {} aggregates", rank, min_count, max_count));

  const auto all = all_gather(aggregates.of_block);
  t.require(std::ranges::all_of(all, [&](Index a) { return 0 <= a && a < aggregates.count; }),
            std::format("rank {}: the aggregates {} are not all in [0, {})", rank, logger::join(all), aggregates.count));
  std::vector<Index> blocks(aggregates.count, 0);
  for (auto a : all) ++blocks[a];
  t.check(std::ranges::all_of(blocks, [](Index n) { return n > 0; }), std::format("rank {}: the aggregates have {} blocks", rank, logger::join(blocks)));
  const auto n_parts = (n_total + aggregate_size - 1) / aggregate_size;
  const bool exact = aggregate_size == 1 || n_parts == 1;
  t.check(exact ? aggregates.count == n_parts : aggregates.count <= n_parts, std::format("rank {}: {} aggregates of {} blocks for aggregate size {}", rank, aggregates.count, n_total, aggregate_size));
  if (aggregate_size == 1) {
    std::vector<Index> ids(n_total);
    std::iota(ids.begin(), ids.end(), 0);
    t.check(all == ids, std::format("rank {}: with aggregate size 1, the aggregates are {}", rank, logger::join(all)));
  }

  const auto again = aggregate_blocks(cs, graph, aggregate_size);
  t.check(again.count == aggregates.count && again.of_block == aggregates.of_block, std::format("rank {}: a second call gives other aggregates", rank));
  return t;
}
/* The host of every aggregate from the aggregates of all blocks, gathered: among the ranks that own a block of it, the
 * one with the most vectors of it, the smallest of them if several have as many
 */
std::vector<int> expected_hosts(const CoarseSpace<double>& cs, const Aggregates& aggregates)
{
  const auto& numbering = cs.numbering();
  const auto all = all_gather(aggregates.of_block);
  std::vector<std::vector<Index>> vectors(aggregates.count, std::vector<Index>(mpi_size(), -1)); // -1: no block
  for (Index b = 0; b < std::ssize(all); ++b) {
    auto& v = vectors[all[b]][numbering.owner(b)];
    v = std::max(v, Index{0}) + numbering.n_vectors(b);
  }
  std::vector<int> hosts(aggregates.count);
  for (Index a = 0; a < aggregates.count; ++a) hosts[a] = static_cast<int>(std::ranges::max_element(vectors[a]) - vectors[a].begin()); // the first maximum
  return hosts;
}

/* aggregate_hosts() for the aggregates of cs against expected_hosts(), on all ranks. Collective */
TestSuite test_hosts(const CoarseSpace<double>& cs, const Aggregates& aggregates, const std::string& name)
{
  TestSuite t(std::format("aggregate_hosts, {}", name));
  const auto hosts = aggregate_hosts(cs, aggregates);
  const auto expected = expected_hosts(cs, aggregates);
  t.check(hosts == expected, std::format("rank {}: the hosts are {}, expected {}", mpi_rank(), logger::join(hosts), logger::join(expected)));
  return t;
}

/* aggregate_hosts() for hand-made aggregates of the blocks 3 r, 3 r + 1 and 3 r + 2 of every rank r:
 * - aggregate 0: block 3 r of every rank, with 1 vector each. All ranks have as many, so rank 0 hosts it.
 * - aggregate 1: block 3 r + 1 of every rank, with r + 1 vectors. The last rank has the most.
 * - aggregate 2: block 3 r + 2 of every rank but the last, with 0 vectors, so rank 0 hosts it.
 * - aggregate 3: block 3 r + 2 of the last rank, with 0 vectors. It hosts the aggregate, as no other rank has a block
 *   of it, although it has no vectors of it either.
 * On one rank, there is no aggregate 2 (it would be empty), and aggregate 3 is aggregate 2.
 * An aggregate without blocks is rejected on all ranks. Collective
 */
TestSuite test_hosts_by_hand(const Laplacian& L)
{
  const int rank = mpi_rank();
  const int size = mpi_size();
  const auto prec = schwarz(L.A, 1, 1);
  std::vector<CoarseSpace<double>::Block> blocks;
  for (Index k = 0; k < 3; ++k) blocks.push_back({{k}, std::make_shared<IstlMultiVec<double>>(1, std::array<Index, 3>{1, rank + 1, 0}[k])});
  const CoarseSpace<double> cs(prec->get_overlap(), std::move(blocks));
  const Index count = size > 1 ? 4 : 3;
  const Aggregates aggregates{.count = count, .of_block = {0, 1, rank == size - 1 ? count - 1 : 2}};

  auto t = test_hosts(cs, aggregates, "by hand");
  const auto expected = size > 1 ? std::vector<int>{0, size - 1, 0, size - 1} : std::vector<int>{0, 0, 0};
  t.check(expected_hosts(cs, aggregates) == expected, std::format("rank {}: expected_hosts() is wrong", rank));

  // Aggregate 2 without blocks
  bool threw = false;
  try {
    aggregate_hosts(cs, Aggregates{.count = 4, .of_block = {0, 1, 3}});
  }
  catch (const Dune::InvalidStateException&) {
    threw = true;
  }
  t.check(threw, std::format("rank {}: an aggregate without blocks got a host", rank));
  return t;
}

/* split_hosts() for the hosts of some aggregates: the ranks that host an aggregate get a communicator of all hosts, in
 * which they keep their order (the new rank is the number of hosts with a smaller rank), the others none. Collective
 */
TestSuite test_split_hosts(const std::vector<int>& hosts, const std::string& name)
{
  TestSuite t(std::format("split_hosts, {}", name));
  const int rank = mpi_rank();
  const std::set<int> distinct(hosts.begin(), hosts.end());
  const auto next = split_hosts(MPI_COMM_WORLD, hosts);

  t.require(static_cast<bool>(next) == distinct.contains(rank), std::format("rank {}: has a communicator: {}, hosts {}", rank, static_cast<bool>(next), logger::join(hosts)));
  if (!next) return t;
  int next_rank = -1;
  int next_size = 0;
  MPI_Comm_rank(next.get(), &next_rank);
  MPI_Comm_size(next.get(), &next_size);
  const auto expected_rank = std::ranges::distance(distinct.begin(), distinct.find(rank));
  t.check(next_size == std::ssize(distinct) && next_rank == expected_rank,
          std::format("rank {}: rank {} of {} in the communicator of the hosts, expected {} of {}", rank, next_rank, next_size, expected_rank, distinct.size()));
  return t;
}

/* UniqueComm: moving passes the communicator on and leaves MPI_COMM_NULL behind, both ways. Collective */
TestSuite test_unique_comm()
{
  TestSuite t("UniqueComm");
  MPI_Comm dup = MPI_COMM_NULL;
  MPI_Comm_dup(MPI_COMM_WORLD, &dup);
  UniqueComm a(dup);
  UniqueComm b(std::move(a));
  t.check(!a && b && b.get() == dup, std::format("rank {}: the move constructor did not pass the communicator on", mpi_rank()));
  UniqueComm c;
  c = std::move(b);
  t.check(!b && c && c.get() == dup, std::format("rank {}: the move assignment did not pass the communicator on", mpi_rank()));
  int size = 0;
  MPI_Comm_size(c.get(), &size);
  t.check(size == mpi_size(), std::format("rank {}: the communicator has {} ranks, expected {}", mpi_rank(), size, mpi_size()));
  return t;
}

/* aggregate_blocks() with four blocks per aggregate on the block graph of 8 local subdomains per rank: ParMETIS gives
 * all ceil(blocks / 4) aggregates (see aggregate_blocks() for the small aggregates where it does not), with four
 * blocks each. Collective
 */
TestSuite test_aggregate_count(const Mat<double>& A, const CoarseSpace<double>& cs)
{
  TestSuite t("aggregate_blocks makes all aggregates");
  const int rank = mpi_rank();
  const auto n_total = cs.numbering().block_offsets.back();
  const auto aggregates = aggregate_blocks(cs, graph_of(A, cs), 4);
  t.check(aggregates.count == (n_total + 3) / 4, std::format("rank {}: {} aggregates of {} blocks", rank, aggregates.count, n_total));

  std::vector<Index> blocks(aggregates.count, 0);
  for (auto a : all_gather(aggregates.of_block)) ++blocks[a];
  t.check(std::ranges::all_of(blocks, [](Index n) { return n == 4; }), std::format("rank {}: the aggregates have {} blocks", rank, logger::join(blocks)));
  return t;
}
/* aggregate_blocks() balances the vectors, not the blocks: a path of 16 blocks (distributed evenly over the ranks), the
 * first four with 10 vectors and the others with 1, into aggregates of four blocks. Four blocks per aggregate puts the
 * four heavy blocks together (40 of 52 vectors). Balanced, every aggregate would have 13 vectors, but on a graph this
 * small, ParMETIS still puts two heavy blocks together. So we only check that the heavy blocks are split. Collective
 */
TestSuite test_aggregate_weights(const Laplacian& L)
{
  TestSuite t("aggregate_blocks balances the vectors");
  const int rank = mpi_rank();
  const Index n_total = 16;
  const Index n_blocks = n_total / mpi_size();
  const auto vectors = [](Index b) -> Index {
    return b < 4 ? 10 : 1;
  };

  // The numbering only depends on the number of blocks and vectors, see test_block_numbering in test_coarse_elements
  const auto prec = schwarz(L.A, 1, 1);
  const Index first_block = rank * n_blocks;
  std::vector<CoarseSpace<double>::Block> blocks;
  BlockGraph graph{.xadj = {0}, .adjncy = {}};
  for (Index b = first_block; b < first_block + n_blocks; ++b) {
    blocks.push_back({{b - first_block}, std::make_shared<IstlMultiVec<double>>(1, vectors(b))});
    if (b > 0) graph.adjncy.push_back(b - 1);
    if (b < n_total - 1) graph.adjncy.push_back(b + 1);
    graph.xadj.push_back(std::ssize(graph.adjncy));
  }
  const CoarseSpace<double> cs(prec->get_overlap(), std::move(blocks));

  const auto aggregates = aggregate_blocks(cs, graph, 4);
  std::vector<Index> weights(aggregates.count, 0);
  const auto all = all_gather(aggregates.of_block);
  for (Index b = 0; b < n_total; ++b) weights[all[b]] += vectors(b);
  t.check(std::ranges::max(weights) < 40, std::format("rank {}: the aggregates have {} vectors, the heavy blocks are not split", rank, logger::join(weights)));
  return t;
}
} // namespace

int main(int argc, char** argv)
{
  Dune::MPIHelper::instance(argc, argv);
  TestSuite t;

  // With 8 x 8 elements, every rank has only two rows of elements on 4 ranks. With overlap 2 or 3, the blocks of ranks
  // two apart then meet only on the elements of the rank between them, which owns neither block, so their edge has to
  // be sent.
  struct Case {
    int n;
    std::vector<int> overlaps;
  };
  for (const auto& [n, overlaps] : {Case{16, {1, 2}}, Case{8, {2, 3}}}) {
    const auto L = laplacian(n);
    for (int overlap : overlaps)
      for (int local_subdomains : {1, 3}) {
        const auto prec = schwarz(L.A, overlap, local_subdomains);
        const auto fine = fine_level(*prec);
        for (const auto& c : coarse_space_cases) {
          // One rank with one local subdomain has no overlap, so there is no boundary for the harmonic functions
          if (c.harmonic() && mpi_size() == 1 && local_subdomains == 1) continue;
          const auto cs = coarse_space(c, fine, L.A);
          t.subTest(test_block_graph(*L.A, c, *cs, overlap, local_subdomains));
          for (Index aggregate_size : {1, 2, 3, 16}) {
            t.subTest(test_aggregate_blocks(*L.A, c, *cs, overlap, local_subdomains, aggregate_size));
            const auto aggregates = aggregate_blocks(*cs, graph_of(*L.A, *cs), aggregate_size);
            const auto name = std::format("{}, overlap {}, {} local subdomains, aggregate size {}", c.name, overlap, local_subdomains, aggregate_size);
            t.subTest(test_hosts(*cs, aggregates, name));
            t.subTest(test_split_hosts(aggregate_hosts(*cs, aggregates), name));
          }
        }
      }
  }
  t.subTest(test_remove_empty_aggregates());
  t.subTest(test_aggregate_weights(laplacian(16)));
  t.subTest(test_hosts_by_hand(laplacian(16)));
  t.subTest(test_unique_comm());
  // The last and the first rank, each twice, not in order
  t.subTest(test_split_hosts({mpi_size() - 1, 0, mpi_size() - 1, 0}, "first and last rank"));
  {
    const auto L = laplacian(16);
    const auto prec = schwarz(L.A, 2, 3);
    const auto fine = fine_level(*prec);
    const auto geneo = std::ranges::find(coarse_space_cases, "geneo", &CoarseSpaceCase::name);
    t.subTest(test_write_block_graph_dot(*L.A, *coarse_space(*geneo, fine, L.A)));
  }
  {
    const auto L = laplacian(32);
    const auto prec = schwarz(L.A, 1, 8);
    const auto fine = fine_level(*prec);
    const auto geneo = std::ranges::find(coarse_space_cases, "geneo", &CoarseSpaceCase::name);
    t.subTest(test_aggregate_count(*L.A, *coarse_space(*geneo, fine, L.A)));
  }
  return t.exit();
}
