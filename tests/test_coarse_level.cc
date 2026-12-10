// Tests of the next level of the multilevel methods: the coarse elements on the hosts, the blocks of the aggregates on
// the hosts, the matrix of the next level and the transfer of vectors to and from it. Run on 1, 2 and 4 ranks.

#include "ddm/aggregation.hh"
#include "ddm/coarse_elements.hh"
#include "ddm/coarse_level.hh"
#include "ddm/coarse_space.hh"
#include "ddm/communication.hh"
#include "ddm/impl/prec/galerkin.hh"
#include "ddm/index.hh"
#include "ddm/logger.hh"
#include "ddm/mat/mat.hh"
#include "ddm/unique_comm.hh"
#include "ddm/vec/vec.hh"
#include "laplacian.hh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <dune/common/parallel/mpihelper.hh>
#include <dune/common/parametertree.hh>
#include <dune/common/test/testsuite.hh>
#include <format>
#include <map>
#include <memory>
#include <mpi.h>
#include <numeric>
#include <optional>
#include <ranges>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace ddm;
using namespace ddm::testing;
using Dune::TestSuite;

// The keys of all ranks, gathered on all ranks, with the rank each came from. Collective
std::vector<std::pair<std::vector<Index>, int>> all_keys(const std::vector<std::vector<Index>>& keys)
{
  // A key is sent as the rank, its size and its blocks
  std::vector<Index> flat;
  for (const auto& key : keys) {
    flat.push_back(mpi_rank());
    flat.push_back(std::ssize(key));
    flat.insert(flat.end(), key.begin(), key.end());
  }
  const auto all = all_gather(flat);
  std::vector<std::pair<std::vector<Index>, int>> result;
  for (std::size_t k = 0; k < all.size();) {
    const auto rank = static_cast<int>(all[k++]);
    const auto size = all[k++];
    result.emplace_back(std::vector<Index>(all.begin() + k, all.begin() + k + size), rank);
    k += size;
  }
  return result;
}

/* coarse_elements_on_hosts() for the coarse space cs of case c on the fine level fine, with aggregates of
 * aggregate_size blocks:
 * - the elements of all ranks sum to P^T A P,
 * - every key of every rank arrives on exactly one rank, the smallest host among its blocks, which holds one element
 *   per key, and only hosts hold elements,
 * - host_of_block has the host of every block in the keys of the rank, and only those.
 * Collective
 */
TestSuite test_coarse_elements_on_hosts(const FineLevel<double>& fine,
                                        const Mat<double>& A,
                                        const CoarseSpaceCase& c,
                                        const CoarseSpace<double>& cs,
                                        int overlap,
                                        int local_subdomains,
                                        Index aggregate_size)
{
  TestSuite t(std::format("coarse elements on the hosts, {}, overlap {}, {} local subdomains, aggregate size {}", c.name, overlap, local_subdomains, aggregate_size));
  const int rank = mpi_rank();
  const auto& numbering = cs.numbering();
  const auto n = numbering.vector_offsets.back();

  const auto rows = detail::nonzero_rows(cs, detail::neighbour_basis(cs));
  const auto keys = element_keys(A, rows);
  const auto parts = coarse_elements(A, cs, rows, keys);
  const auto aggregates = aggregate_blocks(cs, block_graph(cs, keys), aggregate_size);
  const auto hosts = aggregate_hosts(cs, aggregates);
  const auto hosted = coarse_elements_on_hosts(cs, keys, parts, aggregates, hosts);

  t.require(hosted.elements.size() == hosted.keys.size(), std::format("rank {}: {} elements for {} keys", rank, hosted.elements.size(), hosted.keys.size()));
  t.check(std::ranges::is_sorted(hosted.keys) && std::ranges::adjacent_find(hosted.keys) == hosted.keys.end(), std::format("rank {}: the keys are not ascending and distinct", rank));
  t.check(hosted.keys.empty() || std::ranges::find(hosts, rank) != hosts.end(), std::format("rank {}: hosts no aggregate, but holds {} elements", rank, hosted.keys.size()));

  // The sum
  const auto from_hosts = dense_sum(hosted.elements, n);
  const auto expected = dense_coarse_matrix(fine, cs);
  double difference = 0;
  double size = 0;
  for (std::size_t k = 0; k < expected.size(); ++k) {
    difference = std::max(difference, std::abs(from_hosts[k] - expected[k]));
    size = std::max(size, std::abs(expected[k]));
  }
  t.check(difference <= 1e-12 * size, std::format("rank {}: the elements on the hosts differ from the {}x{} coarse matrix by up to {}, its largest entry is {}", rank, n, n, difference, size));

  // Where the keys are: the host of every block from the aggregates of all blocks
  const auto all_aggregates = all_gather(aggregates.of_block);
  const auto host_of = [&](Index b) {
    return hosts[all_aggregates[b]];
  };
  std::set<std::vector<Index>> input;
  for (const auto& [key, from] : all_keys(keys.keys)) input.insert(key);
  std::map<std::vector<Index>, int> held; // key -> the rank that holds it
  int duplicates = 0;
  int misplaced = 0;
  for (const auto& [key, holder] : all_keys(hosted.keys)) {
    if (!held.emplace(key, holder).second) ++duplicates;
    if (holder != std::ranges::min(key | std::views::transform(host_of))) ++misplaced;
  }
  t.check(duplicates == 0 && misplaced == 0, std::format("rank {}: {} keys are on several ranks, {} on another rank than the smallest host of their blocks", rank, duplicates, misplaced));
  std::set<std::vector<Index>> arrived;
  for (const auto& [key, holder] : held) arrived.insert(key);
  t.check(arrived == input, std::format("rank {}: {} keys of the ranks, but {} on the hosts", rank, input.size(), arrived.size()));

  // The hosts of the blocks
  std::map<Index, int> expected_hosts;
  for (const auto& key : hosted.keys)
    for (auto b : key) expected_hosts[b] = host_of(b);
  t.check(hosted.host_of_block == expected_hosts, std::format("rank {}: host_of_block has {} blocks, expected {}, or wrong hosts", rank, hosted.host_of_block.size(), expected_hosts.size()));
  return t;
}
/* The level of the coarse space cs of case c on the fine level fine with aggregates of aggregate_size blocks, up to the
 * coarse elements on the hosts. Collective
 */
struct CoarseLevel {
  ElementKeys keys;
  Aggregates aggregates;
  std::vector<int> hosts;
  HostedElements<double> hosted;
};

CoarseLevel coarse_level(const Mat<double>& A, const CoarseSpace<double>& cs, Index aggregate_size)
{
  const auto rows = detail::nonzero_rows(cs, detail::neighbour_basis(cs));
  CoarseLevel level;
  level.keys = element_keys(A, rows);
  const auto parts = coarse_elements(A, cs, rows, level.keys);
  level.aggregates = aggregate_blocks(cs, block_graph(cs, level.keys), aggregate_size);
  level.hosts = aggregate_hosts(cs, level.aggregates);
  level.hosted = coarse_elements_on_hosts(cs, level.keys, parts, level.aggregates, level.hosts);
  return level;
}

/* hosted_blocks() and next_level_matrix() for the coarse space cs of case c on the fine level fine, with aggregates of
 * aggregate_size blocks:
 * - every host gets the blocks of the aggregates it hosts, and only those,
 * - the matrix exists exactly on the hosts, on a communicator of the hosts in their order,
 * - its local indices are the vectors of the blocks in the keys of the host's elements and of its aggregates, with
 *   the global vector numbers as global ids; every vector is owned once, by the host of its block's aggregate,
 * - its element blocks are the host's coarse elements in local numbering,
 * - it applies P^T A P.
 * The communicator of the hosts is freed before the matrix is used. Collective
 */
TestSuite test_next_level_matrix(const FineLevel<double>& fine, const Mat<double>& A, const CoarseSpaceCase& c, const CoarseSpace<double>& cs, int overlap, int local_subdomains, Index aggregate_size)
{
  TestSuite t(std::format("next level matrix, {}, overlap {}, {} local subdomains, aggregate size {}", c.name, overlap, local_subdomains, aggregate_size));
  const int rank = mpi_rank();
  const auto& numbering = cs.numbering();
  const auto n = numbering.vector_offsets.back();
  const auto level = coarse_level(A, cs, aggregate_size);
  const auto& hosts = level.hosts;
  const auto all_aggregates = all_gather(level.aggregates.of_block);
  const auto host_of = [&](Index b) {
    return hosts[all_aggregates[b]];
  };
  const bool host = std::ranges::find(hosts, rank) != hosts.end();

  // The blocks of the hosted aggregates
  const auto blocks = hosted_blocks(cs, level.aggregates, hosts);
  std::map<Index, std::vector<Index>> expected_blocks;
  for (Index b = 0; b < std::ssize(all_aggregates); ++b)
    if (host_of(b) == rank) expected_blocks[all_aggregates[b]].push_back(b);
  t.check(blocks == expected_blocks, std::format("rank {}: hosts the blocks of {} aggregates, expected {}, or other blocks", rank, blocks.size(), expected_blocks.size()));

  // The matrix, on a communicator that is freed right after
  std::shared_ptr<Mat<double>> M;
  {
    const auto next = split_hosts(MPI_COMM_WORLD, hosts);
    M = next_level_matrix(Dune::ParameterTree{}, cs.numbering(), level.hosted, blocks, hosts, next.get());
  }
  const auto dense = dense_coarse_matrix(fine, cs); // collective on all ranks
  t.require((M != nullptr) == host, std::format("rank {}: has a matrix: {}, is a host: {}", rank, M != nullptr, host));
  if (!host) return t;

  // The communicator and the local indices
  const auto& comm = *M->communication();
  const std::set<int> distinct(hosts.begin(), hosts.end());
  t.check(comm.size() == std::ssize(distinct) && comm.rank() == std::ranges::distance(distinct.begin(), distinct.find(rank)),
          std::format("rank {}: rank {} of {} on the next level, expected {} of the {} hosts", rank, comm.rank(), comm.size(), std::ranges::distance(distinct.begin(), distinct.find(rank)),
                      distinct.size()));
  const auto& roots = comm.roots();
  std::set<Index> expected_blocks_held;
  for (const auto& key : level.hosted.keys) expected_blocks_held.insert(key.begin(), key.end());
  for (const auto& [aggregate, bs] : expected_blocks) expected_blocks_held.insert(bs.begin(), bs.end());
  std::vector<Index> expected_gids;
  for (auto b : expected_blocks_held)
    for (Index v = 0; v < numbering.n_vectors(b); ++v) expected_gids.push_back(numbering.first_vector(b) + v);
  std::vector<Index> gids;
  int wrong_owners = 0;
  for (const auto& node : roots) {
    gids.push_back(node.gid);
    const auto b = numbering.block_of_vector(node.gid);
    if (node.rank != std::ranges::distance(distinct.begin(), distinct.find(host_of(b)))) ++wrong_owners;
  }
  t.check(gids == expected_gids, std::format("rank {}: {} local indices with the global ids {}, expected {}", rank, gids.size(), logger::join(gids), logger::join(expected_gids)));
  t.check(wrong_owners == 0, std::format("rank {}: {} local indices have another owner than the host of their block's aggregate", rank, wrong_owners));
  t.check(comm.count_owners() == static_cast<std::size_t>(n), std::format("rank {}: {} owned indices on the next level, expected {}", rank, comm.count_owners(), n));

  // The element blocks are the coarse elements on this host
  const auto* element_blocks = M->element_blocks();
  t.require(element_blocks != nullptr && element_blocks->size() == level.hosted.elements.size(), std::format("rank {}: the matrix has no or too few element blocks", rank));
  bool same_elements = true;
  for (std::size_t e = 0; e < element_blocks->size(); ++e) {
    std::vector<Index> global;
    for (auto i : element_blocks->dofs(e)) global.push_back(roots[i].gid);
    same_elements = same_elements && std::ranges::equal(global, level.hosted.elements.dofs(e)) && std::ranges::equal(element_blocks->values(e), level.hosted.elements.values(e));
  }
  t.check(same_elements, std::format("rank {}: the element blocks are not the coarse elements of this host", rank));

  // It applies P^T A P
  auto x = M->create_domain_vector();
  auto y = M->create_range_vector();
  {
    auto view = x.host_view(ddm::write);
    for (Index i = 0; i < x.size(); ++i) view[i] = std::sin(0.7 * static_cast<double>(roots[i].gid) + 0.1);
  }
  M->apply(x, y);
  double difference = 0;
  double size = 0;
  {
    const auto view = y.host_view(ddm::read);
    for (Index i = 0; i < y.size(); ++i) {
      const auto row = roots[i].gid;
      double expected = 0;
      for (Index col = 0; col < n; ++col) expected += dense[row * n + col] * std::sin(0.7 * static_cast<double>(col) + 0.1);
      difference = std::max(difference, std::abs(view[i] - expected));
      size = std::max(size, std::abs(expected));
    }
  }
  t.check(difference <= 1e-12 * std::max(size, 1.0), std::format("rank {}: the matrix applied to a vector differs from P^T A P by up to {}, the result is up to {}", rank, difference, size));
  return t;
}
/* LevelTransfer for the coarse space cs of case c on the fine level fine, with aggregates of aggregate_size blocks:
 * to_next() gives every holder of a vector on the next level our coefficient of it, from_next() gives us the value of
 * the next level's vector at the vectors of our blocks. The values are functions of the global vector number.
 * Collective
 */
TestSuite test_level_transfer(const Mat<double>& A, const CoarseSpaceCase& c, const CoarseSpace<double>& cs, int overlap, int local_subdomains, Index aggregate_size)
{
  TestSuite t(std::format("level transfer, {}, overlap {}, {} local subdomains, aggregate size {}", c.name, overlap, local_subdomains, aggregate_size));
  const int rank = mpi_rank();
  const auto& numbering = cs.numbering();
  const auto level = coarse_level(A, cs, aggregate_size);
  std::shared_ptr<Mat<double>> M;
  {
    const auto next = split_hosts(MPI_COMM_WORLD, level.hosts);
    M = next_level_matrix(Dune::ParameterTree{}, cs.numbering(), level.hosted, hosted_blocks(cs, level.aggregates, level.hosts), level.hosts, next.get());
  }
  LevelTransfer<double> transfer(cs, M.get());

  // Our part of a coarse vector: the coefficients of the vectors of our blocks
  const auto first = numbering.first_vector(numbering.first_block(rank));
  const auto n_ours = numbering.first_vector(numbering.first_block(rank + 1)) - first;
  const auto f = [](Index gid) {
    return 1.0 + 0.5 * static_cast<double>(gid);
  };
  const auto g = [](Index gid) {
    return -2.0 + std::cos(static_cast<double>(gid));
  };

  auto ours = create_vec<double>(Dune::ParameterTree{}, n_ours);
  {
    auto view = ours.host_view(ddm::write);
    for (Index k = 0; k < n_ours; ++k) view[k] = f(first + k);
  }
  std::optional<Vec<double>> next;
  if (M) next.emplace(M->create_domain_vector());
  transfer.to_next(ours, next ? &*next : nullptr);
  if (M) {
    const auto& roots = M->communication()->roots();
    {
      const auto view = std::as_const(*next).host_view(ddm::read);
      int wrong = 0;
      for (Index i = 0; i < next->size(); ++i) wrong += view[i] != f(roots[i].gid) ? 1 : 0;
      t.check(wrong == 0, std::format("rank {}: to_next() gives {} of {} local indices of the next level a wrong value", rank, wrong, next->size()));
    }
    auto view = next->host_view(ddm::write);
    for (Index i = 0; i < next->size(); ++i) view[i] = g(roots[i].gid);
  }
  ours.zero();
  transfer.from_next(next ? &*next : nullptr, ours);
  {
    const auto view = ours.host_view(ddm::read);
    int wrong = 0;
    for (Index k = 0; k < n_ours; ++k) wrong += view[k] != g(first + k) ? 1 : 0;
    t.check(wrong == 0, std::format("rank {}: from_next() gives {} of our {} coefficients a wrong value", rank, wrong, n_ours));
  }
  return t;
}

/* next_level_matrix() holds the vectors of the blocks of the hosted aggregates also if they are in none of the keys
 * of its coarse elements: with every block its own aggregate (so every rank hosts its blocks) and no coarse elements,
 * the local indices are the vectors of our blocks, all owned by us, and there are no element blocks. Collective
 */
TestSuite test_next_level_matrix_without_elements(const Mat<double>& A, const CoarseSpace<double>& cs)
{
  TestSuite t("next level matrix without coarse elements");
  const int rank = mpi_rank();
  const auto& numbering = cs.numbering();
  const auto level = coarse_level(A, cs, 1);
  const auto blocks = hosted_blocks(cs, level.aggregates, level.hosts);
  std::shared_ptr<Mat<double>> M;
  {
    const auto next = split_hosts(MPI_COMM_WORLD, level.hosts);
    M = next_level_matrix(Dune::ParameterTree{}, cs.numbering(), HostedElements<double>{}, blocks, level.hosts, next.get());
  }
  t.require(M != nullptr, std::format("rank {}: hosts its blocks, but has no matrix", rank));

  std::vector<Index> expected_gids(numbering.vector_offsets[numbering.first_block(rank + 1)] - numbering.vector_offsets[numbering.first_block(rank)]);
  std::iota(expected_gids.begin(), expected_gids.end(), numbering.vector_offsets[numbering.first_block(rank)]);
  std::vector<Index> gids;
  bool all_ours = true;
  for (const auto& node : M->communication()->roots()) {
    gids.push_back(node.gid);
    all_ours = all_ours && node.rank == rank;
  }
  t.check(gids == expected_gids && all_ours, std::format("rank {}: the local indices are {}, expected {}, all owned by us", rank, logger::join(gids), logger::join(expected_gids)));
  t.check(M->element_blocks() != nullptr && M->element_blocks()->size() == 0, std::format("rank {}: the matrix has element blocks", rank));
  return t;
}
} // namespace

int main(int argc, char** argv)
{
  Dune::MPIHelper::instance(argc, argv);
  TestSuite t;

  const auto L = laplacian(16);
  {
    const auto prec = schwarz(L.A, 1, 3);
    const auto fine = fine_level(*prec);
    const auto geneo = std::ranges::find(coarse_space_cases, "geneo", &CoarseSpaceCase::name);
    t.subTest(test_next_level_matrix_without_elements(*L.A, *coarse_space(*geneo, fine, L.A)));
  }
  for (int overlap : {1, 2})
    for (int local_subdomains : {1, 3}) {
      const auto prec = schwarz(L.A, overlap, local_subdomains);
      const auto fine = fine_level(*prec);
      for (const auto& c : coarse_space_cases) {
        // One rank with one local subdomain has no overlap, so there is no boundary for the harmonic functions
        if (c.harmonic() && mpi_size() == 1 && local_subdomains == 1) continue;
        const auto cs = coarse_space(c, fine, L.A);
        for (Index aggregate_size : {1, 2, 16}) {
          t.subTest(test_coarse_elements_on_hosts(fine, *L.A, c, *cs, overlap, local_subdomains, aggregate_size));
          t.subTest(test_next_level_matrix(fine, *L.A, c, *cs, overlap, local_subdomains, aggregate_size));
          t.subTest(test_level_transfer(*L.A, c, *cs, overlap, local_subdomains, aggregate_size));
        }
      }
    }
  return t.exit();
}
