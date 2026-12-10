// Tests of the next level of the multilevel methods: the coarse elements on the hosts. Run on 1, 2 and 4 ranks.

#include "ddm/aggregation.hh"
#include "ddm/coarse_elements.hh"
#include "ddm/coarse_level.hh"
#include "ddm/coarse_space.hh"
#include "ddm/impl/prec/galerkin.hh"
#include "ddm/index.hh"
#include "ddm/logger.hh"
#include "laplacian.hh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <dune/common/parallel/mpihelper.hh>
#include <dune/common/test/testsuite.hh>
#include <format>
#include <map>
#include <mpi.h>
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
} // namespace

int main(int argc, char** argv)
{
  Dune::MPIHelper::instance(argc, argv);
  TestSuite t;

  const auto L = laplacian(16);
  for (int overlap : {1, 2})
    for (int local_subdomains : {1, 3}) {
      const auto prec = schwarz(L.A, overlap, local_subdomains);
      const auto fine = fine_level(*prec);
      for (const auto& c : coarse_space_cases) {
        // One rank with one local subdomain has no overlap, so there is no boundary for the harmonic functions
        if (c.harmonic() && mpi_size() == 1 && local_subdomains == 1) continue;
        const auto cs = coarse_space(c, fine, L.A);
        for (Index aggregate_size : {1, 2, 16}) t.subTest(test_coarse_elements_on_hosts(fine, *L.A, c, *cs, overlap, local_subdomains, aggregate_size));
      }
    }
  return t.exit();
}
