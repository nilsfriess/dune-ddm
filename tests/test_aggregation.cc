// Tests of the aggregation of the multilevel methods: the block graph. Run on 1, 2 and 4 ranks.

#include "ddm/aggregation.hh"
#include "ddm/coarse_elements.hh"
#include "ddm/coarse_space.hh"
#include "ddm/impl/prec/galerkin.hh"
#include "ddm/index.hh"
#include "ddm/logger.hh"
#include "laplacian.hh"

#include <cstddef>
#include <dune/common/parallel/mpihelper.hh>
#include <dune/common/parallel/mpitraits.hh>
#include <dune/common/test/testsuite.hh>
#include <format>
#include <mpi.h>
#include <numeric>
#include <set>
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
          t.subTest(test_block_graph(*L.A, c, *coarse_space(c, fine, L.A), overlap, local_subdomains));
        }
      }
  }
  return t.exit();
}
