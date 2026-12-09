// Tests of the coarse elements of the multilevel methods: the global numbering of the blocks of a coarse space, the
// keys of the elements and the coarse elements. Run on 1, 2 and 4 ranks.

#include "ddm/coarse_elements.hh"
#include "ddm/coarse_space.hh"
#include "ddm/impl/multivec/istlmultivec.hh"
#include "ddm/index.hh"
#include "ddm/logger.hh"
#include "laplacian.hh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <dune/common/parallel/mpihelper.hh>
#include <dune/common/test/testsuite.hh>
#include <format>
#include <memory>
#include <mpi.h>
#include <string>
#include <utility>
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

// BlockNumbering::owner() on a hand-made numbering in which rank 1 has no blocks
TestSuite test_owner()
{
  TestSuite t("owner");
  const BlockNumbering numbering{.block_offsets = {0, 2, 2, 3}, .vector_offsets = {0, 3, 7, 12}};
  const std::vector<int> owners{0, 0, 2}; // of the blocks 0, 1, 2
  for (Index b = 0; b < 3; ++b) t.check(numbering.owner(b) == owners[b], std::format("block {} belongs to rank {}, but owner() says {}", b, owners[b], numbering.owner(b)));
  return t;
}

// The coarse space of test_block_numbering(): rank r has r % 3 + 1 blocks, and block k of rank r has (r + 2k) % 4
// vectors, some none
Index blocks_of(int r)
{
  return r % 3 + 1;
}

Index vectors_of(int r, Index k)
{
  return (r + 2 * k) % 4;
}

/* CoarseSpace::numbering() of a coarse space whose ranks have different numbers of blocks, with different numbers of
 * vectors (see blocks_of() and vectors_of()). Every rank computes the expected numbering of all ranks itself, so this
 * also checks that the numbering is the same on all ranks. Collective
 */
TestSuite test_block_numbering(const Laplacian& L)
{
  TestSuite t("block numbering");
  const int rank = mpi_rank();
  const int size = mpi_size();

  // The numbering only depends on the number of blocks and vectors. Block k gets the single index k of the overlapping
  // index set, which has more indices than any rank has blocks.
  const auto prec = schwarz(L.A, 1, 1);
  std::vector<CoarseSpace<double>::Block> blocks;
  for (Index k = 0; k < blocks_of(rank); ++k) blocks.push_back({{k}, std::make_shared<IstlMultiVec<double>>(1, vectors_of(rank, k))});
  const CoarseSpace<double> cs(prec->get_overlap(), std::move(blocks));

  const auto& numbering = cs.numbering();

  std::vector<Index> block_offsets{0};
  std::vector<Index> vector_offsets{0};
  for (int r = 0; r < size; ++r) {
    block_offsets.push_back(block_offsets.back() + blocks_of(r));
    for (Index k = 0; k < blocks_of(r); ++k) vector_offsets.push_back(vector_offsets.back() + vectors_of(r, k));
  }
  t.check(numbering.block_offsets == block_offsets, std::format("rank {}: block_offsets are {}, expected {}", rank, logger::join(numbering.block_offsets), logger::join(block_offsets)));
  t.check(numbering.vector_offsets == vector_offsets, std::format("rank {}: vector_offsets are {}, expected {}", rank, logger::join(numbering.vector_offsets), logger::join(vector_offsets)));

  // The accessors for our blocks
  t.check(numbering.first_block(rank) == block_offsets[rank], std::format("rank {}: first_block() is {}, expected {}", rank, numbering.first_block(rank), block_offsets[rank]));
  t.check(numbering.n_blocks(rank) == blocks_of(rank), std::format("rank {}: n_blocks() is {}, expected {}", rank, numbering.n_blocks(rank), blocks_of(rank)));
  for (Index k = 0; k < blocks_of(rank); ++k) {
    const auto b = block_offsets[rank] + k;
    t.check(numbering.first_vector(b) == vector_offsets[b], std::format("rank {}: first_vector({}) is {}, expected {}", rank, b, numbering.first_vector(b), vector_offsets[b]));
    t.check(numbering.n_vectors(b) == vectors_of(rank, k), std::format("rank {}: n_vectors({}) is {}, expected {}", rank, b, numbering.n_vectors(b), vectors_of(rank, k)));
  }

  // The owner of every block
  for (int r = 0; r < size; ++r)
    for (Index b = block_offsets[r]; b < block_offsets[r + 1]; ++b)
      t.check(numbering.owner(b) == r, std::format("rank {}: block {} belongs to rank {}, but owner() says {}", rank, b, r, numbering.owner(b)));
  return t;
}
/* element_keys() for the coarse space cs of case c, against a reference that does not use the neighbour basis: for
 * every block b, an indicator that is 1 where b has a nonzero basis vector on the rank of b and 0 elsewhere, summed over
 * all ranks with Communication::reduce(). The reference key of an element is the set of blocks whose indicator is
 * nonzero at one of its dofs. Also checks that the keys are distinct and sorted, and that some key has several blocks
 * if there are several blocks. Collective
 */
TestSuite test_element_keys(const FineLevel<double>& fine, const Mat<double>& A, const CoarseSpaceCase& c, const CoarseSpace<double>& cs, int overlap, int local_subdomains)
{
  TestSuite t(std::format("element keys, {}, overlap {}, {} local subdomains", c.name, overlap, local_subdomains));
  const int rank = mpi_rank();
  const auto& numbering = cs.numbering();
  const auto keys = element_keys(A, detail::nonzero_rows(cs, detail::neighbour_basis(cs)));

  // The reference: the blocks that are nonzero at each index of the overlapping index set
  std::vector<std::vector<Index>> blocks_at(cs.overlap()->layer.size());
  for (Index b = 0; b < numbering.block_offsets.back(); ++b) {
    auto indicator = fine.A_full->create_range_vector();
    indicator = 0.0;
    if (numbering.owner(b) == rank) {
      const auto& block = cs.blocks()[b - numbering.first_block(rank)];
      const auto& V = *block.vectors;
      const auto V_view = std::as_const(V).host_view(ddm::read);
      auto view = indicator.host_view(ddm::read_write);
      for (Index r = 0; r < V.rows(); ++r)
        for (Index col = 0; col < V.cols(); ++col)
          if (V_view(r, col) != 0.0) view[block.index(r)] = 1;
    }
    cs.overlap()->comm->reduce(indicator);
    const auto view = std::as_const(indicator).host_view(ddm::read);
    for (std::size_t i = 0; i < blocks_at.size(); ++i)
      if (view[i] != 0.0) blocks_at[i].push_back(b);
  }

  const auto& elements = *A.element_blocks();
  t.require(keys.key_of.size() == elements.size(), std::format("rank {}: {} keys for {} elements", rank, keys.key_of.size(), elements.size()));
  int wrong = 0;
  std::string first_wrong;
  for (std::size_t e = 0; e < elements.size(); ++e) {
    std::vector<Index> expected;
    for (auto d : elements.dofs(e)) expected.insert(expected.end(), blocks_at[d].begin(), blocks_at[d].end());
    std::ranges::sort(expected);
    expected.erase(std::ranges::unique(expected).begin(), expected.end());

    const auto k = keys.key_of[e];
    const auto key = k < 0 ? std::vector<Index>{} : keys.keys.at(k);
    if (key != expected && wrong++ == 0) first_wrong = std::format("element {} has the key {}, expected {}", e, logger::join(key), logger::join(expected));
  }
  t.check(wrong == 0, std::format("rank {}: {} of {} elements have a wrong key, e.g. {}", rank, wrong, elements.size(), first_wrong));

  auto sorted_keys = keys.keys;
  std::ranges::sort(sorted_keys);
  t.check(std::ranges::adjacent_find(sorted_keys) == sorted_keys.end(), std::format("rank {}: a key appears twice", rank));
  t.check(std::ranges::all_of(keys.keys, [](const auto& key) { return !key.empty() && std::ranges::is_sorted(key); }), std::format("rank {}: a key is empty or not sorted", rank));

  // Guards against a test that passes because every key is a single block
  long longest = 0;
  for (const auto& key : keys.keys) longest = std::max<long>(longest, std::ssize(key));
  MPI_Allreduce(MPI_IN_PLACE, &longest, 1, MPI_LONG, MPI_MAX, MPI_COMM_WORLD);
  t.check(numbering.block_offsets.back() == 1 || longest >= 2, std::format("rank {}: there are several blocks, but every key has a single one", rank));
  return t;
}
/* The coarse elements of the coarse space cs of case c add up to the coarse matrix A_0 = P^H A P of
 * coarse_matrix_rows(). Both are assembled as dense matrices on all ranks. This needs the basis to vanish at the
 * Dirichlet dofs (A has unit rows there, its element blocks do not), which is checked as well. Collective
 */
TestSuite test_coarse_elements_sum_to_coarse_matrix(const FineLevel<double>& fine, const Mat<double>& A, const CoarseSpaceCase& c, const CoarseSpace<double>& cs, int overlap, int local_subdomains)
{
  TestSuite t(std::format("coarse elements sum to the coarse matrix, {}, overlap {}, {} local subdomains", c.name, overlap, local_subdomains));
  const int rank = mpi_rank();

  const auto dirichlet = detail::overlapping_dirichlet_dofs(A, *fine.A_full, *cs.overlap());
  double at_dirichlet = 0;
  for (const auto& block : cs.blocks()) {
    const auto& W = *block.vectors;
    const auto view = W.host_view(ddm::read);
    for (Index r = 0; r < W.rows(); ++r)
      if (std::ranges::binary_search(dirichlet, block.index(r)))
        for (Index col = 0; col < W.cols(); ++col) at_dirichlet = std::max(at_dirichlet, std::abs(view(r, col)));
  }
  t.check(at_dirichlet == 0, std::format("rank {}: the basis is up to {} at the Dirichlet dofs, not zero", rank, at_dirichlet));

  // Dense n x n matrices, row-major
  const auto n = cs.numbering().vector_offsets.back();
  std::vector<double> from_elements(n * n, 0);
  std::vector<double> from_rows(n * n, 0);

  const auto rows = detail::nonzero_rows(cs, detail::neighbour_basis(cs));
  const auto keys = element_keys(A, rows);
  const auto elements = coarse_elements(A, cs, rows, keys);
  t.check(elements.size() == keys.keys.size(), std::format("rank {}: {} coarse elements for {} keys", rank, elements.size(), keys.keys.size()));
  for (std::size_t b = 0; b < elements.size(); ++b) {
    const auto dofs = elements.dofs(b);
    const auto values = elements.values(b); // column-major
    const auto m = dofs.size();
    for (std::size_t q = 0; q < m; ++q)
      for (std::size_t p = 0; p < m; ++p) from_elements[dofs[p] * n + dofs[q]] += values[q * m + p];
  }

  // The matrix of every block, as in TwoLevelSchwarzPrec
  std::vector<const LocalMat<double>*> A_blocks;
  if (cs.blocks().size() == 1 && cs.blocks()[0].covers_all()) A_blocks.push_back(fine.A_full.get());
  else
    for (const auto& A_sub : fine.A_subs) A_blocks.push_back(&A_sub->local());
  const auto coarse_rows = detail::coarse_matrix_rows<double>(A_blocks, cs);
  auto row = coarse_rows.first_row;
  for (const auto& row_block : coarse_rows.blocks) {
    const auto& V = *row_block.values;
    const auto view = V.host_view(ddm::read);
    for (Index r = 0; r < V.rows(); ++r, ++row)
      for (Index col = 0; col < V.cols(); ++col) from_rows[row * n + row_block.cols[col]] = view(r, col);
  }

  MPI_Allreduce(MPI_IN_PLACE, from_elements.data(), n * n, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, from_rows.data(), n * n, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  double difference = 0;
  double size = 0;
  for (std::size_t k = 0; k < from_rows.size(); ++k) {
    difference = std::max(difference, std::abs(from_elements[k] - from_rows[k]));
    size = std::max(size, std::abs(from_rows[k]));
  }
  t.check(size > 0, std::format("rank {}: the coarse matrix is zero", rank));
  t.check(difference <= 1e-12 * size, std::format("rank {}: the coarse elements differ from the {}x{} coarse matrix by up to {}, its largest entry is {}", rank, n, n, difference, size));
  return t;
}
} // namespace

int main(int argc, char** argv)
{
  Dune::MPIHelper::instance(argc, argv);
  TestSuite t;
  t.subTest(test_owner());

  const auto L = laplacian(16);
  t.subTest(test_block_numbering(L));

  for (int overlap : {1, 2})
    for (int local_subdomains : {1, 3}) {
      const auto prec = schwarz(L.A, overlap, local_subdomains);
      const auto fine = fine_level(*prec);
      for (const auto& c : coarse_space_cases) {
        // One rank with one local subdomain has no overlap, so there is no boundary for the harmonic functions
        if (c.harmonic() && mpi_size() == 1 && local_subdomains == 1) continue;
        const auto cs = coarse_space(c, fine, L.A);
        t.subTest(test_element_keys(fine, *L.A, c, *cs, overlap, local_subdomains));
        t.subTest(test_coarse_elements_sum_to_coarse_matrix(fine, *L.A, c, *cs, overlap, local_subdomains));
      }
    }
  return t.exit();
}
