// Tests of the coarse elements of the multilevel methods: the global numbering of the blocks of a coarse space. Run on
// 1, 2 and 4 ranks.

#include "ddm/coarse_space.hh"
#include "ddm/impl/multivec/istlmultivec.hh"
#include "ddm/index.hh"
#include "ddm/logger.hh"
#include "laplacian.hh"

#include <dune/common/parallel/mpihelper.hh>
#include <dune/common/test/testsuite.hh>
#include <format>
#include <memory>
#include <mpi.h>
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

/* number_blocks() on a coarse space whose ranks have different numbers of blocks, with different numbers of vectors
 * (see blocks_of() and vectors_of()). Every rank computes the expected numbering of all ranks itself, so this also
 * checks that the numbering is the same on all ranks. Collective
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

  const auto numbering = number_blocks(cs);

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
} // namespace

int main(int argc, char** argv)
{
  Dune::MPIHelper::instance(argc, argv);
  TestSuite t;
  t.subTest(test_owner());

  const auto L = laplacian(16);
  t.subTest(test_block_numbering(L));
  return t.exit();
}
