#pragma once

#include "ddm/check.hh"
#include "ddm/index.hh"
#include "ddm/multivec/multivec.hh"
#include "ddm/overlap.hh"

#include <algorithm>
#include <cstddef>
#include <dune/common/parallel/mpitraits.hh>
#include <memory>
#include <mpi.h>
#include <numeric>
#include <span>
#include <utility>
#include <vector>

namespace ddm {
// A global numbering for
// - every block of the coarse space, and
// - every vector in the coarse space
// Wherever this struct is used, it is assumed that all ranks have the
// same data stored.
struct BlockNumbering {
  std::vector<Index> block_offsets;  // size P+1: rank r has blocks [block_offsets[r], block_offsets[r+1]) (last element = number of blocks N)
  std::vector<Index> vector_offsets; // size N+1: block b consists of vectors [vector_offsets[b], vector_offsets[b+1]) (last element = number of vectors, i.e. size of coarse matrix)

  Index first_block(int rank) const
  {
    return block_offsets[rank];
  }

  Index n_blocks(int rank) const
  {
    return block_offsets[rank + 1] - block_offsets[rank];
  }

  Index first_vector(Index block) const
  {
    return vector_offsets[block];
  }

  Index n_vectors(Index block) const
  {
    return vector_offsets[block + 1] - vector_offsets[block];
  }

  // The rank that has the block: the last rank whose first block is <= block (ranks without blocks are skipped, they
  // have the same first block as the next rank)
  int owner(Index block) const
  {
    return std::ranges::upper_bound(block_offsets, block) - block_offsets.begin() - 1;
  }

  // The block the vector belongs to: the last block whose first vector is <= vector (blocks without vectors are
  // skipped like ranks in owner())
  Index block_of_vector(Index vector) const
  {
    return std::ranges::upper_bound(vector_offsets, vector) - vector_offsets.begin() - 1;
  }
};

namespace detail {
// Given the number of vectors of each block of the coarse space (of each rank), computes a global numbering of the
// coarse space blocks, and the vectors inside the blocks. The BlockNumbering struct that is returned coincides on all
// ranks. Collective (see CoarseSpace, which calls it).
inline BlockNumbering number_blocks(const Communication& comm, std::span<const Index> block_sizes)
{
  MPI_Comm mpi_comm = comm.communication_pattern().communicator();
  MPI_Datatype index_type = Dune::MPITraits<Index>::getType();
  const int rank = comm.rank();

  // Exchange how many blocks every rank has
  std::vector<Index> counts(comm.size(), 0);
  counts[rank] = std::ssize(block_sizes);
  MPI_Allgather(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL, counts.data(), 1, index_type, mpi_comm);

  BlockNumbering numbering;
  numbering.block_offsets.assign(comm.size() + 1, 0);
  std::inclusive_scan(counts.begin(), counts.end(), numbering.block_offsets.begin() + 1);

  // Exchange how many vectors each block holds. Rank r's blocks go to positions
  // block_offsets[r], ...; with MPI_IN_PLACE, each rank's contribution is taken from
  // its own positions in the receive buffer.
  const auto n_blocks = numbering.block_offsets.back();
  std::vector<Index> sizes(n_blocks, 0);
  std::ranges::copy(block_sizes, sizes.begin() + numbering.block_offsets[rank]);

  const std::vector<int> recv_counts(counts.begin(), counts.end());
  const std::vector<int> displs(numbering.block_offsets.begin(), numbering.block_offsets.end() - 1);
  MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL, sizes.data(), recv_counts.data(), displs.data(), index_type, mpi_comm);

  numbering.vector_offsets.assign(n_blocks + 1, 0);
  std::inclusive_scan(sizes.begin(), sizes.end(), numbering.vector_offsets.begin() + 1);
  return numbering;
}
} // namespace detail

/** The coarse basis vectors of one rank, defined on its overlapping index set.
 *
 *  The vectors are stored in blocks, one per local subdomain (see partition_matrix_with_overlap()). A block only holds
 *  the entries of its vectors on its local subdomain, they are zero everywhere else. The basis of the rank is all
 *  blocks side by side: first the vectors of block 0, then those of block 1, and so on. With one subdomain per rank,
 *  there is a single block that covers the whole overlapping index set.
 *
 *  The constructors also number the blocks and vectors of all ranks (see numbering()), so they are collective on the
 *  communicator of the overlapping index set.
 */
template <class T>
class CoarseSpace {
public:
  struct Block {
    std::vector<Index> indices;           ///< the indices of the overlapping index set the rows of `vectors` belong to, ascending; empty if the block covers all of them
    std::shared_ptr<MultiVec<T>> vectors; ///< one column per basis vector

    // True if the block covers the whole overlapping index set
    bool covers_all() const
    {
      return indices.empty();
    }

    // The index of the overlapping index set that row r of `vectors` belongs to
    Index index(Index r) const
    {
      return covers_all() ? r : indices[r];
    }
  };

  // A single block that covers the whole overlapping index set
  CoarseSpace(std::shared_ptr<const Overlap> overlap, std::shared_ptr<MultiVec<T>> basis)
      : overlap_(std::move(overlap))
  {
    blocks_.push_back({{}, std::move(basis)});
    check();
    number();
  }

  CoarseSpace(std::shared_ptr<const Overlap> overlap, std::vector<Block> blocks)
      : overlap_(std::move(overlap))
      , blocks_(std::move(blocks))
  {
    check();
    number();
  }

  // The overlapping index set the basis is defined on
  const std::shared_ptr<const Overlap>& overlap() const
  {
    return overlap_;
  }

  const std::vector<Block>& blocks() const
  {
    return blocks_;
  }

  // The global numbering of the blocks and vectors of all ranks, the same on all ranks
  const BlockNumbering& numbering() const
  {
    return numbering_;
  }

  // The number of basis vectors of the rank
  Index size() const
  {
    Index n = 0;
    for (const auto& block : blocks_) n += block.vectors->cols();
    return n;
  }

private:
  void check() const
  {
    DDM_CHECK(!blocks_.empty(), "CoarseSpace: needs at least one block");
    const auto n = static_cast<Index>(overlap_->layer.size());
    for (std::size_t b = 0; b < blocks_.size(); ++b) {
      const auto& block = blocks_[b];
      DDM_CHECK(block.vectors != nullptr, "CoarseSpace: block {} has no vectors", b);
      DDM_CHECK(!block.covers_all() || blocks_.size() == 1, "CoarseSpace: a block that covers the whole overlapping index set must be the only one");
      const auto rows = block.covers_all() ? n : std::ssize(block.indices);
      DDM_CHECK(block.vectors->rows() == rows, "CoarseSpace: block {} has {} rows, but {} indices", b, block.vectors->rows(), rows);
    }
  }

  void number()
  {
    std::vector<Index> sizes;
    sizes.reserve(blocks_.size());
    for (const auto& block : blocks_) sizes.push_back(block.vectors->cols());
    numbering_ = detail::number_blocks(*overlap_->comm, sizes);
  }

  std::shared_ptr<const Overlap> overlap_;
  std::vector<Block> blocks_;
  BlockNumbering numbering_;
};
} // namespace ddm
