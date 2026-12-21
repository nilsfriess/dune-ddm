#pragma once

#include "ddm/check.hh"
#include "ddm/coarse_space.hh"
#include "ddm/communication.hh"
#include "ddm/debug/vec_sink.hh"
#include "ddm/impl/prec/coarse_solver.hh"
#include "ddm/index.hh"
#include "ddm/mat/local_mat.hh"
#include "ddm/mat/mat.hh"
#include "ddm/mat/pattern.hh"
#include "ddm/multivec/multivec.hh"
#include "ddm/prec/prec.hh"
#include "ddm/solver/solver.hh"
#include "ddm/vec/host_view.hh"
#include "ddm/logger.hh"

#include <algorithm>
#include <dune/common/parallel/mpitraits.hh>
#include <dune/common/parametertree.hh>
#include <dune/istl/solvercategory.hh>
#include <format>
#include <map>
#include <memory>
#include <mpi.h>
#include <numeric>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace ddm {

namespace detail {
// Tags for the messages of neighbour_basis(), distinct from the ones the exchanges of a Communication use
inline constexpr int neighbour_info_tag = 110;
inline constexpr int neighbour_data_tag = 111;

// The basis of a neighbouring rank, on the indices it shares with us
template <class T>
struct NeighbourRows {
  Index m;                           ///< number of basis vectors of the neighbour
  Index global_offset;               ///< global number of the neighbour's first basis vector
  std::vector<Index> indices;        ///< the shared indices, in our numbering (the neighbour's recv_idx in the reduction indices of the overlap communication)
  std::unique_ptr<MultiVec<T>> rows; ///< row k holds the neighbour's basis vectors at indices[k]
};

template <class T>
struct NeighbourBasis {
  Index global_offset;                   ///< global number of our first basis vector
  std::map<int, NeighbourRows<T>> peers; ///< by rank
};

// Finds the indices idx (of the overlapping index set, in any order) that lie in the block. For each of them, adds its
// row in the block to block_rows and its position in idx to positions.
template <class T>
void find_in_block(const typename CoarseSpace<T>::Block& block, std::span<const Index> idx, std::vector<Index>& block_rows, std::vector<Index>& positions)
{
  block_rows.clear();
  positions.clear();
  for (Index p = 0; p < std::ssize(idx); ++p) {
    if (block.covers_all()) {
      block_rows.push_back(idx[p]);
      positions.push_back(p);
      continue;
    }
    const auto it = std::ranges::lower_bound(block.indices, idx[p]);
    if (it != block.indices.end() && *it == idx[p]) {
      block_rows.push_back(static_cast<Index>(it - block.indices.begin()));
      positions.push_back(p);
    }
  }
}

// Finds the indices that two blocks have in common: their rows in block a and in block b
template <class T>
void find_common(const typename CoarseSpace<T>::Block& a, const typename CoarseSpace<T>::Block& b, std::vector<Index>& rows_a, std::vector<Index>& rows_b)
{
  rows_a.clear();
  rows_b.clear();
  if (a.covers_all() || b.covers_all()) { // such a block is the only one (see CoarseSpace::check()), so a and b are both that block
    rows_a.resize(a.vectors->rows());
    std::iota(rows_a.begin(), rows_a.end(), Index{0});
    rows_b = rows_a;
    return;
  }
  // Both index lists are ascending
  for (std::size_t i = 0, k = 0; i < a.indices.size() && k < b.indices.size();) {
    if (a.indices[i] < b.indices[k]) ++i;
    else if (b.indices[k] < a.indices[i]) ++k;
    else {
      rows_a.push_back(static_cast<Index>(i++));
      rows_b.push_back(static_cast<Index>(k++));
    }
  }
}

// dst(dst_rows[k], first_col + c) = src(src_rows[k], c) for all k and all columns c of src
template <class T>
void copy_rows(const MultiVec<T>& src, std::span<const Index> src_rows, MultiVec<T>& dst, std::span<const Index> dst_rows, Index first_col)
{
  if (src_rows.empty()) return;
  auto tmp = src.create_multivector(std::ssize(src_rows), src.cols());
  src.pack_rows(src_rows, *tmp);
  dst.unpack_rows(*tmp, dst_rows, first_col);
}

// The rows idx (of the overlapping index set, in any order) of the basis of the rank, i.e. of all blocks extended by
// zero and side by side
template <class T>
std::unique_ptr<MultiVec<T>> basis_rows(const CoarseSpace<T>& cs, std::span<const Index> idx)
{
  auto result = cs.blocks[0].vectors->create_multivector(std::ssize(idx), cs.size());
  if (cs.blocks[0].covers_all()) { // the only block, its rows are the rows of the basis
    cs.blocks[0].vectors->pack_rows(idx, *result);
    return result;
  }
  std::vector<Index> block_rows;
  std::vector<Index> positions;
  Index first_col = 0;
  for (const auto& block : cs.blocks) {
    find_in_block<T>(block, idx, block_rows, positions);
    copy_rows(*block.vectors, block_rows, *result, positions, first_col);
    first_col += block.vectors->cols();
  }
  return result;
}

/** Returns the bases of our neighbours on the indices they share with us, i.e. R_ij V_j for every neighbour j. Also
 *  determines where the basis of each rank starts in the global numbering of the coarse basis. Collective.
 */
template <class T>
NeighbourBasis<T> neighbour_basis(const CoarseSpace<T>& cs)
{
  const auto& comm = *cs.overlap->comm;
  const auto& pattern = comm.communication_pattern();
  const auto& shared = pattern.reduction_indices();
  MPI_Comm mpi_comm = pattern.communicator();
  const int rank = comm.rank();

  // The number of basis vectors and the global number of the first one, for us and every neighbour
  struct Info {
    Index m;
    Index global_offset;
  };
  Info mine{cs.size(), 0};
  MPI_Exscan(&mine.m, &mine.global_offset, 1, Dune::MPITraits<Index>::getType(), MPI_SUM, mpi_comm);
  if (rank == 0) mine.global_offset = 0; // MPI_Exscan leaves the result on rank 0 undefined

  std::map<int, Info> infos;
  std::vector<MPI_Request> reqs;
  for (const auto& [peer, _] : shared) {
    MPI_Irecv(&infos[peer], sizeof(Info), MPI_BYTE, peer, neighbour_info_tag, mpi_comm, &reqs.emplace_back());
    MPI_Isend(&mine, sizeof(Info), MPI_BYTE, peer, neighbour_info_tag, mpi_comm, &reqs.emplace_back());
  }
  MPI_Waitall(static_cast<int>(reqs.size()), reqs.data(), MPI_STATUSES_IGNORE);
  reqs.clear();

  // Send the rows of our basis each neighbour shares with us, receive the rows of their bases we share with them. The
  // buffers live on the backend of the basis, the messages go through host views of them.
  // TODO(20261126-093234): Exchange the neighbour basis without going through host views
  NeighbourBasis<T> result;
  result.global_offset = mine.global_offset;
  std::map<int, std::unique_ptr<MultiVec<T>>> send;
  for (const auto& [peer, indices] : shared) {
    const std::vector<Index> send_idx(indices.send_idx.begin(), indices.send_idx.end()); // send_idx holds int, basis_rows() takes Index
    send[peer] = basis_rows(cs, send_idx);

    auto& nb = result.peers[peer];
    nb.m = infos.at(peer).m;
    nb.global_offset = infos.at(peer).global_offset;
    nb.indices.assign(indices.recv_idx.begin(), indices.recv_idx.end());
    nb.rows = cs.blocks[0].vectors->create_multivector(std::ssize(nb.indices), nb.m);
  }

  {
    const auto mpi_type = Dune::MPITraits<T>::getType();
    std::vector<MultiVecHostView<const T>> send_views;
    std::vector<MultiVecHostView<T>> recv_views;
    for (auto& [peer, nb] : result.peers) {
      auto& recv = recv_views.emplace_back(nb.rows->host_view(write));
      MPI_Irecv(recv.data(), static_cast<int>(recv.size()), mpi_type, peer, neighbour_data_tag, mpi_comm, &reqs.emplace_back());
      const auto& out = send_views.emplace_back(send.at(peer)->host_view(read));
      MPI_Isend(out.data(), static_cast<int>(out.size()), mpi_type, peer, neighbour_data_tag, mpi_comm, &reqs.emplace_back());
    }
    MPI_Waitall(static_cast<int>(reqs.size()), reqs.data(), MPI_STATUSES_IGNORE);
  } // the views are released here, so the received data is part of the buffers
  return result;
}

/** Returns our rows of the coarse matrix A_0 = R_0 A R_0^T, where R_0^T contains the basis vectors of all ranks,
 *  extended by zero. Collective.
 *
 *  Our basis comes in blocks (see CoarseSpace), and so do our rows. Block j holds the vectors W_j on its indices, and
 *  A_blocks[j] is the matrix on these indices (the restriction of A, e.g. the matrix of the local subdomain, only its
 *  local matrix is used). The rows of block j are
 *
 *    W_j^H A_j [C_k ...],
 *
 *  where each C_k is a group of basis vectors (a block of ours or the basis of a neighbouring rank) restricted to the
 *  indices of block j. Only groups that share indices with block j are used: the others give zero. This only needs the
 *  matrix on the indices of block j, because W_j vanishes on the outermost layer of its indices: only the rows of A_j
 *  on that layer miss columns of A, and W_j^H removes exactly these rows. The result is only correct for such a basis.
 *
 *  The coarse basis vectors are numbered globally rank by rank, and within a rank block by block, so our rows are
 *  the numbers of our basis vectors. Row block j holds the rows of the vectors of block j; values is dense, and cols[c]
 *  is the global number of its column c.
 */
template <class T>
CoarseRows<T> coarse_matrix_rows(std::span<const std::shared_ptr<const Mat<T>>> A_blocks, const CoarseSpace<T>& cs)
{
  DDM_CHECK(A_blocks.size() == cs.blocks.size(), "coarse_matrix_rows: {} matrices for {} blocks", A_blocks.size(), cs.blocks.size());
  const auto neighbours = neighbour_basis(cs);

  // The global number of the first vector of each of our blocks
  std::vector<Index> block_offset(cs.blocks.size());
  Index offset = neighbours.global_offset;
  for (std::size_t k = 0; k < cs.blocks.size(); ++k) {
    block_offset[k] = offset;
    offset += cs.blocks[k].vectors->cols();
  }

  // A group of basis vectors that can couple with block j: src holds the vectors, rows src_rows of src are the rows
  // dst_rows of block j
  struct Group {
    Index global_offset;
    const MultiVec<T>* src;
    std::vector<Index> src_rows;
    std::vector<Index> dst_rows;
  };

  CoarseRows<T> rows;
  rows.first_row = neighbours.global_offset;
  rows.n_rows = cs.size();
  for (std::size_t j = 0; j < cs.blocks.size(); ++j) {
    const auto& W = *cs.blocks[j].vectors;
    const auto& A_j = A_blocks[j]->local();
    DDM_CHECK(A_j.rows() == W.rows() && A_j.cols() == W.rows(), "coarse_matrix_rows: matrix {} is {}x{}, but block {} has {} rows", j, A_j.rows(), A_j.cols(), j, W.rows());

    auto& row_block = rows.blocks.emplace_back();
    std::vector<Group> groups;
    for (const auto& [peer, nb] : neighbours.peers) {
      Group g{nb.global_offset, nb.rows.get(), {}, {}};
      find_in_block<T>(cs.blocks[j], nb.indices, g.dst_rows, g.src_rows);
      if (!g.dst_rows.empty()) groups.push_back(std::move(g));
    }
    for (std::size_t k = 0; k < cs.blocks.size(); ++k) {
      Group g{block_offset[k], cs.blocks[k].vectors.get(), {}, {}};
      find_common<T>(cs.blocks[j], cs.blocks[k], g.dst_rows, g.src_rows);
      if (!g.dst_rows.empty()) groups.push_back(std::move(g));
    }
    std::ranges::sort(groups, {}, &Group::global_offset);

    // C = [C_k ...], the groups side by side on the rows of block j
    Index cols = 0;
    for (const auto& g : groups) cols += g.src->cols();
    auto C = W.create_multivector(W.rows(), cols);
    row_block.cols.reserve(cols);
    for (const auto& g : groups) {
      copy_rows(*g.src, g.src_rows, *C, g.dst_rows, std::ssize(row_block.cols));
      for (Index c = 0; c < g.src->cols(); ++c) row_block.cols.push_back(g.global_offset + c);
    }

    // values = W_j^H A_j C, with a single pass over the matrix for all groups
    auto AC = A_j.create_range_multivector(cols);
    A_j.spmm(*C, *AC);
    row_block.values = W.create_multivector(W.cols(), cols);
    W.dot(*AC, *row_block.values);
  }
  return rows;
}
} // namespace detail

/** Coarse correction z = R_0^T A_0^{-1} R_0 r, where R_0^T contains the coarse basis vectors of all subdomains,
 *  extended by zero, and A_0 = R_0 A R_0^T is the coarse matrix (see detail::coarse_matrix_rows()).
 *
 *  Every rank computes the rows of A_0 of its basis vectors. A CoarseSolver solves the coarse problem with them (see
 *  create_coarse_solver()): on rank 0 after gathering them there, or with PETSc on the rows where they are. Not
 *  registered: the coarse space has to be built by someone else (e.g. a two-level preconditioner).
 *
 *  @config the subtree `coarse` of TwoLevelSchwarzPrec
 *  - `type`:         rank0 | petsc, the solver of the coarse problem (default rank0, see create_coarse_solver()), and
 *                    the keys of that solver (Rank0CoarseSolver, PetscCoarseSolver)
 *  - `save_vectors`: number of basis vectors of the debug rank that are passed to the debug vector sink (see
 *                    debug::VecSink, default -1: none)
 *
 *  @ingroup precs
 */
template <class T>
class CoarseCorrection final : public Prec<T> {
public:
  /** Builds our rows of the coarse matrix of the coarse space `cs` and sets up the coarse solver with them. Collective.
   *
   *  `A_blocks[b]` is the restriction of `A` to the indices of block `b` of the coarse space (with a single block, to
   *  the whole overlapping index set), e.g. the matrix of a local subdomain. They are only used in the constructor.
   */
  CoarseCorrection(const Dune::ParameterTree& config, std::shared_ptr<const Mat<T>> A, std::span<const std::shared_ptr<const Mat<T>>> A_blocks, std::shared_ptr<const CoarseSpace<T>> cs)
      : Prec<T>(std::move(A))
      , cs_(std::move(cs))
      , apply_event_(Logger::get().registerOrGetEvent("Coarse correction", "apply"))
  {
    Logger::ScopedLog sl{Logger::get().registerOrGetEvent("Coarse correction", "setup")};
    DDM_CHECK(cs_->overlap->n_original == this->mat()->rows(), "coarse correction: the coarse space was built for {} indices, but the matrix has {} rows", cs_->overlap->n_original,
              this->mat()->rows());

    const auto& V0 = *cs_->blocks[0].vectors; // only used to create vectors with the backend of the basis
    const auto n_ovlp = static_cast<Index>(cs_->overlap->layer.size());
    d_.emplace(create_vector(V0, n_ovlp));
    x_.emplace(create_vector(V0, n_ovlp));
    c_.emplace(create_vector(V0, cs_->size()));

    // Buffers for the blocks in apply()
    Index first_row = 0;
    for (const auto& block : cs_->blocks) {
      auto& buffer = buffers_.emplace_back();
      const auto m = block.vectors->cols();
      buffer.coarse_rows.resize(m);
      std::iota(buffer.coarse_rows.begin(), buffer.coarse_rows.end(), first_row);
      first_row += m;
      buffer.c.emplace(create_vector(*block.vectors, m));
      if (!block.covers_all()) {
        buffer.d.emplace(create_vector(*block.vectors, block.vectors->rows()));
        buffer.y.emplace(create_vector(*block.vectors, block.vectors->rows()));
      }
    }

    // With phase barriers (see Logger::set_phase_barriers()), the coarse solver starts on all ranks at the same time,
    // so its events do not include waiting for the rows of other ranks
    const MPI_Comm comm = cs_->overlap->comm->communication_pattern().communicator();
    CoarseRows<T> rows;
    {
      Logger::ScopedLog sl_rows{Logger::get().registerOrGetEvent("Coarse correction", "rows")};
      rows = detail::coarse_matrix_rows(A_blocks, *cs_);
    }
    Logger::get().phase_barrier(comm);
    coarse_solver_ = create_coarse_solver<T>(config, comm, rows, *this->mat());

    // Visualise the basis vectors of the debug rank if the user has installed a vector sink. Every vector takes a
    // reduction over all ranks, so all ranks loop over the number of vectors of the debug rank
    auto save_vectors = config.get("save_vectors", -1);
    if (save_vectors > 0 and debug::has_vec_sink<T>()) {
      const int debug_rank = debug::vec_sink_debug_rank<T>();
      Index n_save = std::min<Index>(cs_->size(), save_vectors);
      MPI_Bcast(&n_save, 1, Dune::MPITraits<Index>::getType(), debug_rank, this->mat()->communication()->communication_pattern().communicator());
      auto v = create_vector(V0, n_ovlp);
      auto v_novlp = this->mat()->create_domain_vector();
      for (Index i = 0; i < n_save; ++i) {
        v.zero();
        if (debug_rank == this->mat()->communication()->rank()) {
          // Basis vector i is column col of block b
          std::size_t b = 0;
          Index col = i;
          for (; col >= cs_->blocks[b].vectors->cols(); ++b) col -= cs_->blocks[b].vectors->cols();
          const auto& block = cs_->blocks[b];
          if (block.covers_all()) v = column(*block.vectors, col);
          else v.multivec().unpack_rows(*block.vectors->columns(col, 1), block.indices, 0);
        }
        cs_->overlap->comm->reduce(v);
        v_novlp.copy_n_from(v, v_novlp.size());
        debug::add_vec_to_sink(std::format("basis{:04d}", i), v_novlp);
      }
    }
  }

  Dune::SolverCategory::Category category() const override { return this->mat()->category(); }

private:
  /// Implements apply() for one vector. Collective.
  void do_apply(Vec<T>& z, const Vec<T>& r) override
  {
    Logger::ScopedLog sl{apply_event_};
    restrict_to_coarse(r);
    coarse_solver_->solve(*c_);
    prolongate(z);
  }

  // Restriction: c_ = our part of R_0 r, i.e. W_b^H r on the indices of block b, for every block b. r must be
  // consistent. Collective
  void restrict_to_coarse(const Vec<T>& r)
  {
    // r is consistent, so the owners of the overlap indices have the right values
    d_->copy_n_from(r, cs_->overlap->n_original);
    cs_->overlap->comm->broadcast(*d_);

    for (std::size_t b = 0; b < cs_->blocks.size(); ++b) {
      const auto& block = cs_->blocks[b];
      auto& buffer = buffers_[b];
      if (block.covers_all()) block.vectors->dot(d_->multivec(), buffer.c->multivec());
      else {
        d_->multivec().pack_rows(block.indices, buffer.d->multivec());
        block.vectors->dot(buffer.d->multivec(), buffer.c->multivec());
      }
      c_->multivec().unpack_rows(buffer.c->multivec(), buffer.coarse_rows, 0);
    }
  }

  // Prolongation: z = R_0^T x_0, with our part of x_0 in c_. This is the sum of W_b x_b over all blocks of all ranks,
  // which the reduction makes consistent. Collective
  void prolongate(Vec<T>& z)
  {
    x_->zero();
    for (std::size_t b = 0; b < cs_->blocks.size(); ++b) {
      const auto& block = cs_->blocks[b];
      auto& buffer = buffers_[b];
      c_->multivec().pack_rows(buffer.coarse_rows, buffer.c->multivec());
      if (block.covers_all()) block.vectors->mult(buffer.c->multivec(), x_->multivec()); // the only block
      else {
        block.vectors->mult(buffer.c->multivec(), buffer.y->multivec());
        x_->multivec().add_rows(buffer.y->multivec(), block.indices);
      }
    }
    cs_->overlap->comm->reduce(*x_);
    z.copy_n_from(*x_, cs_->overlap->n_original);
  }

  /// Not supported, aborts: the coarse space would have to be rebuilt too, so the owner of the coarse space creates a
  /// new coarse correction instead.
  void do_update() override { TODO("CoarseCorrection::do_update"); }

  void do_info() const override
  {
    logger::info("Coarse correction");
    logger::increase_indent();
    coarse_solver_->info();
    logger::decrease_indent();
  }

  std::shared_ptr<const CoarseSpace<T>> cs_;
  std::unique_ptr<CoarseSolver<T>> coarse_solver_;

  std::optional<Vec<T>> d_; ///< defect on the overlapping index set
  std::optional<Vec<T>> x_; ///< correction on the overlapping index set
  std::optional<Vec<T>> c_; ///< our part of the coarse defect and of the coarse solution

  // Buffers of one block of the coarse space for apply()
  struct BlockBuffers {
    std::vector<Index> coarse_rows; ///< the rows of c_ that belong to the block
    std::optional<Vec<T>> c;        ///< the block's part of c_
    std::optional<Vec<T>> d;        ///< the defect on the block's indices (not for a block that covers all indices)
    std::optional<Vec<T>> y;        ///< the correction on the block's indices (not for a block that covers all indices)
  };
  std::vector<BlockBuffers> buffers_;

  Logger::Event* apply_event_;
};
} // namespace ddm
