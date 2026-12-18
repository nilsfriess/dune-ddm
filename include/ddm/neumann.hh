#pragma once

#include "ddm/check.hh"
#include "ddm/index.hh"
#include "ddm/logger.hh"
#include "ddm/mat/assembly.hh"
#include "ddm/mat/mat.hh"
#include "ddm/overlap.hh"
#include "ddm/region.hh"
#include "ddm/sparse_exchange.hh"

#include <algorithm>
#include <cstddef>
#include <dune/common/parametertree.hh>
#include <map>
#include <memory>
#include <mpi.h>
#include <numeric>
#include <span>
#include <utility>
#include <vector>

namespace ddm {
namespace detail {
// Tags for the three exchanges in the constructor of NeumannAssembler. Consecutive sparse_exchange() calls need
// different tags: a rank can still be receiving the messages of one call when a neighbour already sends the next ones.
inline constexpr int neumann_sizes_tag = 120;
inline constexpr int neumann_positions_tag = 121;
inline constexpr int neumann_values_tag = 122;
} // namespace detail

/** Builds Neumann matrices on regions of our overlapping subdomain, e.g. the whole subdomain, a ring along its boundary
 *  or a local subdomain.
 *
 *  The Neumann matrix of a region is the sum of the element blocks of all ranks whose dofs all lie in the region. This
 *  needs a matrix A that was assembled element by element with value recording enabled, so that every rank has the
 *  blocks of its own elements. The constructor collects the blocks of our neighbours that lie inside of our overlapping
 *  subdomain, once. They are kept as separate blocks (not summed up), so that the Neumann matrix of any region can then
 *  be built without communication, see matrix().
 *
 *  @ingroup subdomains
 */
template <class T>
class NeumannAssembler {
public:
  /** Receives the element blocks of our neighbours with all dofs inside of our overlapping subdomain (described by
   *  ovlp), i.e. the blocks whose dofs the neighbour all shares with us. Collective.
   */
  NeumannAssembler(std::shared_ptr<const Mat<T>> A, std::shared_ptr<const Overlap> ovlp)
      : A_(std::move(A))
      , ovlp_(std::move(ovlp))
  {
    Logger::ScopedLog sl{Logger::get().registerOrGetEvent("Neumann", "exchange")};
    DDM_CHECK(A_ != nullptr, "NeumannAssembler: matrix is nullptr");
    const auto* element_blocks = A_->element_blocks();
    DDM_CHECK(element_blocks != nullptr, "NeumannAssembler: Matrix was not assembled with -record_values enabled but this is required for Neumann matrix assembly");
    DDM_CHECK(A_->rows() == ovlp_->n_original, "NeumannAssembler: matrix has {} rows, but the overlap was created for {} indices", A_->rows(), ovlp_->n_original);

    const auto n_original = ovlp_->n_original; // The number of indices that were in the original index set

    const auto& pattern = ovlp_->comm->communication_pattern();
    const auto& shared = pattern.reduction_indices();
    MPI_Comm mpi_comm = pattern.communicator();

    // shared[peer].send_idx are the indices of the overlapping index set that we share with the peer, and
    // shared[peer].recv_idx are the same indices in the same order (the order is by owner and global id, so both ranks
    // agree on it). Position k in our send_idx for the peer is therefore the same dof as position k in the peer's
    // recv_idx for us, and we send dofs as such positions.
    //
    // An element block goes to a peer if the peer shares all of its dofs with us. For every peer, we send three lists:
    // the number of dofs of every block, the positions of their dofs and their values.
    //
    // pos[i] = k if send_idx[k] == i for the current peer, -1 if i is not shared with it. It is filled for one peer at a
    // time and reset afterwards. Our element blocks only contain original indices, so pos only has entries for them, and
    // the indices in send_idx that were added by the overlap (those >= n_original) are skipped.
    std::map<int, std::vector<Index>> sizes_out;
    std::map<int, std::vector<Index>> positions_out;
    std::map<int, std::vector<T>> values_out;
    std::vector<Index> pos(n_original, -1);
    for (const auto& [peer, idx] : shared) {
      for (std::size_t k = 0; k < idx.send_idx.size(); ++k)
        if (idx.send_idx[k] < n_original) pos[idx.send_idx[k]] = static_cast<Index>(k);

      auto& sizes = sizes_out[peer];
      auto& positions = positions_out[peer];
      auto& values = values_out[peer];
      for (std::size_t b = 0; b < element_blocks->size(); ++b) {
        const auto dofs = element_blocks->dofs(b);
        if (!std::ranges::all_of(dofs, [&](Index d) { return pos[d] >= 0; })) continue;

        sizes.push_back(std::ssize(dofs));
        for (auto d : dofs) positions.push_back(pos[d]);
        const auto block_values = element_blocks->values(b);
        values.insert(values.end(), block_values.begin(), block_values.end());
      }

      for (auto i : idx.send_idx)
        if (i < n_original) pos[i] = -1;
    }

    const auto sizes_in = sparse_exchange(mpi_comm, detail::neumann_sizes_tag, sizes_out);
    const auto positions_in = sparse_exchange(mpi_comm, detail::neumann_positions_tag, positions_out);
    const auto values_in = sparse_exchange(mpi_comm, detail::neumann_values_tag, values_out);

    // Indexing our recv_idx for the peer with the received positions gives the dofs in the overlapping index set
    std::vector<Index> dofs;
    for (const auto& [peer, sizes] : sizes_in) {
      const auto& recv_idx = shared.at(peer).recv_idx;
      const auto& positions = positions_in.at(peer);
      const auto& values = values_in.at(peer);
      std::size_t p = 0; // the next entry of positions
      std::size_t v = 0; // the next entry of values
      for (auto size : sizes) {
        const auto n = static_cast<std::size_t>(size);
        DDM_ASSERT(p + n <= positions.size() && v + n * n <= values.size(), "NeumannAssembler: peer {} sent fewer dofs or values than its block sizes need", peer);
        dofs.clear();
        for (std::size_t m = 0; m < n; ++m) dofs.push_back(recv_idx[positions[p++]]);
        received_.add(dofs, std::span(values).subspan(v, n * n));
        v += n * n;
      }
      DDM_ASSERT(p == positions.size() && v == values.size(), "NeumannAssembler: peer {} sent more dofs or values than its block sizes need", peer);
    }
  }

  /** @brief Get the Neumann matrix on a region of our overlapping subdomain
   *
   *  The matrix lives on the region and is numbered by it: it is the sum of our and our neighbours' element blocks with
   *  all dofs in the region. For a region smaller than the subdomain (e.g. a ring), this gives Neumann conditions on
   *  its boundary towards the rest of the subdomain as well.
   *
   *  The local matrix is created with \p config (see create_local_mat_like(): without a type, it has the type of
   *  A's local matrix). Dirichlet conditions are not applied, the element blocks are recorded before them. Not
   *  collective, all communication happens in the constructor.
   **/
  std::shared_ptr<LocalMat<T>> matrix(const Dune::ParameterTree& config, const Region& region) const
  {
    Logger::ScopedLog sl{Logger::get().registerOrGetEvent("Neumann", "matrix")};
    DDM_CHECK(region.subdomain_size() == std::ssize(ovlp_->layer), "NeumannAssembler: the region was created for {} indices, but the overlap has {}", region.subdomain_size(), ovlp_->layer.size());

    // Calls f(dofs, values) for every block (ours and the received ones) with all dofs in the region, with its dofs in
    // the numbering of the region. In the whole subdomain, these are all blocks, and the region numbers its indices like
    // the subdomain. Otherwise, only the blocks anchored in the region can lie inside of it, see blocks_with_anchor().
    std::vector<Index> region_dofs;
    const auto for_each_block_in_region = [&](auto&& f) {
      if (region.is_subdomain()) {
        for (std::size_t block = 0; block < n_blocks(); ++block) f(block_dofs(block), block_values(block));
        return;
      }

      for (auto i : region.indices()) {
        for (auto block : blocks_with_anchor(i)) {
          // Translate the dofs to the region's numbering, skip the block if one is outside
          region_dofs.clear();
          bool inside = true;
          for (auto d : block_dofs(block)) {
            const auto k = region.region_index(d);
            inside = inside && k >= 0;
            if (!inside) break;
            region_dofs.push_back(k);
          }
          if (!inside) continue;

          f(std::span<const Index>(region_dofs), block_values(block));
        }
      }
    };

    Pattern pattern(region.size(), region.size());
    for_each_block_in_region([&](auto dofs, auto /*values*/) {
      for (auto i : dofs)
        for (auto j : dofs) pattern.add(i, j);
    });
    pattern.finalize();

    auto N = create_local_mat_like<T>(config, pattern, A_->local());
    for_each_block_in_region([&](auto dofs, auto values) { N->add_values(dofs, dofs, values); });
    N->assemble();
    return N;
  }

private:
  // Block id: our blocks are 0, ..., n - 1 (n = A_->element_blocks()->size()), the received ones n, n + 1, ... Both kinds
  // are numbered by the overlapping index set: our blocks only contain original indices, which have the same number in
  // the overlapping index set.
  std::size_t n_blocks() const
  {
    return A_->element_blocks()->size() + received_.size();
  }

  std::span<const Index> block_dofs(std::size_t id) const
  {
    const auto* own = A_->element_blocks();
    return id < own->size() ? own->dofs(id) : received_.dofs(id - own->size());
  }

  std::span<const T> block_values(std::size_t id) const
  {
    const auto* own = A_->element_blocks();
    return id < own->size() ? own->values(id) : received_.values(id - own->size());
  }

  // The ids of the blocks whose anchor is `anchor`. The anchor of a block is its first dof: a block can only lie in a
  // region if its anchor does. Builds the lists on the first call.
  std::span<const std::size_t> blocks_with_anchor(Index anchor) const
  {
    if (block_anchor_offsets_.empty()) build_block_anchor_lists();

    const auto first = static_cast<std::size_t>(block_anchor_offsets_[anchor]);
    const auto last = static_cast<std::size_t>(block_anchor_offsets_[anchor + 1]);
    return std::span<const std::size_t>(block_anchors_).subspan(first, last - first);
  }

  // Fills block_anchors_ and block_anchor_offsets_: counts the blocks of every anchor, then puts each block id into the
  // range of its anchor
  void build_block_anchor_lists() const
  {
    std::vector<Index> block_anchor_counters(ovlp_->layer.size(), 0);
    for (std::size_t block = 0; block < n_blocks(); ++block) {
      auto anchor_dof = block_dofs(block)[0];
      block_anchor_counters[anchor_dof]++;
    }

    block_anchor_offsets_.assign(block_anchor_counters.size() + 1, 0);
    std::inclusive_scan(block_anchor_counters.begin(), block_anchor_counters.end(), block_anchor_offsets_.begin() + 1);
    block_anchors_.resize(block_anchor_offsets_.back());
    std::fill(block_anchor_counters.begin(), block_anchor_counters.end(), 0);
    for (std::size_t block = 0; block < n_blocks(); ++block) {
      auto anchor_dof = block_dofs(block)[0];
      block_anchors_[block_anchor_offsets_[anchor_dof] + block_anchor_counters[anchor_dof]] = block;
      block_anchor_counters[anchor_dof]++;
    }
  }

  std::shared_ptr<const Mat<T>> A_; ///< the matrix whose element blocks the Neumann matrices are built from
  std::shared_ptr<const Overlap> ovlp_;
  ElementBlocks<T> received_; ///< the neighbours' blocks inside of our overlapping subdomain, numbered by the overlapping index set
  /// The block ids grouped by their anchor (see blocks_with_anchor()): those with anchor i are at
  /// block_anchors_[block_anchor_offsets_[i], block_anchor_offsets_[i + 1]). They are mutable because the first call of
  /// matrix() for a region that is not the whole subdomain builds them, so matrix() must not be called concurrently.
  mutable std::vector<std::size_t> block_anchors_;
  mutable std::vector<Index> block_anchor_offsets_;
};
} // namespace ddm
