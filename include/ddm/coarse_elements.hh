#pragma once

/** @file coarse_elements.hh
 *  @brief The coarse elements of the multilevel methods.
 *
 *  With the prolongation P = [W_1 ... W_N] (the blocks of the coarse spaces of all ranks, see CoarseSpace) and a matrix
 *  that is the sum of its element blocks, A = sum_e R_e^T A_e R_e, the coarse matrix is
 *
 *    P^H A P = sum_e (R_e P)^H A_e (R_e P).
 *
 *  R_e P only has nonzero columns for the blocks that are nonzero on e, the key of e. So each element gives a dense
 *  block on the vectors of the blocks in its key, the coarse element. The Neumann matrix of a set J of blocks on the
 *  coarse level is the sum of the coarse elements whose key is a subset of J.
 */

#include "ddm/check.hh"
#include "ddm/coarse_space.hh"
#include "ddm/impl/prec/galerkin.hh"
#include "ddm/index.hh"
#include "ddm/logger.hh"
#include "ddm/mat/mat.hh"
#include "ddm/multivec/multivec.hh"
#include "ddm/vec/host_view.hh"

#include <algorithm>
#include <cstddef>
#include <map>
#include <utility>
#include <vector>

namespace ddm {
/** The keys of the element blocks of a matrix for a coarse space: the key of an element is the set of the blocks of the
 *  coarse spaces of all ranks with a basis vector that is nonzero at one of the dofs of the element.
 */
struct ElementKeys {
  std::vector<std::vector<Index>> keys; ///< the distinct keys, each a sorted list of global block ids (see BlockNumbering)
  std::vector<Index> key_of;            ///< for each element block, the position of its key in keys; -1 if no block is nonzero on it
};

namespace detail {
/** The rows of the coarse basis at our original indices, which are the dofs of our elements: for each index, the blocks
 *  (of all ranks) that are nonzero there, with their rows. Our own blocks come from the coarse space, our neighbours'
 *  from the neighbour basis.
 */
template <class T>
struct NonzeroRows {
  struct Entry {
    Index block;        ///< global id of the block (see BlockNumbering)
    std::size_t offset; ///< its row at the index is values[offset], ..., values[offset + n_vectors(block) - 1]
  };

  std::vector<std::vector<Entry>> at; ///< at[i]: the blocks that are nonzero at the original index i
  std::vector<T> values;
};

/** The rows of the coarse basis of cs at our original indices (see NonzeroRows), with neighbours =
 *  neighbour_basis(cs). A row is nonzero if one of its values is not exactly zero. Not collective, the communication
 *  happens in neighbour_basis().
 */
template <class T>
NonzeroRows<T> nonzero_rows(const CoarseSpace<T>& cs, const NeighbourBasis<T>& neighbours)
{
  Logger::ScopedLog sl{Logger::get().registerOrGetEvent("Coarse elements", "basis rows")};
  const auto& numbering = cs.numbering();

  // The rows of A, and so the dofs of its element blocks, are the original indices; the indices >= n_original were
  // added by the overlap and are no dof of any of our elements, so the blocks there do not matter.
  const auto n_original = cs.overlap()->n_original;
  NonzeroRows<T> rows;
  rows.at.resize(n_original);

  // Adds the columns [first, first + count) of row r of the host view V as the row of block at index i, if they are not
  // all zero
  const auto add = [&](Index i, Index block, const auto& V, Index r, Index first, Index count) {
    bool nonzero = false;
    for (Index c = first; c < first + count; ++c) nonzero = nonzero || V(r, c) != T{0};
    if (!nonzero) return;
    rows.at[i].push_back({block, rows.values.size()});
    for (Index c = first; c < first + count; ++c) rows.values.push_back(V(r, c));
  };

  // Our blocks
  const auto first_block = numbering.first_block(cs.overlap()->comm->rank());
  for (Index j = 0; j < std::ssize(cs.blocks()); ++j) {
    const auto& block = cs.blocks()[j];
    const auto& W = *block.vectors;
    const auto view = W.host_view(read);
    for (Index r = 0; r < W.rows(); ++r) {
      const auto i = block.index(r);
      if (i < n_original) add(i, first_block + j, view, r, 0, W.cols()); // see n_original above
    }
  }

  // The blocks of our neighbours: block b of peer q has the columns [first_vector(b), first_vector(b) + n_vectors(b))
  // of the coarse basis, nb.global_offset is the first column of q
  for (const auto& [peer, nb] : neighbours.peers) {
    const auto view = std::as_const(*nb.rows).host_view(read);
    for (Index k = 0; k < std::ssize(nb.indices); ++k) {
      const auto i = nb.indices[k];
      if (i >= n_original) continue; // see n_original above
      for (auto b = numbering.first_block(peer); b < numbering.first_block(peer + 1); ++b) add(i, b, view, k, numbering.first_vector(b) - nb.global_offset, numbering.n_vectors(b));
    }
  }
  return rows;
}
} // namespace detail

/** The keys of the element blocks of A (see ElementKeys and Mat::element_blocks()), with rows = nonzero_rows(cs,
 *  neighbour_basis(cs)) for the coarse space cs on the overlapping index set of A. Not collective.
 */
template <class T>
ElementKeys element_keys(const Mat<T>& A, const detail::NonzeroRows<T>& rows)
{
  Logger::ScopedLog sl{Logger::get().registerOrGetEvent("Coarse elements", "keys")};
  const auto* elements = A.element_blocks();
  DDM_CHECK(elements != nullptr, "element_keys: the matrix was not assembled with -record_values enabled");
  DDM_CHECK(A.rows() == std::ssize(rows.at), "element_keys: the matrix has {} rows, but the coarse space was built for {} indices", A.rows(), rows.at.size());

  // The key of an element is the union over its dofs
  ElementKeys result;
  result.key_of.reserve(elements->size());
  std::map<std::vector<Index>, Index> position; // of each key in result.keys
  std::vector<Index> key;
  for (std::size_t e = 0; e < elements->size(); ++e) {
    key.clear();
    for (auto d : elements->dofs(e))
      for (const auto& entry : rows.at[d]) key.push_back(entry.block);
    std::ranges::sort(key);
    key.erase(std::ranges::unique(key).begin(), key.end());
    if (key.empty()) {
      result.key_of.push_back(-1);
      continue;
    }

    const auto [it, inserted] = position.try_emplace(key, std::ssize(result.keys));
    if (inserted) result.keys.push_back(key);
    result.key_of.push_back(it->second);
  }
  return result;
}
} // namespace ddm
