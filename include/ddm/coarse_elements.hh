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

/** The keys of the element blocks of A (see ElementKeys and Mat::element_blocks()). cs is the coarse space on the
 *  overlapping index set of A, numbering = number_blocks(cs) and neighbours = detail::neighbour_basis(cs, numbering). A
 *  basis vector is nonzero at a dof if its value there is not exactly zero. Not collective, the communication happens in
 *  number_blocks() and neighbour_basis().
 */
template <class T>
ElementKeys element_keys(const Mat<T>& A, const CoarseSpace<T>& cs, const BlockNumbering& numbering, const detail::NeighbourBasis<T>& neighbours)
{
  Logger::ScopedLog sl{Logger::get().registerOrGetEvent("Coarse elements", "keys")};
  const auto* elements = A.element_blocks();
  DDM_CHECK(elements != nullptr, "element_keys: the matrix was not assembled with -record_values enabled");
  const auto n_original = cs.overlap()->n_original;
  DDM_CHECK(A.rows() == n_original, "element_keys: the matrix has {} rows, but the coarse space was built for {} indices", A.rows(), n_original);

  // True if row r of the host view V has a nonzero entry in the columns [first, first + count)
  const auto nonzero = [](const auto& V, Index r, Index first, Index count) {
    for (Index c = first; c < first + count; ++c)
      if (V(r, c) != T{0}) return true;
    return false;
  };

  // blocks_at[i]: the blocks that are nonzero at the original index i. The rows of A, and so the dofs of its element
  // blocks, are the original indices; the indices >= n_original were added by the overlap and are no dof of any of our
  // elements, so the blocks there do not matter.
  std::vector<std::vector<Index>> blocks_at(n_original);

  // Our blocks
  const auto first_block = numbering.first_block(cs.overlap()->comm->rank());
  for (Index j = 0; j < std::ssize(cs.blocks()); ++j) {
    const auto& block = cs.blocks()[j];
    const auto& W = *block.vectors;
    const auto view = W.host_view(read);
    for (Index r = 0; r < W.rows(); ++r) {
      const auto i = block.index(r);
      // Indices >= n_original are no dof of our elements (see blocks_at)
      if (i < n_original && nonzero(view, r, 0, W.cols())) blocks_at[i].push_back(first_block + j);
    }
  }

  // The blocks of our neighbours: block b of peer q has the columns [first_vector(b), first_vector(b) + n_vectors(b))
  // of the coarse basis, nb.global_offset is the first column of q
  for (const auto& [peer, nb] : neighbours.peers) {
    const auto view = std::as_const(*nb.rows).host_view(read);
    for (Index k = 0; k < std::ssize(nb.indices); ++k) {
      const auto i = nb.indices[k];
      if (i >= n_original) continue; // no dof of our elements (see blocks_at)
      for (auto b = numbering.first_block(peer); b < numbering.first_block(peer + 1); ++b)
        if (nonzero(view, k, numbering.first_vector(b) - nb.global_offset, numbering.n_vectors(b))) blocks_at[i].push_back(b);
    }
  }

  // The key of an element is the union over its dofs
  ElementKeys result;
  result.key_of.reserve(elements->size());
  std::map<std::vector<Index>, Index> position; // of each key in result.keys
  std::vector<Index> key;
  for (std::size_t e = 0; e < elements->size(); ++e) {
    key.clear();
    for (auto d : elements->dofs(e)) key.insert(key.end(), blocks_at[d].begin(), blocks_at[d].end());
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
