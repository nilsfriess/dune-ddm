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
#include "ddm/mat/assembly.hh"
#include "ddm/mat/mat.hh"
#include "ddm/multivec/multivec.hh"
#include "ddm/vec/host_view.hh"

#include <algorithm>
#include <cstddef>
#include <dune/common/math.hh>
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

/** The coarse elements of A for the coarse space cs (see the top of this file), with rows = nonzero_rows(cs,
 *  neighbour_basis(cs)) and keys = element_keys(A, rows). There is one dense block per key K, on the global numbers of
 *  the vectors of the blocks in K (see BlockNumbering), in the order of the blocks in K. It is the sum of
 *
 *    (R_e W_K)^H A_e (R_e W_K)
 *
 *  over the element blocks A_e of A with key K, where R_e W_K are the vectors of the blocks in K at the dofs of e.
 *  Elements without a key are left out.
 *
 *  Only our elements are summed: other ranks can have elements with the same key, and their coarse elements have to be
 *  added to get the whole coarse element of the key. Not collective.
 */
template <class T>
ElementBlocks<T> coarse_elements(const Mat<T>& A, const CoarseSpace<T>& cs, const detail::NonzeroRows<T>& rows, const ElementKeys& keys)
{
  Logger::ScopedLog sl{Logger::get().registerOrGetEvent("Coarse elements", "project")};
  const auto* elements = A.element_blocks();
  DDM_CHECK(elements != nullptr, "coarse_elements: the matrix was not assembled with -record_values enabled");
  DDM_CHECK(keys.key_of.size() == elements->size(), "coarse_elements: {} keys for {} element blocks", keys.key_of.size(), elements->size());
  const auto& numbering = cs.numbering();

  // The coarse element of each key: the global numbers of its vectors, the first column of each block of the key (in
  // the order of the key) and the values (column-major)
  struct CoarseElement {
    std::vector<Index> dofs;
    std::vector<Index> first_col;
    std::vector<T> values;
  };
  std::vector<CoarseElement> coarse(keys.keys.size());
  for (std::size_t k = 0; k < keys.keys.size(); ++k) {
    auto& C = coarse[k];
    for (auto b : keys.keys[k]) {
      C.first_col.push_back(std::ssize(C.dofs));
      for (Index v = 0; v < numbering.n_vectors(b); ++v) C.dofs.push_back(numbering.first_vector(b) + v);
    }
    C.values.assign(C.dofs.size() * C.dofs.size(), T{0});
  }

  std::vector<T> RW;  // R_e W_K, n x m, column-major
  std::vector<T> ARW; // A_e R_e W_K, n x m, column-major
  for (std::size_t e = 0; e < elements->size(); ++e) {
    const auto k = keys.key_of[e];
    if (k < 0) continue;
    const auto& key = keys.keys[k];
    auto& C = coarse[k];
    const auto dofs = elements->dofs(e);
    const auto A_e = elements->values(e); // column-major
    const auto n = std::ssize(dofs);
    const auto m = std::ssize(C.dofs);

    // Row p of R_e W_K holds the vectors of the blocks of K at dof p, zero for the blocks that vanish there
    RW.assign(n * m, T{0});
    for (Index p = 0; p < n; ++p)
      for (const auto& entry : rows.at[dofs[p]]) {
        const auto first = C.first_col[std::ranges::lower_bound(key, entry.block) - key.begin()];
        for (Index v = 0; v < numbering.n_vectors(entry.block); ++v) RW[(first + v) * n + p] = rows.values[entry.offset + v];
      }

    ARW.assign(n * m, T{0});
    for (Index c = 0; c < m; ++c)
      for (Index q = 0; q < n; ++q)
        for (Index p = 0; p < n; ++p) ARW[c * n + p] += A_e[q * n + p] * RW[c * n + q];

    for (Index c2 = 0; c2 < m; ++c2)
      for (Index c1 = 0; c1 < m; ++c1) {
        T sum{0};
        for (Index p = 0; p < n; ++p) sum += Dune::conjugateComplex(RW[c1 * n + p]) * ARW[c2 * n + p];
        C.values[c2 * m + c1] += sum;
      }
  }

  ElementBlocks<T> result;
  for (const auto& C : coarse) result.add(C.dofs, C.values);
  return result;
}
} // namespace ddm
