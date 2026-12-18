#pragma once

#include "ddm/index.hh"

#include <cstddef>
#include <span>
#include <vector>

namespace ddm {
/** The element matrices recorded during the assembly of a Mat, see Mat::set_record_values().
 *
 *  Each block is the dense matrix that one call of Mat::add_values() added, together with its dofs in the local
 *  numbering. The Neumann matrices of the spectral coarse spaces are assembled from them, see NeumannAssembler.
 *
 *  @ingroup linalg
 */
template <class T>
class ElementBlocks {
public:
  /// Reserves the space for `n_elements` blocks with `n_dofs_per_element` dofs each
  void reserve(Index n_elements, Index n_dofs_per_element)
  {
    dof_offsets_.reserve(n_elements + 1);
    value_offsets_.reserve(n_elements + 1);
    dofs_.reserve(static_cast<std::size_t>(n_elements) * n_dofs_per_element);
    values_.reserve(static_cast<std::size_t>(n_elements) * n_dofs_per_element * n_dofs_per_element);
  }

  /// Appends the block with the given dofs and the column-major `dofs.size()` x `dofs.size()` matrix `values`
  void add(std::span<const Index> dofs, std::span<const T> values)
  {
    dofs_.insert(dofs_.end(), dofs.begin(), dofs.end());
    values_.insert(values_.end(), values.begin(), values.end());
    dof_offsets_.push_back(dofs_.size());
    value_offsets_.push_back(values_.size());
  }

  /// The number of blocks
  std::size_t size() const { return dof_offsets_.size() - 1; }
  /// The dofs of block `b`
  std::span<const Index> dofs(std::size_t b) const { return {dofs_.data() + dof_offsets_[b], dofs_.data() + dof_offsets_[b + 1]}; }
  /// The values of block `b`, column-major
  std::span<const T> values(std::size_t b) const { return {values_.data() + value_offsets_[b], values_.data() + value_offsets_[b + 1]}; }

private:
  std::vector<Index> dof_offsets_{0};   // the dofs of block i are dofs_[dof_offsets_[i], dof_offsets_[i + 1])
  std::vector<Index> value_offsets_{0}; // same for values_
  std::vector<Index> dofs_;
  std::vector<T> values_; // the values of the blocks, one after the other; each block is column-major
};
} // namespace ddm
