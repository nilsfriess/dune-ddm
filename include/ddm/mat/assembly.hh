#pragma once

#include "ddm/index.hh"

#include <cstddef>
#include <span>
#include <vector>

namespace ddm {
template <class T>
class ElementBlocks {
public:
  void reserve(Index n_elements, Index n_dofs_per_element)
  {
    dof_offsets_.reserve(n_elements + 1);
    value_offsets_.reserve(n_elements + 1);
    dofs_.reserve(static_cast<std::size_t>(n_elements) * n_dofs_per_element);
    values_.reserve(static_cast<std::size_t>(n_elements) * n_dofs_per_element * n_dofs_per_element);
  }

  void add(std::span<const Index> dofs, std::span<const T> values)
  {
    dofs_.insert(dofs_.end(), dofs.begin(), dofs.end());
    values_.insert(values_.end(), values.begin(), values.end());
    dof_offsets_.push_back(dofs_.size());
    value_offsets_.push_back(values_.size());
  }

  std::size_t size() const { return dof_offsets_.size() - 1; }
  std::span<const Index> dofs(std::size_t b) const { return {dofs_.data() + dof_offsets_[b], dofs_.data() + dof_offsets_[b + 1]}; }
  std::span<const T> values(std::size_t b) const { return {values_.data() + value_offsets_[b], values_.data() + value_offsets_[b + 1]}; }

  /** The blocks restricted to the dofs i with new_index(i) >= 0, which get the number new_index(i), e.g. the blocks of a
   *  matrix restricted to the dofs of a block of it (see extract_block()). Blocks without any of these dofs are left
   *  out.
   */
  template <class F>
  ElementBlocks restricted(F&& new_index) const
  {
    ElementBlocks result;
    std::vector<Index> new_dofs;   // the remaining dofs of a block, renumbered
    std::vector<std::size_t> kept; // their positions in the block
    std::vector<T> new_values;
    for (std::size_t b = 0; b < size(); ++b) {
      const auto block_dofs = dofs(b);
      new_dofs.clear();
      kept.clear();
      for (std::size_t p = 0; p < block_dofs.size(); ++p)
        if (const Index k = new_index(block_dofs[p]); k >= 0) {
          new_dofs.push_back(k);
          kept.push_back(p);
        }
      if (new_dofs.empty()) continue;

      // Column-major, like the blocks
      const auto block_values = values(b);
      const auto n = block_dofs.size();
      new_values.clear();
      for (auto q : kept)
        for (auto p : kept) new_values.push_back(block_values[q * n + p]);
      result.add(new_dofs, new_values);
    }
    return result;
  }

private:
  std::vector<Index> dof_offsets_{0};   // dofs belonging to block i are at dofs_[dof_offsets_[i], dof_offsets[i+1])
  std::vector<Index> value_offsets_{0}; // same for values_
  std::vector<Index> dofs_;
  std::vector<T> values_; // the values for the blocks; stored as a coniguous array (individual blocks are column-major)
};
} // namespace ddm
