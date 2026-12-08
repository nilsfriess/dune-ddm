#pragma once

#include "ddm/check.hh"
#include "ddm/communication.hh"
#include "ddm/index.hh"
#include "ddm/mat/mat.hh"
#include "ddm/region.hh"
#include "ddm/vec/host_view.hh"
#include "ddm/vec/vec.hh"

#include <cstddef>
#include <dune/common/parametertree.hh>
#include <memory>
#include <span>
#include <utility>
#include <vector>

namespace ddm {
// The local indices of A that belong to the given field (see Mat::set_fields()), ascending
template <class T>
std::vector<Index> field_indices(const Mat<T>& A, int field)
{
  DDM_CHECK(!A.fields().empty(), "field_indices: the matrix has no fields, see Mat::set_fields()");
  std::vector<Index> indices;
  for (Index i = 0; i < A.rows(); ++i)
    if (A.fields()[static_cast<std::size_t>(i)] == field) indices.push_back(i);
  return indices;
}

/** The block of A in the rows and columns of the given local indices (ascending), e.g. the velocity block of a Stokes
 *  matrix (see field_indices()). The block is numbered by the position in indices and is a matrix of its own:
 *  - its Communication has the owners and global ids of the indices from A's (see Communication::subcommunication()),
 *  - its element blocks are the ones recorded for A restricted to the indices (see ElementBlocks::restricted()), so
 *    that the Neumann matrices of the block can be built (see NeumannAssembler),
 *  - the rows of A passed to zero_rows() that are in the block are its zeroed rows, with the same values.
 *
 *  An index that several ranks hold must be in the block on all of them or on none. Collective if A has a
 *  Communication.
 */
template <class T>
std::shared_ptr<Mat<T>> extract_block(const Mat<T>& A, std::vector<Index> indices)
{
  const auto region = Region::from_indices(A.rows(), std::move(indices));
  std::shared_ptr<Communication> comm;
  if (const auto& c = A.communication()) comm = std::make_shared<Communication>(c->subcommunication(region.indices()));
  auto B = std::make_shared<Mat<T>>(Dune::ParameterTree{}, submatrix(A.local(), region), std::move(comm));
  if (const auto* blocks = A.element_blocks()) B->set_element_blocks(blocks->restricted([&](Index i) { return region.region_index(i); }));

  // The zeroed rows of A are zero in the block already. Zeroing them again with their diagonal entries in the global
  // matrix keeps the values and records them as zeroed rows of the block
  auto diag = B->create_range_vector();
  B->get_diag(diag);
  const auto diag_view = diag.host_view(read);
  for (auto i : region.region_indices(A.zeroed_rows())) B->zero_rows(std::span(&i, 1), diag_view[i]);
  return B;
}

// x_block[k] = x[indices[k]], e.g. the part of a vector that belongs to a block (see extract_block())
template <class T>
void gather(const Vec<T>& x, std::span<const Index> indices, Vec<T>& x_block)
{
  DDM_CHECK(x_block.size() == std::ssize(indices), "gather: the block vector has size {}, but there are {} indices", x_block.size(), indices.size());
  const auto x_view = x.host_view(read);
  auto block_view = x_block.host_view(write);
  for (std::size_t k = 0; k < indices.size(); ++k) block_view[k] = x_view[indices[k]];
}

// x[indices[k]] = x_block[k], the other entries of x are left as they are
template <class T>
void scatter(const Vec<T>& x_block, std::span<const Index> indices, Vec<T>& x)
{
  DDM_CHECK(x_block.size() == std::ssize(indices), "scatter: the block vector has size {}, but there are {} indices", x_block.size(), indices.size());
  const auto block_view = x_block.host_view(read);
  auto x_view = x.host_view(read_write);
  for (std::size_t k = 0; k < indices.size(); ++k) x_view[indices[k]] = block_view[k];
}
} // namespace ddm
