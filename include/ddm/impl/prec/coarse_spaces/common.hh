#pragma once

#include "ddm/check.hh"
#include "ddm/coarse_space.hh"
#include "ddm/index.hh"
#include "ddm/logger.hh"
#include "ddm/mat/local_mat.hh"
#include "ddm/mat/mat.hh"
#include "ddm/mat/pattern.hh"
#include "ddm/multivec/multivec.hh"
#include "ddm/overlap.hh"
#include "ddm/region.hh"
#include "ddm/solver/solver.hh"
#include "ddm/vec/vec.hh"

#include <algorithm>
#include <memory>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

namespace ddm {
/** What the coarse spaces need from the fine level, i.e. from the one-level Schwarz preconditioner (see SchwarzPrec).
 *  Entry j of the vectors belongs to local subdomain j (see partition_matrix_with_overlap()).
 *
 *  @ingroup coarse_spaces
 */
template <class T>
struct FineLevel {
  std::shared_ptr<const Overlap> overlap;            ///< the overlapping index set of the rank
  std::span<const LocalSubdomain> subdomains;        ///< the local subdomains, owned by the SchwarzPrec
  std::vector<std::shared_ptr<const Vec<T>>> pous;   ///< the partitions of unity on the local subdomains
  std::shared_ptr<const LocalMat<T>> A_full;         ///< the matrix on the overlapping index set of the rank
  std::vector<std::shared_ptr<const Mat<T>>> A_subs; ///< the matrices of the local subdomains. With eliminate_boundary, they have identity rows on their outermost layer
  std::vector<std::shared_ptr<Solver<T>>> solvers;   ///< the solvers for A_subs, empty if the coarse space does not need them
};
} // namespace ddm

namespace ddm::detail {

/** The Dirichlet dofs on the overlapping subdomain. This just broadcasts the indices in
 *  A.zeroed_rows() to everyone. Returns the indices sorted. Collective.
 */
template <class T>
std::vector<Index> overlapping_dirichlet_dofs(const Mat<T>& A, const LocalMat<T>& A_ovlp, const Overlap& ovlp)
{
  std::vector<Index> dirichlet;
  auto mask = A_ovlp.create_range_vector();
  {
    auto view = mask.host_view(read_write);
    for (auto i : A.zeroed_rows()) view[static_cast<std::size_t>(i)] = T{1};
  }
  ovlp.comm->broadcast(mask);

  const auto view = mask.host_view(read);
  for (std::size_t i = 0; i < view.size(); ++i)
    if (view[i] != T{0}) dirichlet.push_back(static_cast<Index>(i));

  std::ranges::sort(dirichlet);
  return dirichlet;
}

// Throws if the Neumann matrix A_neu (without Dirichlet conditions) of the coarse space `name` is not Hermitian. The
// solvers of the GenEO eigenproblem would silently use one triangle only.
template <class T>
void check_hermitian_neumann_matrix(const LocalMat<T>& A_neu, std::string_view name)
{
  DDM_CHECK(has_hermitian_entries(A_neu), "{}: the Neumann matrix is not Hermitian, but the eigenproblem needs a Hermitian one. For a non-Hermitian matrix, attach a Hermitian one with Mat::attach_symmetric_matrix()", name);
}

// The layers of the ring of ring_coarse_space(), see ring_layers()
enum class RingLayer {
  inside = -1,        ///< further inside of the subdomain, not in the ring
  overlap = 0,        ///< the overlap, where the partition of unity D is not 1 (this includes the outermost layer, where D is 0)
  first = 1,          ///< where D is 1, with a neighbour in overlap
  inner_boundary = 2, ///< where D is 1, with a neighbour in first but none in overlap (the inner boundary of the ring)
};

/* The layer of the ring of ring_coarse_space() (see RingLayer) for every index of the overlapping subdomain.
 * Neighbours are taken in graph, a graph on the overlapping index set (e.g. the pattern of the overlapping matrix). For
 * continuous elements with the dofs on the vertices, RingLayer::first and RingLayer::inner_boundary are the vertices of
 * the first layer of elements where D is 1.
 */
template <class T>
std::vector<RingLayer> ring_layers(const Vec<T>& pou, const Pattern& graph)
{
  const Index n = pou.size();
  DDM_CHECK(graph.rows() == n && graph.cols() == n, "ring_layers: graph is {}x{}, but the partition of unity has size {}", graph.rows(), graph.cols(), n);

  // Breadth-first search for two steps, starting from the indices where D is not 1
  std::vector<RingLayer> layer(n, RingLayer::inside);
  std::vector<Index> frontier;
  {
    const auto pou_view = pou.host_view(read);
    for (Index i = 0; i < n; ++i)
      if (pou_view[i] != T{1}) {
        layer[i] = RingLayer::overlap;
        frontier.push_back(i);
      }
  }
  for (const auto l : {RingLayer::first, RingLayer::inner_boundary}) {
    std::vector<Index> next;
    for (auto i : frontier)
      for (auto j : graph.row(i))
        if (layer[j] == RingLayer::inside) {
          layer[j] = l;
          next.push_back(static_cast<Index>(j));
        }
    frontier = std::move(next);
  }
  return layer;
}

// The parts of the ring that ring_region() returns
enum class RingRegion {
  overlap, ///< RingLayer::overlap, where D is not 1: the ring of msgfem_coarse_space() with inner_product ring
  ring,    ///< RingLayer::overlap to RingLayer::inner_boundary: the ring of ring_coarse_space()
};

// The region of the indices in the part `part` of the ring, with ring_layer from ring_layers()
inline Region ring_region(std::span<const RingLayer> ring_layer, RingRegion part)
{
  const auto max_layer = part == RingRegion::overlap ? RingLayer::overlap : RingLayer::inner_boundary;
  std::vector<Index> indices;
  for (Index i = 0; i < std::ssize(ring_layer); ++i)
    if (ring_layer[i] != RingLayer::inside && ring_layer[i] <= max_layer) indices.push_back(i);
  return Region::from_indices(std::ssize(ring_layer), std::move(indices));
}

/** Builds the blocks of a coarse space (see CoarseSpace) from the local subdomains of a rank (see
 *  partition_matrix_with_overlap()).
 *
 *  local_basis(j) returns the basis vectors of local subdomain j, numbered by its region. They become block j. The
 *  subdomains can have different numbers of vectors, but at least one each (see CoarseSpace). A single local subdomain covers the whole overlapping subdomain,
 *  so it becomes a block that covers all indices.
 *
 *  local_basis is called for one subdomain after the other, so only one subdomain needs its memory (e.g. for an
 *  eigensolver) at a time.
 */
template <class T, class F>
std::vector<typename CoarseSpace<T>::Block> local_bases(std::span<const LocalSubdomain> subdomains, F&& local_basis)
{
  std::vector<typename CoarseSpace<T>::Block> blocks;
  blocks.reserve(subdomains.size());
  for (std::size_t j = 0; j < subdomains.size(); ++j) {
    Logger::DiagnosticScope scope("coarse space", j);
    const auto& region = subdomains[j].region;
    std::shared_ptr<MultiVec<T>> basis = local_basis(j);
    DDM_CHECK(basis->rows() == region.size(), "local_bases: the basis of local subdomain {} has {} rows, but the subdomain has {} indices", j, basis->rows(), region.size());
    if (region.is_subdomain()) blocks.push_back({{}, std::move(basis)}); // the only local subdomain
    else blocks.push_back({{region.indices().begin(), region.indices().end()}, std::move(basis)});
  }
  return blocks;
}
} // namespace ddm::detail
