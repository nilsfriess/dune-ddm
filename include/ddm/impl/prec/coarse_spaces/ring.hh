#pragma once

#include "ddm/coarse_space.hh"
#include "ddm/debug/vec_sink.hh"
#include "ddm/eigensolver/eigensolver.hh"
#include "ddm/impl/prec/coarse_spaces/common.hh"
#include "ddm/impl/prec/coarse_spaces/harmonic_space.hh"
#include "ddm/index.hh"
#include "ddm/logger.hh"
#include "ddm/mat/local_mat.hh"
#include "ddm/mat/mat.hh"
#include "ddm/mat/pattern.hh"
#include "ddm/multivec/multivec.hh"
#include "ddm/neumann.hh"
#include "ddm/overlap.hh"
#include "ddm/region.hh"
#include "ddm/solver/solver.hh"
#include "ddm/vec/vec.hh"

#include <dune/common/parametertree.hh>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace ddm {
namespace detail {
// Projects the columns of V (on the overlapping subdomain) onto H, a space of harmonic functions on the region r and
// numbered by it: on r, every column is replaced by the function in H with its values on the boundary of H. The rows
// outside of r are not changed. All columns in one solve, so that a direct solver can treat them as a block of
// right-hand sides (e.g. PARDISO with nrhs = V.cols(); solvers without that fall back to one column at a time).
template <class T>
void project_rows(const HarmonicSpace<T>& H, const Region& r, MultiVec<T>& V)
{
  auto X = H.constraint_matrix().local().create_domain_multivector(V.cols());
  auto Y = H.constraint_matrix().local().create_domain_multivector(V.cols());
  V.pack_rows(r.indices(), *X);
  H.project(*X, *Y);
  V.unpack_rows(*Y, r.indices(), 0);
}

/* The from_ring extension of ring_coarse_space(), with layer the layers of the ring (see ring_layers()): keeps the
 * values of the columns of V (on the overlapping subdomain) on RingLayer::overlap and RingLayer::first and replaces
 * them everywhere else, i.e. on RingLayer::inner_boundary and further inside, by the A_ovlp-harmonic extension of their
 * values on RingLayer::first. dirichlet are the Dirichlet dofs, sorted.
 */
template <class T>
void extend_from_ring(const Dune::ParameterTree& config, std::span<const RingLayer> layer, const LocalMat<T>& A_ovlp, std::span<const Index> dirichlet, MultiVec<T>& V)
{
  // The region of the extension: all indices where the partition of unity is 1, i.e. all but RingLayer::overlap. Its
  // rows from RingLayer::inner_boundary on are complete: their neighbours are not in RingLayer::overlap.
  std::vector<Index> indices;
  for (Index i = 0; i < std::ssize(layer); ++i)
    if (layer[i] != RingLayer::overlap) indices.push_back(i);
  const auto region = Region::from_indices(std::ssize(layer), std::move(indices));

  // Its boundary is RingLayer::first, without the Dirichlet dofs
  auto region_dirichlet = region.region_indices(dirichlet);
  std::vector<bool> is_dirichlet(region.size(), false);
  for (auto k : region_dirichlet) is_dirichlet[k] = true;
  std::vector<Index> boundary;
  for (Index k = 0; k < region.size(); ++k)
    if (layer[region.subdomain_index(k)] == RingLayer::first && !is_dirichlet[k]) boundary.push_back(k);

  // Nothing to extend to if the region has no interior dofs, e.g. if the ring covers the whole subdomain
  if (std::ssize(boundary) + std::ssize(region_dirichlet) == region.size()) return;

  auto A_ext = submatrix(A_ovlp, region);
  A_ext->zero_rows(boundary);
  A_ext->set_hermitian(false); // only the rows are zeroed
  auto A_ext_mat = std::make_shared<const Mat<T>>(Dune::ParameterTree{}, std::move(A_ext), nullptr);
  auto solver = create_subproblem_solver<T>(config.sub("extension_solver"), config.sub("extension_prec"), A_ext_mat);
  const HarmonicSpace<T> space(std::move(A_ext_mat), std::move(boundary), std::move(region_dirichlet), std::move(solver));
  project_rows(space, region, V);
}
} // namespace detail

/** Ring coarse spaces (arXiv:2507.12226): the eigenproblem of geneo_coarse_space() (harmonic = false) or
 *  msgfem_coarse_space() (harmonic = true), posed only on a ring along the boundary of the overlapping subdomain. The
 *  eigenvectors are extended to the overlapping subdomain (see `extension`) and multiplied by the partition of unity D.
 *  Collective.
 *
 *  The ring is determined by D (see detail::ring_layers()): it consists of the overlap, where D is not 1 (layer 0),
 *  and the next two layers of indices in the graph of A_sub, where D is 1 (layers 1 and 2). Layer 2 is the inner
 *  boundary of the ring.
 *
 *  On the ring, the eigenproblem is A_neu v = lambda D_R A_neu D_R v. A_neu is the Neumann matrix on the ring, so it
 *  also has Neumann conditions on the inner boundary of the ring. Without harmonic, it must be Hermitian as in
 *  geneo_coarse_space(), otherwise this function throws. D_R is D on the ring, except on its inner boundary,
 *  where it is zero: D_R follows D up to layer 1, where both are 1, and drops to 0 between layers 1 and 2. This is the
 *  cut-off of arXiv:2507.12226: layer 1 is the boundary of the region where D is 1, and it lies inside of the ring.
 *
 *  With harmonic, v is restricted to the functions on the ring that are A_sub-harmonic on all indices of the ring
 *  except the outermost layer and the inner boundary, where they are free, and the Dirichlet dofs, where they are
 *  zero.
 *
 *  A_neu, A_sub, the Dirichlet dofs and the solvers of the fine level are as in msgfem_coarse_space(). The solvers are
 *  only needed for the extension from_boundary. With local subdomains (see partition_matrix_with_overlap()), every
 *  local subdomain j has its own ring, and its vectors are block j of the coarse space (see CoarseSpace).
 *
 *  @config the subtree `coarse_space` of TwoLevelSchwarzPrec with `coarse_space_type = geneo_ring` or `msgfem_ring`
 *  - `extension`:        from_boundary | from_ring (default from_boundary). from_boundary: the A_sub-harmonic function
 *                        on the overlapping subdomain with the values of v on the outermost layer, using the solver of
 *                        the fine level. from_ring: v on layers 0 and 1, and further inside the A_sub-harmonic
 *                        extension of its values on layer 1 (as in arXiv:2507.12226)
 *  - `method`:           only with msgfem_ring (harmonic), see solve_harmonic_gevp()
 *  - `eigensolver`:      config of the eigensolver (see create_eigensolver()), the same for every local subdomain
 *  - `ring_solver`:      config of the solver for the ring matrix with identity rows on the boundary of the ring, only
 *                        with msgfem_ring and a method other than saddle_point (see create_subproblem_solver(),
 *                        default: exact solve)
 *  - `ring_prec`:        config of the preconditioner of that solver (see create_subproblem_solver())
 *  - `extension_solver`: config of the solver for the extension from_ring (see create_subproblem_solver(), default:
 *                        exact solve)
 *  - `extension_prec`:   config of the preconditioner of that solver (see create_subproblem_solver())
 *
 *  @ingroup coarse_spaces
 */
template <class T>
std::shared_ptr<CoarseSpace<T>> ring_coarse_space(const Dune::ParameterTree& config, const FineLevel<T>& fine, std::shared_ptr<const Mat<T>> A, bool harmonic)
{
  const auto extension = config.get("extension", std::string("from_boundary"));
  DDM_CHECK(extension == "from_boundary" || extension == "from_ring", "ring_coarse_space: unknown extension `{}`, known: from_boundary, from_ring", extension);
  DDM_CHECK(fine.subdomains.size() == fine.pous.size() && fine.subdomains.size() == fine.A_subs.size(), "ring_coarse_space: {} local subdomains, but {} partitions of unity and {} matrices",
            fine.subdomains.size(), fine.pous.size(), fine.A_subs.size());
  DDM_CHECK(extension != "from_boundary" || fine.solvers.size() == fine.subdomains.size(),
            "ring_coarse_space: the extension from_boundary needs the subdomain solvers, which requires eliminate_boundary");

  NeumannAssembler<T> na(A->get_symmetric_part() != nullptr ? A->get_symmetric_part() : A, fine.overlap);
  const auto dirichlet = detail::overlapping_dirichlet_dofs(*A, *fine.A_full, *fine.overlap);
  std::vector<Index> all_rings; // the indices of all rings in the overlapping index set, only for the vector sink below

  auto blocks = detail::local_bases<T>(fine.subdomains, [&](std::size_t j) {
    const auto& subdomain = fine.subdomains[j];
    const auto& pou = *fine.pous[j];
    const auto& A_sub = fine.A_subs[j];
    auto subdomain_dirichlet = subdomain.region.region_indices(dirichlet);

    // The layers of the ring on the local subdomain, see detail::ring_layers(). The ring is numbered by the local
    // subdomain, the Neumann matrix needs it as a region of the overlapping subdomain of the rank
    const auto ring_layer = detail::ring_layers(pou, A_sub->local().pattern());
    const auto ring = detail::ring_region(ring_layer, detail::RingRegion::ring);
    const auto ring_in_overlap = subdomain.region.to_subdomain(ring);
    if (debug::has_vec_sink<T>()) all_rings.insert(all_rings.end(), ring_in_overlap.indices().begin(), ring_in_overlap.indices().end());

    auto lhs = na.matrix(Dune::ParameterTree{}, ring_in_overlap);
    if (!harmonic) detail::check_hermitian_neumann_matrix(*lhs, "ring_coarse_space");

    // D_R: the partition of unity on the ring, cut off on its inner boundary
    auto ring_pou = lhs->create_domain_vector();
    {
      const auto pou_view = pou.host_view(read);
      auto ring_pou_view = ring_pou.host_view(write);
      for (Index k = 0; k < ring.size(); ++k) {
        const auto i = ring.subdomain_index(k);
        ring_pou_view[k] = ring_layer[i] == detail::RingLayer::inner_boundary ? T{0} : pou_view[i];
      }
    }
    auto rhs = lhs->clone();
    rhs->scale(ring_pou);

    // The Dirichlet dofs in the numbering of the ring, still sorted. Eliminate them symmetrically; see geneo.hh
    auto ring_dirichlet = ring.region_indices(subdomain_dirichlet);
    std::vector<bool> is_dirichlet(ring.size(), false);
    for (auto k : ring_dirichlet) is_dirichlet[k] = true;
    lhs->zero_rows_and_cols(ring_dirichlet, T{1});
    rhs->zero_rows_and_cols(ring_dirichlet, T{0});
    lhs->set_hermitian(true); // A_neu must be Hermitian, see geneo_coarse_space()
    rhs->set_hermitian(true);

    std::shared_ptr<MultiVec<T>> ring_vectors;
    if (!harmonic) {
      auto eigensolver = create_eigensolver<T>(config.sub("eigensolver"), lhs, rhs);
      eigensolver->solve();
      ring_vectors = eigensolver->vectors();
    }
    else {
      // The boundary of the ring: the outermost layer and the inner boundary, without the Dirichlet dofs. The rows of
      // the inner boundary miss their neighbours outside of the ring, but as boundary rows they are not used. All other
      // rows of the ring are complete.
      std::vector<Index> boundary;
      for (Index k = 0; k < ring.size(); ++k) {
        const auto i = ring.subdomain_index(k);
        if ((subdomain.layer[i] == fine.overlap->layers || ring_layer[i] == detail::RingLayer::inner_boundary) && !is_dirichlet[k]) boundary.push_back(k);
      }

      auto A_ring = submatrix(A_sub->local(), ring);
      A_ring->zero_rows(boundary);
      A_ring->set_hermitian(false); // only the rows are zeroed
      auto A_ring_mat = std::make_shared<const Mat<T>>(Dune::ParameterTree{}, std::move(A_ring), nullptr);

      std::shared_ptr<Solver<T>> ring_solver;
      if (config.get("method", std::string("saddle_point")) != "saddle_point") ring_solver = create_subproblem_solver<T>(config.sub("ring_solver"), config.sub("ring_prec"), A_ring_mat);

      HarmonicSpace<T> ring_space(std::move(A_ring_mat), std::move(boundary), std::move(ring_dirichlet), std::move(ring_solver));
      ring_vectors = solve_harmonic_gevp<T>(config, lhs, rhs, ring_space);
    }

    // Copy the eigenvectors to the local subdomain and extend them
    auto basis = std::shared_ptr<MultiVec<T>>(A_sub->local().create_domain_multivector(ring_vectors->cols()));
    basis->unpack_rows(*ring_vectors, ring.indices(), 0);
    if (extension == "from_boundary") {
      // project() only reads the values on the outermost layer, which is part of the ring
      const auto subdomain_space = detail::subdomain_harmonic_space<T>(subdomain.layer, fine.overlap->layers, A_sub, std::move(subdomain_dirichlet), fine.solvers[j]);
      detail::project_rows(subdomain_space, Region::whole_subdomain(A_sub->rows()), *basis);
    }
    else detail::extend_from_ring(config, ring_layer, A_sub->local(), subdomain_dirichlet, *basis);

    basis->scale_rows(pou.multivec());
    return basis;
  });

  // Visualise the rings of the debug rank (1 on the rings, 0 elsewhere) if the user has installed a vector sink
  if (debug::has_vec_sink<T>()) {
    auto v = fine.A_full->create_domain_vector();
    if (debug::vec_sink_debug_rank<T>() == fine.overlap->comm->rank()) {
      auto view = v.host_view(read_write);
      for (auto i : all_rings) view[i] = T{1};
    }
    fine.overlap->comm->reduce(v);
    auto v_novlp = A->create_domain_vector();
    v_novlp.copy_n_from(v, v_novlp.size());
    debug::add_vec_to_sink("ring", v_novlp);
  }

  return std::make_shared<CoarseSpace<T>>(fine.overlap, std::move(blocks));
}
} // namespace ddm
