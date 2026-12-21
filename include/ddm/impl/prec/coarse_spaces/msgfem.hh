#pragma once

#include "common.hh"
#include "ddm/coarse_space.hh"
#include "ddm/eigensolver/eigensolver.hh"
#include "ddm/index.hh"
#include "ddm/logger.hh"
#include "ddm/mat/local_mat.hh"
#include "ddm/mat/mat.hh"
#include "ddm/multivec/multivec.hh"
#include "ddm/neumann.hh"
#include "ddm/overlap.hh"
#include "ddm/region.hh"
#include "ddm/solver/solver.hh"
#include "ddm/vec/vec.hh"
#include "harmonic_space.hh"

#include <dune/common/parametertree.hh>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace ddm {
/** MsGFEM coarse space: the GenEO eigenproblem A_neu v = lambda D A_neu D v, restricted to the discrete A-harmonic
 *  functions on the overlapping subdomain (A_sub v = 0 at the interior dofs). The eigenvectors with the smallest
 *  eigenvalues are multiplied by the partition of unity D. A_neu is the Neumann matrix on the overlapping subdomain
 *  (A must have been assembled with record_values), A_sub the restriction of A to it. The rows A's zero_rows() was
 *  called for are treated as Dirichlet dofs. All methods except `saddle_point` need the solvers of the fine level
 *  (fine.solvers), which solve the Dirichlet problems on the subdomains. Collective.
 *
 *  With local subdomains (see partition_matrix_with_overlap()), every local subdomain j solves this eigenproblem on its
 *  own region, with its Neumann matrix, A_sub = fine.A_subs[j], D = fine.pous[j] and the solver fine.solvers[j]. Its
 *  vectors are block j of the coarse space (see CoarseSpace).
 *
 *  If a symmetric part is attached to A (see Mat::attach_symmetric_matrix()), A_neu is the Neumann matrix of the
 *  symmetric part (which then needs record_values instead of A), while harmonicity is still defined by A_sub. Since D
 *  vanishes on the outermost layer, D A_neu D equals the restriction of the symmetric part to the overlapping subdomain,
 *  scaled by D from both sides. A_neu must be Hermitian, and A_neu and D A_neu D are declared Hermitian (see
 *  LocalMat::set_hermitian()), so the eigensolvers of the methods projected and two_sided factorize
 *  A_neu - sigma D A_neu D with Cholesky by default (see Eigensolver::make_shift_invert()).
 *
 *  With inner_product = ring, the harmonic functions are not measured in the A_neu-energy on the overlapping subdomain,
 *  but in the energy of the Neumann matrix on the ring of ring_coarse_space() (see detail::ring_layers()): the energy of
 *  the function on the ring with the same values on the outermost layer that is harmonic for the ring's Neumann matrix
 *  on the rest of the ring. The shift-invert solves of the eigensolver then only need the Neumann matrix on the ring
 *  instead of the one on the whole overlapping subdomain (see detail::solve_harmonic_gevp_two_sided_ring()).
 *
 *  @config the subtree `coarse_space` of TwoLevelSchwarzPrec with `coarse_space_type = msgfem`
 *  - `method`:        how to enforce the constraint in the eigenvalue problem, see solve_harmonic_gevp()
 *  - `eigensolver`:   config of the eigensolver (see create_eigensolver()), the same for every local subdomain
 *  - `inner_product`: subdomain | ring (default subdomain), the energy in which the harmonic functions are measured,
 *                     see msgfem_coarse_space(); ring only works with method two_sided
 *  - `ring_solver`:   only with inner_product ring: config of the solver for the shifted Neumann matrix on the ring
 *                     (see create_subproblem_solver(), default: exact solve, with Cholesky if possible)
 *  - `ring_prec`:     config of the preconditioner of that solver (see create_subproblem_solver())
 *
 *  @ingroup coarse_spaces
 */
template <class T>
std::shared_ptr<CoarseSpace<T>> msgfem_coarse_space(const Dune::ParameterTree& config, const FineLevel<T>& fine, std::shared_ptr<const Mat<T>> A)
{
  const auto inner_product = config.get("inner_product", std::string("subdomain"));
  DDM_CHECK(inner_product == "subdomain" || inner_product == "ring", "msgfem_coarse_space: unknown inner_product `{}`, known: subdomain, ring", inner_product);
  DDM_CHECK(inner_product == "subdomain" || config.get("method", std::string("saddle_point")) == "two_sided", "msgfem_coarse_space: inner_product ring only works with method two_sided");
  DDM_CHECK(fine.subdomains.size() == fine.pous.size() && fine.subdomains.size() == fine.A_subs.size(), "msgfem_coarse_space: {} local subdomains, but {} partitions of unity and {} matrices",
            fine.subdomains.size(), fine.pous.size(), fine.A_subs.size());
  DDM_CHECK(fine.solvers.empty() || fine.solvers.size() == fine.subdomains.size(), "msgfem_coarse_space: {} local subdomains, but {} solvers", fine.subdomains.size(), fine.solvers.size());

  // TODO: With inner_product ring, the Neumann matrix on the whole subdomain is only needed for D A_neu D (and the size
  //       of the problem), which could also be built without it
  const auto A_sym = A->get_symmetric_part() != nullptr ? A->get_symmetric_part() : A;
  NeumannAssembler<T> na(A_sym, fine.overlap);
  const auto dirichlet = detail::overlapping_dirichlet_dofs(*A, *fine.A_full, *fine.overlap);
  Index ring_dofs = 0; // the sizes of the rings of all local subdomains, only with inner_product ring

  auto blocks = detail::local_bases<T>(fine.subdomains, [&](std::size_t j) {
    const auto& subdomain = fine.subdomains[j];
    const auto& pou = *fine.pous[j];
    const auto& A_sub = fine.A_subs[j];
    std::shared_ptr<Solver<T>> A_dir;
    if (!fine.solvers.empty()) A_dir = fine.solvers[j];

    auto lhs = na.matrix(Dune::ParameterTree{}, subdomain.region);
    auto rhs = lhs->clone();
    rhs->scale(pou);

    // Eliminate the Dirichlet dofs symmetrically; see geneo.hh
    auto region_dirichlet = subdomain.region.region_indices(dirichlet);
    lhs->zero_rows_and_cols(region_dirichlet, T{1});
    rhs->zero_rows_and_cols(region_dirichlet, T{0});
    lhs->set_hermitian(true); // A_neu must be Hermitian, as in geneo_coarse_space()
    rhs->set_hermitian(true);

    auto harmonic_space = detail::subdomain_harmonic_space<T>(subdomain.layer, fine.overlap->layers, A_sub, std::move(region_dirichlet), A_dir);

    std::shared_ptr<MultiVec<T>> basis;
    if (inner_product == "subdomain") basis = solve_harmonic_gevp<T>(config, lhs, rhs, harmonic_space);
    else {
      // The overlap where D is not 1, it contains the outermost layer. It is numbered by the local subdomain, the Neumann
      // matrix needs it as a region of the overlapping subdomain of the rank
      const auto ring = detail::ring_region(detail::ring_layers(pou, A_sub->local().pattern()), detail::RingRegion::overlap);
      ring_dofs += ring.size();

      auto A_ring = na.matrix(Dune::ParameterTree{}, subdomain.region.to_subdomain(ring));

      // B_ring = D A_ring D with D restricted to the ring, only used for the shift
      auto ring_pou = A_ring->create_domain_vector();
      {
        const auto pou_view = pou.host_view(read);
        auto ring_pou_view = ring_pou.host_view(write);
        for (Index k = 0; k < ring.size(); ++k) ring_pou_view[k] = pou_view[ring.subdomain_index(k)];
      }
      auto B_ring = A_ring->clone();
      B_ring->scale(ring_pou);

      // The Dirichlet dofs in the numbering of the ring, eliminated like above
      const auto ring_dirichlet = ring.region_indices(harmonic_space.dirichlet());
      A_ring->zero_rows_and_cols(ring_dirichlet, T{1});
      B_ring->zero_rows_and_cols(ring_dirichlet, T{0});
      A_ring->set_hermitian(true);
      B_ring->set_hermitian(true);

      basis = detail::solve_harmonic_gevp_two_sided_ring<T>(config, lhs, rhs, harmonic_space, ring, A_ring, B_ring);
    }

    basis->scale_rows(pou.multivec());
    return basis;
  });
  // Summed over the local subdomains of the rank, so an index in several rings counts once per ring
  if (inner_product == "ring") Logger::get().set_stat("Coarse space/ring dofs", static_cast<double>(ring_dofs));
  return std::make_shared<CoarseSpace<T>>(fine.overlap, std::move(blocks));
}
} // namespace ddm
