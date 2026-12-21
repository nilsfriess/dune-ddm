#pragma once

#include "ddm/eigensolver/eigensolver.hh"
#include "ddm/impl/blas_lapack.hh"
#include "ddm/index.hh"
#include "ddm/logger.hh"
#include "ddm/mat/mat.hh"
#include "ddm/mat/pattern.hh"
#include "ddm/multivec/multivec.hh"
#include "ddm/region.hh"
#include "ddm/solver/solver.hh"
#include "ddm/vec/vec.hh"

#include <algorithm>
#include <dune/common/math.hh>
#include <dune/common/parametertree.hh>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#ifdef DUNE_DDM_HAVE_SPECTRA
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wextra-semi"
#include <Eigen/Core>
#pragma GCC diagnostic pop
#endif

namespace ddm {
/** The space H of discrete A-harmonic functions on the index set of A.
 *
 *  The index set is e.g. the overlapping subdomain or a Region of it. A function u is in H if `(A u)_i = 0` for the
 *  interior dofs and `u_i = 0` for the Dirichlet dofs. The boundary dofs are free.
 *
 *  @ingroup coarse_spaces
 */
template <class T>
class HarmonicSpace {
public:
  /** The space for the operator `A` with the given boundary and Dirichlet dofs. All other dofs are interior dofs.
   *
   *  @param A         the operator that defines harmonicity (e.g. the overlapping matrix of the actual operator or its
   *                   restriction to a region). Only its rows of the interior dofs are used.
   *  @param boundary  the free dofs (e.g. the outermost layer of the overlapping subdomain) without the Dirichlet dofs,
   *                   sorted
   *  @param dirichlet the Dirichlet dofs, sorted
   *  @param A_dir     solver for `A` with identity rows on the boundary and the Dirichlet dofs, `nullptr` if not
   *                   available. project() and project_transposed() need it.
   */
  HarmonicSpace(std::shared_ptr<const Mat<T>> A, std::vector<Index> boundary, std::vector<Index> dirichlet, std::shared_ptr<Solver<T>> A_dir = nullptr)
      : A_(std::move(A))
      , boundary_(std::move(boundary))
      , dirichlet_(std::move(dirichlet))
      , A_dir_(std::move(A_dir))
  {
    // Interior dofs are those that are neither boundary nor Dirichlet dofs; the following algorithm works
    // because boundary and dirichlet are sorted by assumption
    interior_.reserve(A_->rows());
    std::size_t i_boundary = 0;
    std::size_t i_dirichlet = 0;
    for (Index i = 0; i < A_->rows(); ++i) {
      if (i_boundary < boundary_.size() && boundary_[i_boundary] == i) {
        i_boundary++;
        continue;
      }

      if (i_dirichlet < dirichlet_.size() && dirichlet_[i_dirichlet] == i) {
        i_dirichlet++;
        continue;
      }

      // The current i is neither in the boundary list nor in the dirichlet list, so it's an interior dof
      interior_.push_back(i);
    }
    const auto sum = boundary_.size() + dirichlet_.size() + interior_.size();
    DDM_ASSERT(sum == std::size_t(A_->rows()), "HarmonicSpace: the sum of the number of partitioned dofs {} does not equal the total number of dofs in the subdomain {}", sum, A_->rows());
  }

  /// The operator A that defines harmonicity
  const Mat<T>& constraint_matrix() const
  {
    return *A_;
  }
  /// The boundary dofs, sorted
  std::span<const Index> boundary() const
  {
    return boundary_;
  }
  /// The Dirichlet dofs, sorted
  std::span<const Index> dirichlet() const
  {
    return dirichlet_;
  }
  /// The interior dofs, i.e. those that are neither boundary nor Dirichlet dofs, sorted
  std::span<const Index> interior() const
  {
    return interior_;
  }
  /// Whether the solver `A_dir` is available, which project() and project_transposed() need
  bool can_project() const
  {
    return A_dir_ != nullptr;
  }

  /// Projects the columns of `X` onto H: column j of `Y` becomes the function in H with the boundary values of column
  /// j of `X`. Requires `A_dir`.
  void project(const MultiVec<T>& X, MultiVec<T>& Y) const
  {
    Logger::ScopedLog sl{Logger::get().registerOrGetEvent("Harmonic space", "project")};
    DDM_CHECK(can_project(), "HarmonicSpace: project() requires a solver for the matrix, pass A_dir to the constructor");
    DDM_CHECK(X.cols() == Y.cols(), "HarmonicSpace: project() multivectors must have the same number of columns, X has {}, Y has {}", X.cols(), Y.cols());

    if (!rhs_ || rhs_->cols() != X.cols()) rhs_ = X.create_multivector(X.rows(), X.cols());

    {
      rhs_->zero();
      auto x_host = X.host_view(read);
      auto rhs_host = rhs_->host_view(read_write);
      for (Index k = 0; k < X.cols(); ++k)
        for (auto idx : boundary_) rhs_host(idx, k) = x_host(idx, k);
    }
    A_dir_->solve(*rhs_, Y);
  }

  /// Projects `x` onto H: `y` becomes the function in H with the boundary values of `x`. Requires `A_dir`.
  void project(const Vec<T>& x, Vec<T>& y) const
  {
    project(x.multivec(), y.multivec());
  }

  /// Applies the transpose of project() to `X`: `Y` holds the boundary values of `A_dir^{-T} X`, and zero elsewhere.
  /// Requires `A_dir`, and that its solver supports solve_transposed().
  void project_transposed(const MultiVec<T>& X, MultiVec<T>& Y) const
  {
    Logger::ScopedLog sl{Logger::get().registerOrGetEvent("Harmonic space", "project transposed")};
    DDM_CHECK(can_project(), "HarmonicSpace: project_transposed() requires a solver for the matrix, pass A_dir to the constructor");
    if (!tmp_ || tmp_->cols() != X.cols()) tmp_ = X.create_multivector(X.rows(), X.cols());

    tmp_->zero();
    A_dir_->solve_transposed(X, *tmp_);

    Y.zero();
    auto tmp_host = tmp_->host_view(read);
    auto y_host = Y.host_view(read_write);
    for (Index k = 0; k < X.cols(); ++k)
      for (auto idx : boundary_) y_host(idx, k) = tmp_host(idx, k);
  }

  /// Applies the transpose of project() to `x`: `y` holds the boundary values of `A_dir^{-T} x`, and zero elsewhere.
  /// Requires `A_dir`, and that its solver supports solve_transposed().
  void project_transposed(const Vec<T>& x, Vec<T>& y) const
  {
    project_transposed(x.multivec(), y.multivec());
  }

private:
  std::shared_ptr<const Mat<T>> A_;
  std::vector<Index> boundary_;
  std::vector<Index> dirichlet_;
  std::vector<Index> interior_;
  std::shared_ptr<Solver<T>> A_dir_;
  mutable std::unique_ptr<MultiVec<T>> rhs_; ///< x with everything except the boundary values set to zero, recreated when the number of columns changes
  mutable std::unique_ptr<MultiVec<T>> tmp_; ///< A_dir^{-T} x in project_transposed(), recreated when the number of columns changes
};

namespace detail {

/** The space H of discrete A-harmonic functions on a subdomain (the overlapping subdomain of a rank or a local
 *  subdomain), with its outermost layer as the boundary: the indices i with layer[i] == layers. A_sub is the
 *  restriction of A to the subdomain, dirichlet are its Dirichlet dofs, sorted (see overlapping_dirichlet_dofs()), and
 *  A_dir is a solver as described in HarmonicSpace (nullptr if not available).
 */
template <class T>
HarmonicSpace<T> subdomain_harmonic_space(std::span<const int> layer, int layers, std::shared_ptr<const Mat<T>> A_sub, std::vector<Index> dirichlet, std::shared_ptr<Solver<T>> A_dir)
{
  // Find the subdomain boundary indices (without the dirichlet dofs)
  std::vector<Index> boundary;
  for (std::size_t i = 0; i < layer.size(); ++i)
    if (layer[i] == layers) boundary.push_back(static_cast<Index>(i));
  std::ranges::sort(boundary);

  // Remove dofs from boundary that are also Dirichlet dofs
  auto ib = std::begin(dirichlet);
  auto iter = std::remove_if(std::begin(boundary), std::end(boundary), [&](Index x) -> bool {
    while (ib != std::end(dirichlet) && *ib < x) ++ib;
    return (ib != std::end(dirichlet) && *ib == x);
  });
  boundary.erase(iter, boundary.end());

  return HarmonicSpace<T>(std::move(A_sub), std::move(boundary), std::move(dirichlet), std::move(A_dir));
}

/* Enforces x in H with Lagrange multipliers mu, one per interior dof, i.e. solves the saddle point eigenproblem
 *
 *   [ A  C^H ] [x ]          [ B  0 ] [x ]
 *   [ C  0   ] [mu] = lambda [ 0  0 ] [mu]
 *
 * where C consists of the interior rows of the constraint matrix and C^H is its conjugate transpose. The Dirichlet dofs are not unknowns (x is zero
 * there), so x only has the interior and boundary dofs, numbered interior first, then boundary. The multipliers
 * follow after them.
 */
template <class T>
std::shared_ptr<MultiVec<T>> solve_harmonic_gevp_saddle_point(const Dune::ParameterTree& config, std::shared_ptr<const LocalMat<T>> A, std::shared_ptr<const LocalMat<T>> B, const HarmonicSpace<T>& H)
{
  const Index n = A->rows();
  const Index n_interior = std::ssize(H.interior());
  const Index n_x = n_interior + std::ssize(H.boundary());
  const Index n_big = n_x + n_interior; // (n_interior + n_boundary) + n_interior  (upper block + lower block)

  auto& log = Logger::get();
  logger::debug_all("{}saddle point assembly: {} interior, {} boundary, {} unknowns", log.diagnostic_prefix(), n_interior, H.boundary().size(), n_big);
  log.diagnostic("saddle point/interior dofs", n_interior);
  log.diagnostic("saddle point/boundary dofs", H.boundary().size());
  log.diagnostic("saddle point/dofs", n_big);
  log.record_memory("before saddle point assembly");

  // Position of every dof in the saddle point system, -1 for the Dirichlet dofs
  std::vector<Index> map(n, -1);
  for (Index k = 0; k < n_interior; ++k) map[H.interior()[k]] = k;
  for (Index k = 0; k < n_x - n_interior; ++k) map[H.boundary()[k]] = n_interior + k;

  const auto a = A->host_csr();
  const auto b = B->host_csr();
  const auto c = H.constraint_matrix().local().host_csr();

  // Calls f(row, col, value) for all entries of csr in rows and columns that are not Dirichlet dofs, in the numbering
  // of the saddle point system. If interior_rows_only, only the interior rows are visited.
  const auto for_each_entry = [&](const HostCsr<T>& csr, bool interior_rows_only, auto&& f) {
    for (Index i = 0; i < n; ++i) {
      const auto r = map[i];
      if (r < 0 || (interior_rows_only && r >= n_interior)) continue;
      for (auto k = csr.row_ptr[i]; k < csr.row_ptr[i + 1]; ++k)
        if (const auto col = map[csr.cols[k]]; col >= 0) f(r, col, csr.values[k]);
    }
  };

  // Left-hand side: A in the upper left block, C below it and C^H to its right (the conjugate transpose, so that the
  // matrix is Hermitian if A is; for real T this is C^T)
  Pattern lhs_pattern(n_big, n_big);
  for_each_entry(a, false, [&](Index r, Index col, T) { lhs_pattern.add(r, col); });
  for_each_entry(c, true, [&](Index r, Index col, T) {
    lhs_pattern.add(n_x + r, col);
    lhs_pattern.add(col, n_x + r);
  });
  lhs_pattern.finalize();

  auto lhs = A->create_like(lhs_pattern);
  for_each_entry(a, false, [&](Index r, Index col, T v) { lhs->add_values(std::span(&r, 1), std::span(&col, 1), std::span(&v, 1)); });
  for_each_entry(c, true, [&](Index r, Index col, T v) {
    const Index mu = n_x + r;
    const T v_conj = Dune::conjugateComplex(v);
    lhs->add_values(std::span(&mu, 1), std::span(&col, 1), std::span(&v, 1));
    lhs->add_values(std::span(&col, 1), std::span(&mu, 1), std::span(&v_conj, 1));
  });
  lhs->assemble();

  // Right-hand side: B in the upper left block, zero for the multipliers
  Pattern rhs_pattern(n_big, n_big);
  for_each_entry(b, false, [&](Index r, Index col, T) { rhs_pattern.add(r, col); });
  rhs_pattern.finalize();

  auto rhs = B->create_like(rhs_pattern);
  for_each_entry(b, false, [&](Index r, Index col, T v) { rhs->add_values(std::span(&r, 1), std::span(&col, 1), std::span(&v, 1)); });
  rhs->assemble();
  logger::debug_all("{}saddle point assembled: lhs nnz={}, rhs nnz={}", log.diagnostic_prefix(), lhs_pattern.nnz(), rhs_pattern.nnz());
  log.diagnostic("saddle point/lhs nnz", lhs_pattern.nnz());
  log.diagnostic("saddle point/rhs nnz", rhs_pattern.nnz());
  log.record_memory("after saddle point assembly");

  auto eigensolver = create_eigensolver<T>(config.sub("eigensolver"), lhs, rhs);
  eigensolver->solve();

  // Drop the multipliers and go back to the original numbering, with zeros at the Dirichlet dofs
  const auto big = eigensolver->vectors();
  auto vectors = std::shared_ptr<MultiVec<T>>(A->create_domain_multivector(big->cols()));
  {
    const auto big_view = big->host_view(read);
    auto view = vectors->host_view(write);

    const std::size_t m_big = n_big;
    const std::size_t cols = big->cols();
    for (std::size_t col = 0; col < cols; ++col)
      for (std::size_t i = 0; i < std::size_t(n); ++i) {
        const auto r = map[i];
        view.data()[col * n + i] = r < 0 ? T{0} : big_view.data()[col * m_big + r];
      }
  }
  return vectors;
}

template <class T>
std::shared_ptr<MultiVec<T>> solve_harmonic_gevp_projected(const Dune::ParameterTree& config, std::shared_ptr<const LocalMat<T>> A, std::shared_ptr<const LocalMat<T>> B, const HarmonicSpace<T>& H)
{
  DDM_CHECK(H.can_project(), "solve_harmonic_gevp_projected(): the HarmonicSpace object must be able to project into the space, pass a suitable solver to its constructor");
  auto eigensolver = create_eigensolver<T>(config.sub("eigensolver"), A, B);
  eigensolver->set_projection([&](const MultiVec<T>& X, MultiVec<T>& Y) { H.project(X, Y); });
  eigensolver->solve();
  return eigensolver->vectors();
}

/* Like solve_harmonic_gevp_projected(), but the projection is applied on both sides of the shift-invert solve: with
 * P = project() the operator is P (A - sigma B)^{-1} P^T B, which is self-adjoint in the B inner product for every
 * shift. If A is the Neumann matrix of the constraint matrix, this is the same eigenproblem as for the other methods.
 * Otherwise (e.g. A the Neumann matrix of the symmetric part of a non-symmetric constraint matrix), it is a different
 * one: the harmonic functions are measured in the A-energy of the A-harmonic function with the same boundary values.
 * Needs a solver for the constraint matrix that supports solve_transposed().
 */
template <class T>
std::shared_ptr<MultiVec<T>> solve_harmonic_gevp_two_sided(const Dune::ParameterTree& config, std::shared_ptr<const LocalMat<T>> A, std::shared_ptr<const LocalMat<T>> B, const HarmonicSpace<T>& H)
{
  DDM_CHECK(H.can_project(), "solve_harmonic_gevp_two_sided(): the HarmonicSpace object must be able to project into the space, pass a suitable solver to its constructor");
  auto eigensolver = create_eigensolver<T>(config.sub("eigensolver"), A, B);
  eigensolver->set_projection([&](const MultiVec<T>& X, MultiVec<T>& Y) { H.project(X, Y); }, [&](const MultiVec<T>& X, MultiVec<T>& Y) { H.project_transposed(X, Y); });
  eigensolver->solve();
  return eigensolver->vectors();
}

/* Like solve_harmonic_gevp_two_sided(), but (A - sigma B)^{-1} is replaced by R^T (A_ring - sigma B_ring)^{-1} R, where
 * A_ring and B_ring are matrices on a region `ring` of the index set of A that contains the boundary of H, and R is the
 * restriction to the ring. Since P^T x vanishes outside of the boundary of H and P only reads the boundary values, only
 * the solve on the ring is needed. With A_ring the Neumann matrix on the ring, this measures the harmonic functions in
 * the A_ring-energy of the function on the ring with the same boundary values that is A_ring-harmonic on the rest of
 * the ring (with Neumann conditions on its inner boundary), instead of the A-energy on the whole index set. A is not
 * factorised, only its size is used. B_ring should vanish on the boundary of H, like B.
 *
 * Config: as solve_harmonic_gevp(), and
 * - ring_solver: config of the solver for A_ring - sigma B_ring (see create_subproblem_solver(), default: exact solve, with
 *                Cholesky if A_ring and B_ring are declared Hermitian)
 * - ring_prec:   config of the preconditioner of that solver (see create_subproblem_solver())
 *
 * TODO: A_ring is singular for floating subdomains. With a negative shift, A_ring - sigma B_ring is positive definite if
 *       B_ring is positive on the kernel of A_ring (assumed here, not checked), but the shift perturbs the eigenpairs
 *       by O(sigma). Pin a dof of A_ring instead and deflate its kernel.
 */
template <class T>
std::shared_ptr<MultiVec<T>> solve_harmonic_gevp_two_sided_ring(const Dune::ParameterTree& config,
                                                                std::shared_ptr<const LocalMat<T>> A,
                                                                std::shared_ptr<const LocalMat<T>> B,
                                                                const HarmonicSpace<T>& H,
                                                                const Region& ring,
                                                                std::shared_ptr<const LocalMat<T>> A_ring,
                                                                std::shared_ptr<const LocalMat<T>> B_ring)
{
  DDM_CHECK(H.can_project(), "solve_harmonic_gevp_two_sided_ring(): the HarmonicSpace object must be able to project into the space, pass a suitable solver to its constructor");
  DDM_CHECK(ring.subdomain_size() == A->rows(), "solve_harmonic_gevp_two_sided_ring(): the ring was created for {} indices, but A has {} rows", ring.subdomain_size(), A->rows());
  DDM_CHECK(A_ring->rows() == ring.size() && B_ring->rows() == ring.size(), "solve_harmonic_gevp_two_sided_ring(): the ring has {} indices, but A_ring has {} rows and B_ring {}", ring.size(),
            A_ring->rows(), B_ring->rows());
  for (auto i : H.boundary()) DDM_CHECK(ring.region_index(i) >= 0, "solve_harmonic_gevp_two_sided_ring(): the boundary dof {} is not in the ring", i);

  auto eigensolver = create_eigensolver<T>(config.sub("eigensolver"), A, B);
  eigensolver->set_projection([&](const MultiVec<T>& X, MultiVec<T>& Y) { H.project(X, Y); }, [&](const MultiVec<T>& X, MultiVec<T>& Y) { H.project_transposed(X, Y); });
  eigensolver->set_shift_invert([&](typename Vec<T>::real_type sigma) -> typename Eigensolver<T>::ShiftInvert {
    auto shifted = std::make_shared<const Mat<T>>(Dune::ParameterTree{}, add(*A_ring, T(-sigma), *B_ring), nullptr);
    std::shared_ptr<Solver<T>> solver = create_subproblem_solver<T>(config.sub("ring_solver"), config.sub("ring_prec"), std::move(shifted));

    // x = R^T (A_ring - sigma B_ring)^{-1} R b for every column, with buffers on the ring that are reused while the
    // number of columns stays the same
    std::shared_ptr<MultiVec<T>> b_ring;
    std::shared_ptr<MultiVec<T>> x_ring;
    return [&ring, A_ring, solver, b_ring, x_ring](const MultiVec<T>& b, MultiVec<T>& x) mutable {
      if (!b_ring || b_ring->cols() != b.cols()) {
        b_ring = A_ring->create_range_multivector(b.cols());
        x_ring = A_ring->create_domain_multivector(b.cols());
      }
      b.pack_rows(ring.indices(), *b_ring);
      x_ring->zero();
      solver->solve(*b_ring, *x_ring);
      x.zero();
      x.unpack_rows(*x_ring, ring.indices(), 0);
    };
  });
  eigensolver->solve();
  return eigensolver->vectors();
}

// Eigen is available together with Spectra (see extern/CMakeLists.txt)
#ifdef DUNE_DDM_HAVE_SPECTRA
/* Builds an explicit basis E of H, the harmonic extensions of the unit vectors of the boundary dofs, and solves the
 * reduced problem E^T A E y = lambda E^T B E y with a dense solver. Neither E^T A E (singular for floating subdomains)
 * nor E^T B E (singular if a harmonic function vanishes where B does) needs to be definite, but their sum is. So the
 * dense solver gets the equivalent problem
 *
 *   E^T B E y = mu (E^T A E + E^T B E) y,   mu = 1 / (1 + lambda),
 *
 * whose largest mu belong to the smallest lambda.
 */
template <class T>
std::shared_ptr<MultiVec<T>> solve_harmonic_gevp_basis(const Dune::ParameterTree& config, std::shared_ptr<const LocalMat<T>> A, std::shared_ptr<const LocalMat<T>> B, const HarmonicSpace<T>& H)
{
  DDM_CHECK(H.can_project(), "solve_harmonic_gevp_basis(): the HarmonicSpace object must be able to project into the space, pass a suitable solver to its constructor");
  const Index n_boundary = std::ssize(H.boundary());
  const int nev = config.sub("eigensolver").get("nev", Eigensolver<T>::default_nev);
  DDM_CHECK(!config.sub("eigensolver").hasKey("threshold"), "solve_harmonic_gevp_basis(): the dense eigensolver does not support a threshold");
  DDM_CHECK(1 <= nev && nev <= n_boundary, "solve_harmonic_gevp_basis(): nev must be between 1 and the number of boundary dofs {}, got {}", n_boundary, nev);
  logger::debug_all("Harmonic basis of {} dofs with {} boundary dofs", A->rows(), n_boundary);

  // The basis, one column per boundary dof
  auto I = A->create_range_multivector(n_boundary);
  auto E = A->create_domain_multivector(n_boundary);
  {
    auto I_host = I->host_view(read_write);
    for (Index k = 0; k < n_boundary; ++k) {
      const auto i = H.boundary()[k];
      I_host(i, k) = 1;
    }
  }
  H.project(*I, *E);

  // The reduced matrices E^T A E and E^T B E
  auto At = E->create_multivector(n_boundary, n_boundary);
  auto Bt = E->create_multivector(n_boundary, n_boundary);
  {
    auto* spmm_event = Logger::get().registerOrGetEvent("Harmonic basis", "spmm");
    auto* dot_event = Logger::get().registerOrGetEvent("Harmonic basis", "dot");
    auto W = A->create_domain_multivector(n_boundary);

    // Mt = E^H M E
    const auto reduce = [&](const LocalMat<T>& M, MultiVec<T>& Mt) {
      {
        Logger::ScopedLog sl{spmm_event};
        M.spmm(*E, *W);
      }
      Logger::ScopedLog sl{dot_event};
      E->dot(*W, Mt);
    };
    reduce(*A, *At);
    reduce(*B, *Bt);
  }

  // Both are column-major, like Eigen's matrices. LAPACK only reads the lower triangles, so it doesn't matter that
  // rounding makes the reduced matrices slightly non-symmetric. Only the nev largest mu are computed.
  using Matrix = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>;
  std::vector<typename Matrix::RealScalar> mu(nev);
  Matrix Z(n_boundary, nev);
  {
    Logger::ScopedLog sl{Logger::get().registerOrGetEvent("Eigensolver", "solve")};
    const auto at = At->host_view(read);
    const auto bt = Bt->host_view(read);
    Matrix Bm = Eigen::Map<const Matrix>(bt.data(), n_boundary, n_boundary);
    Matrix S = Eigen::Map<const Matrix>(at.data(), n_boundary, n_boundary) + Bm;
    const int n = static_cast<int>(n_boundary);
    const int info = lapack::sygvx(n, Bm.data(), S.data(), n - nev + 1, n, mu.data(), Z.data());
    DDM_CHECK(info == 0, "solve_harmonic_gevp_basis(): the dense eigensolver failed, LAPACK returned info {}", info);
  }

  // The mu are sorted from small to large, so the columns of Z in reverse order belong to the smallest lambda
  logger::debug_all("Dense eigensolver computed {} eigenvalues: smallest {}, largest {}", nev, 1 / mu[nev - 1] - 1, 1 / mu[0] - 1);
  if (config.sub("eigensolver").get("print_eigenvalues", false)) {
    std::vector<typename Matrix::RealScalar> lambda;
    for (int j = 0; j < nev; ++j) lambda.push_back(1 / mu[nev - 1 - j] - 1);
    logger::print_all("Eigenvalues: {}", logger::join(lambda));
  }

  // Back to the original space: x_j = E y_j
  auto Y = E->create_multivector(n_boundary, nev);
  {
    auto view = Y->host_view(write);
    Eigen::Map<Matrix>(view.data(), n_boundary, nev) = Z.rowwise().reverse();
  }
  auto vectors = std::shared_ptr<MultiVec<T>>(A->create_domain_multivector(nev));
  E->mult(*Y, *vectors);
  return vectors;
}
#endif

} // namespace detail

/** Solves A x = lambda B x for x in H, computing the eigenpairs with the smallest eigenvalues.
 *
 *  @config the subtree `coarse_space` of TwoLevelSchwarzPrec, through msgfem_coarse_space() and ring_coarse_space()
 *  - `method`:      saddle_point | projected | two_sided | basis (default saddle_point); all but saddle_point need
 *                   H.can_project(), see solve_harmonic_gevp_two_sided() for what two_sided computes
 *  - `eigensolver`: config of the eigensolver (see create_eigensolver()); basis uses a dense solver and only reads nev
 *                   and print_eigenvalues
 *
 *  @ingroup coarse_spaces
 */
template <class T>
std::shared_ptr<MultiVec<T>> solve_harmonic_gevp(const Dune::ParameterTree& config, std::shared_ptr<const LocalMat<T>> A, std::shared_ptr<const LocalMat<T>> B, const HarmonicSpace<T>& H)
{
  // TODO: Check sizes match

  auto method = config.get("method", "saddle_point");
  if (method == "saddle_point") return detail::solve_harmonic_gevp_saddle_point(config, A, B, H);
  else if (method == "projected") return detail::solve_harmonic_gevp_projected(config, A, B, H);
  else if (method == "two_sided") return detail::solve_harmonic_gevp_two_sided(config, A, B, H);
  else if (method == "basis") {
#ifdef DUNE_DDM_HAVE_SPECTRA
    return detail::solve_harmonic_gevp_basis(config, A, B, H);
#else
    DDM_CHECK(false, "solve_harmonic_gevp(): method `basis` requires Eigen, which was not found");
#endif
  }
  else DDM_CHECK(false, "solve_harmonic_gevp() unknown method `{}`, known: {}, {}, {}, {}", method, "saddle_point", "projected", "two_sided", "basis");
  return nullptr;
}
} // namespace ddm
