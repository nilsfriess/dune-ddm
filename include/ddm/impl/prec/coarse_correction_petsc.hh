#pragma once

// Only available if dune-ddm was built with PETSc (DUNE_DDM_HAVE_PETSC)

#include "ddm/check.hh"
#include "ddm/impl/petsc_mat.hh"
#include "ddm/impl/prec/coarse_solver_petsc.hh"
#include "ddm/logger.hh"
#include "ddm/mat/mat.hh"
#include "ddm/petsc.hh"
#include "ddm/prec/prec.hh"
#include "ddm/vec/vec.hh"

#include <dune/common/parametertree.hh>
#include <dune/istl/solvercategory.hh>
#include <memory>
#include <type_traits>
#include <utility>

namespace ddm {
/** A coarse space given by its prolongation, a distributed PETSc matrix. Other than in a CoarseSpace, a basis function
 *  can be nonzero on the subdomains of several ranks.
 */
struct PetscCoarseSpace {
  detail::PetscNumbering numbering; ///< the global numbers of the fine dofs, i.e. of the rows of P
  detail::PetscMatHandle P;         ///< the prolongation, a MATAIJ with one column per basis function
};

/** Coarse correction z = P A_0^{-1} P^T r with the coarse matrix A_0 = P^T A P. PETSc computes the coarse matrix
 *  (MatPtAP()) and solves the coarse problem (see PetscCoarseSolver).
 *
 *  Not registered: the prolongation has to be built by someone else (e.g. a two-level preconditioner). Only for a real
 *  `T = PetscScalar`.
 *
 *  @config the subtree `coarse` of TwoLevelSchwarzPrec
 *  - `type`: must be petsc if it is set
 *  - the keys of PetscCoarseSolver
 *
 *  @ingroup precs
 */
template <class T>
class PetscCoarseCorrection final : public Prec<T> {
  static_assert(std::is_same_v<T, PetscReal>, "PetscCoarseCorrection: needs a real T, the scalar type of the PETSc build");

public:
  /// Computes the coarse matrix and sets up the coarse solver. Collective.
  PetscCoarseCorrection(const Dune::ParameterTree& config, std::shared_ptr<const Mat<T>> A, PetscCoarseSpace space)
      : Prec<T>(std::move(A))
      , space_(std::move(space))
      , coarse_solver_(create_solver(config, *this->mat(), space_))
      , apply_event_(Logger::get().registerOrGetEvent("Coarse correction", "apply"))
  {
    DDM_PETSC_CALL(MatCreateVecs(space_.P, c_.ptr(), r_.ptr()));
    DDM_PETSC_CALL(VecDuplicate(c_, d_.ptr()));
  }

  Dune::SolverCategory::Category category() const override
  {
    return this->mat()->category();
  }

private:
  static std::unique_ptr<PetscCoarseSolver<T>> create_solver(const Dune::ParameterTree& config, const Mat<T>& A, const PetscCoarseSpace& space)
  {
    Logger::ScopedLog sl{Logger::get().registerOrGetEvent("Coarse correction", "setup")};
    const auto type = config.get("type", "petsc");
    DDM_CHECK(type == "petsc", "coarse correction: this coarse space only supports the coarse solver type 'petsc', got '{}'", type);

    detail::PetscMatHandle A0;
    {
      Logger::ScopedLog sl_galerkin{Logger::get().registerOrGetEvent("Coarse correction", "galerkin product")};
      const auto A_petsc = detail::petsc_parallel_mat(A, space.numbering, /*aij=*/true);
      DDM_PETSC_CALL(MatPtAP(A_petsc, space.P, MAT_INITIAL_MATRIX, PETSC_DETERMINE, A0.ptr()));
      if (A.hermitian()) DDM_PETSC_CALL(MatSetOption(A0, detail::petsc_hermitian_option, PETSC_TRUE));
    }
    return std::make_unique<PetscCoarseSolver<T>>(config, std::move(A0));
  }

  void do_apply(Vec<T>& z, const Vec<T>& r) override
  {
    Logger::ScopedLog sl{apply_event_};
    space_.numbering.to_petsc(r, r_);
    DDM_PETSC_CALL(MatMultTranspose(space_.P, r_, d_));
    coarse_solver_->solve(d_, c_);
    DDM_PETSC_CALL(MatMult(space_.P, c_, r_));
    space_.numbering.from_petsc(r_, z);
    this->mat()->communication()->broadcast(z);
  }

  /// Not supported, aborts, see CoarseCorrection::do_update()
  void do_update() override
  {
    TODO("PetscCoarseCorrection::do_update");
  }

  void do_info() const override
  {
    logger::info("Coarse correction");
    logger::increase_indent();
    coarse_solver_->info();
    logger::decrease_indent();
  }

  PetscCoarseSpace space_;
  std::unique_ptr<PetscCoarseSolver<T>> coarse_solver_;
  detail::PetscVecHandle r_; ///< the defect, then the correction on the fine level
  detail::PetscVecHandle d_; ///< the coarse defect
  detail::PetscVecHandle c_; ///< the coarse solution
  Logger::Event* apply_event_;
};
} // namespace ddm
