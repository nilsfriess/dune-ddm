#pragma once

// Only available if dune-ddm was built with PETSc (DUNE_DDM_HAVE_PETSC)

#include "ddm/check.hh"
#include "ddm/communication.hh"
#include "ddm/impl/petsc_mat.hh"
#include "ddm/impl/prec/coarse_solver_petsc.hh"
#include "ddm/index.hh"
#include "ddm/logger.hh"
#include "ddm/mat/local_mat.hh"
#include "ddm/mat/mat.hh"
#include "ddm/multivec/multivec.hh"
#include "ddm/petsc.hh"
#include "ddm/prec/prec.hh"
#include "ddm/vec/vec.hh"

#include <algorithm>
#include <cstddef>
#include <dune/common/parametertree.hh>
#include <dune/istl/solvercategory.hh>
#include <iterator>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

namespace ddm {
/** A coarse space whose basis functions can be nonzero on the subdomains of several ranks, other than in a CoarseSpace.
 *  Every rank holds the functions that are nonzero on its original index set, with their values there. So all ranks
 *  that hold a dof have the same values for it.
 */
template <class T>
struct PetscCoarseSpace {
  std::unique_ptr<MultiVec<T>> basis; ///< the functions on the original index set of the rank, one per column
  std::vector<PetscInt> cols;         ///< column of `basis` -> global number of the function
  PetscInt n_own = 0;                 ///< the number of functions this rank owns, they are numbered rank by rank
  std::vector<Index> rows;            ///< the rows in which A_i `basis` can be nonzero, with the local matrix A_i of the rank
};

namespace detail {
/** The coarse matrix A_0 = P^T A P of a coarse space, a MATAIJ. The local matrices A_i of the ranks add up to A, so with
 *  the basis Phi_i of rank i, A_0 is the sum of the small dense matrices Phi_i^T A_i Phi_i. Every rank computes its own,
 *  and PETSc adds them up. Collective.
 */
template <class T>
PetscMatHandle petsc_galerkin_product(const Mat<T>& A, const PetscCoarseSpace<T>& space)
{
  const auto& Phi = *space.basis;
  const auto m = Phi.cols();
  const auto n_rows = std::ssize(space.rows);
  auto values = Phi.create_multivector(m, m);
  values->zero();
  if (m > 0 && n_rows > 0) {
    auto A_Phi = A.local().create_range_multivector(m);
    A.local().spmm(Phi, *A_Phi);
    auto Phi_rows = Phi.create_multivector(n_rows, m);
    auto A_Phi_rows = Phi.create_multivector(n_rows, m);
    Phi.pack_rows(space.rows, *Phi_rows);
    A_Phi->pack_rows(space.rows, *A_Phi_rows);
    Phi_rows->dot(*A_Phi_rows, *values);
  }

  // The global row and column of every value, column by column
  std::vector<PetscInt> row_idx;
  std::vector<PetscInt> col_idx;
  row_idx.reserve(static_cast<std::size_t>(m * m));
  col_idx.reserve(static_cast<std::size_t>(m * m));
  for (auto col : space.cols)
    for (auto row : space.cols) {
      row_idx.push_back(row);
      col_idx.push_back(col);
    }

  PetscMatHandle A0;
  DDM_PETSC_CALL(MatCreate(A.communication()->mpi_comm(), A0.ptr()));
  DDM_PETSC_CALL(MatSetSizes(A0, space.n_own, space.n_own, PETSC_DETERMINE, PETSC_DETERMINE));
  DDM_PETSC_CALL(MatSetType(A0, MATAIJ));
  DDM_PETSC_CALL(MatSetPreallocationCOO(A0, static_cast<PetscCount>(row_idx.size()), row_idx.data(), col_idx.data()));
  const auto view = values->host_view(read);
  DDM_PETSC_CALL(MatSetValuesCOO(A0, view.data(), INSERT_VALUES));
  if (A.hermitian()) DDM_PETSC_CALL(MatSetOption(A0, petsc_hermitian_option, PETSC_TRUE));
  return A0;
}
} // namespace detail

/** Coarse correction z = P A_0^{-1} P^T r with the coarse matrix A_0 = P^T A P, where the columns of P are the functions
 *  of a PetscCoarseSpace. PETSc assembles the coarse matrix from the contributions of the ranks (see
 *  detail::petsc_galerkin_product()) and solves the coarse problem (see PetscCoarseSolver).
 *
 *  Not registered: the coarse space has to be built by someone else (e.g. a two-level preconditioner). Only for a real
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
  PetscCoarseCorrection(const Dune::ParameterTree& config, std::shared_ptr<const Mat<T>> A, PetscCoarseSpace<T> space)
      : Prec<T>(std::move(A))
      , space_(std::move(space))
      , coarse_solver_(create_solver(config, *this->mat(), space_))
      , r_(create_vector(*space_.basis, space_.basis->rows()))
      , c_(create_vector(*space_.basis, space_.basis->cols()))
      , apply_event_(Logger::get().registerOrGetEvent("Coarse correction", "apply"))
  {
    const auto& comm = *this->mat()->communication();
    for (Index i = 0; i < std::ssize(comm.roots()); ++i)
      if (comm.roots()[i].rank != comm.rank()) not_owned_.push_back(i);

    const auto m = static_cast<PetscInt>(space_.cols.size());
    DDM_PETSC_CALL(VecCreateMPI(comm.mpi_comm(), space_.n_own, PETSC_DETERMINE, b0_.ptr()));
    DDM_PETSC_CALL(VecDuplicate(b0_, x0_.ptr()));
    DDM_PETSC_CALL(VecCreateSeq(PETSC_COMM_SELF, m, c0_.ptr()));
    PetscHandle<IS, ISDestroy> cols;
    DDM_PETSC_CALL(ISCreateGeneral(PETSC_COMM_SELF, m, space_.cols.data(), PETSC_COPY_VALUES, cols.ptr()));
    DDM_PETSC_CALL(VecScatterCreate(x0_, cols, c0_, nullptr, scatter_.ptr()));
  }

  Dune::SolverCategory::Category category() const override
  {
    return this->mat()->category();
  }

private:
  static std::unique_ptr<PetscCoarseSolver<T>> create_solver(const Dune::ParameterTree& config, const Mat<T>& A, const PetscCoarseSpace<T>& space)
  {
    Logger::ScopedLog sl{Logger::get().registerOrGetEvent("Coarse correction", "setup")};
    const auto type = config.get("type", "petsc");
    DDM_CHECK(type == "petsc", "coarse correction: this coarse space only supports the coarse solver type 'petsc', got '{}'", type);

    detail::PetscMatHandle A0;
    {
      Logger::ScopedLog sl_galerkin{Logger::get().registerOrGetEvent("Coarse correction", "galerkin product")};
      A0 = detail::petsc_galerkin_product(A, space);
    }
    return std::make_unique<PetscCoarseSolver<T>>(config, std::move(A0));
  }

  void do_apply(Vec<T>& z, const Vec<T>& r) override
  {
    Logger::ScopedLog sl{apply_event_};
    // P^T r: r is consistent, so every rank only takes the entries it owns, and the scatter adds up the parts
    r_ = r;
    {
      auto view = r_.host_view(read_write);
      for (auto i : not_owned_) view[i] = T{0};
    }
    space_.basis->dot(r_.multivec(), c_.multivec());
    {
      const auto view = c_.host_view(read);
      PetscScalar* values = nullptr;
      DDM_PETSC_CALL(VecGetArrayWrite(c0_, &values));
      std::copy_n(view.data(), view.size(), values);
      DDM_PETSC_CALL(VecRestoreArrayWrite(c0_, &values));
    }
    DDM_PETSC_CALL(VecSet(b0_, 0));
    DDM_PETSC_CALL(VecScatterBegin(scatter_, c0_, b0_, ADD_VALUES, SCATTER_REVERSE));
    DDM_PETSC_CALL(VecScatterEnd(scatter_, c0_, b0_, ADD_VALUES, SCATTER_REVERSE));

    coarse_solver_->solve(b0_, x0_);

    // The ranks have all functions that are nonzero on their dofs, so P x_0 is consistent
    DDM_PETSC_CALL(VecScatterBegin(scatter_, x0_, c0_, INSERT_VALUES, SCATTER_FORWARD));
    DDM_PETSC_CALL(VecScatterEnd(scatter_, x0_, c0_, INSERT_VALUES, SCATTER_FORWARD));
    {
      auto view = c_.host_view(write);
      const PetscScalar* values = nullptr;
      DDM_PETSC_CALL(VecGetArrayRead(c0_, &values));
      std::copy_n(values, view.size(), view.data());
      DDM_PETSC_CALL(VecRestoreArrayRead(c0_, &values));
    }
    space_.basis->mult(c_.multivec(), z.multivec());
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

  PetscCoarseSpace<T> space_;
  std::unique_ptr<PetscCoarseSolver<T>> coarse_solver_;
  std::vector<Index> not_owned_; ///< the fine dofs that another rank owns
  Vec<T> r_;                     ///< the defect in the dofs we own, zero in the others
  Vec<T> c_;                     ///< the coefficients of our functions
  detail::PetscVecHandle c0_;    ///< the same as a sequential PETSc vector
  detail::PetscVecHandle b0_;    ///< the coarse defect
  detail::PetscVecHandle x0_;    ///< the coarse solution
  PetscHandle<VecScatter, VecScatterDestroy> scatter_; ///< from x0_ to c0_
  Logger::Event* apply_event_;
};
} // namespace ddm
