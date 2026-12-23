#pragma once

// Only available if dune-ddm was built with PETSc (DUNE_DDM_HAVE_PETSC)

#include "ddm/check.hh"
#include "ddm/impl/petsc_mat.hh"
#include "ddm/impl/prec/coarse_solver.hh"
#include "ddm/index.hh"
#include "ddm/logger.hh"
#include "ddm/petsc.hh"
#include "ddm/vec/vec.hh"

#include <algorithm>
#include <dune/common/parametertree.hh>
#include <format>
#include <mpi.h>
#include <numeric>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wcast-qual"
#include <petscksp.h>
#pragma GCC diagnostic pop

namespace ddm {
/** Solves the coarse problem with a KSP of PETSc. The matrix is a MATAIJ with the rows of A_0 where they are (see
 *  CoarseRows): every rank inserts only its own rows, so the assembly needs no communication.
 *
 *  The KSP is `preonly` with an LU factorization by default, done by MUMPS if PETSc has it. A direct solve on fewer
 *  ranks than A_0 is distributed over (e.g. on every 8th rank) is
 *
 *      pc_type = telescope
 *      pc_telescope_reduction_factor = 8
 *      telescope_pc_type = lu
 *      telescope_pc_factor_mat_solver_type = mumps
 *
 *  and an iterative solve e.g. `ksp_type = gmres`, `ksp_rtol = 1e-8`, `pc_type = gamg`. An iterative coarse solve
 *  makes the preconditioner change from one application to the next, so the outer solver should be flexible.
 *
 *  The KSP stops the program if it does not converge (KSPSetErrorIfNotConverged(), off with
 *  `ksp_error_if_not_converged = false`). The setup includes the factorization of PCTELESCOPE's inner KSP, which PETSc
 *  would otherwise do in the first solve. The total number of iterations of all solves is the stat
 *  `Coarse correction/coarse iterations`.
 *
 *  PETSc must be initialized with PetscInitialize() before the solver is created, and finalized after it is destroyed.
 *  Only for `T = PetscScalar`, the scalar type of the PETSc build.
 *
 *  @config the subtree `coarse` of TwoLevelSchwarzPrec, `type = petsc`
 *  - `petsc`: subtree of PETSc options for the KSP, see set_petsc_options(). They get a prefix of this solver
 *             (`ddm_coarse<n>_`), so they do not affect other PETSc objects.
 */
template <class T>
class PetscCoarseSolver final : public CoarseSolver<T> {
  static_assert(std::is_same_v<T, PetscScalar>, "PetscCoarseSolver: T must be the scalar type of the PETSc build");
  static_assert(sizeof(PetscInt) >= sizeof(Index), "PetscCoarseSolver: PetscInt is smaller than Index");

public:
  /** Assembles A_0 from the rows of all ranks and sets up the KSP. Collective.
   *
   *  @param config    the subtree `coarse`
   *  @param comm      the communicator of the ranks that hold rows
   *  @param rows      our rows of A_0
   *  @param hermitian whether A_0 is Hermitian (symmetric for real `T`), PETSc is told so
   */
  PetscCoarseSolver(const Dune::ParameterTree& config, MPI_Comm comm, const CoarseRows<T>& rows, bool hermitian)
      : PetscCoarseSolver(config, assemble(comm, rows, hermitian))
  {
  }

  /// Sets up the KSP for the coarse matrix `A0`, a MATAIJ. Collective.
  PetscCoarseSolver(const Dune::ParameterTree& config, detail::PetscMatHandle A0)
      : A_(std::move(A0))
      , solve_event_(Logger::get().registerOrGetEvent("Coarse correction", "coarse solve"))
  {
    DDM_PETSC_CALL(PetscObjectGetComm(reinterpret_cast<PetscObject>(static_cast<::Mat>(A_)), &comm_));
    PetscInt n_global = 0;
    DDM_PETSC_CALL(MatGetSize(A_, &n_global, nullptr));
    MatInfo info;
    DDM_PETSC_CALL(MatGetInfo(A_, MAT_GLOBAL_SUM, &info));
    Logger::get().set_stat("Coarse correction/coarse dofs", static_cast<double>(n_global));
    Logger::get().set_stat("Coarse correction/coarse nnz", info.nz_used);

    const auto prefix = std::format("ddm_coarse{}_", next_id_++);
    set_petsc_options(config.sub("petsc"), prefix);

    DDM_PETSC_CALL(KSPCreate(comm_, ksp_.ptr()));
    DDM_PETSC_CALL(KSPSetOptionsPrefix(ksp_, prefix.c_str()));
    DDM_PETSC_CALL(KSPSetOperators(ksp_, A_, A_));
    DDM_PETSC_CALL(KSPSetType(ksp_, KSPPREONLY));
    DDM_PETSC_CALL(KSPSetErrorIfNotConverged(ksp_, PETSC_TRUE));
    PC pc = nullptr;
    DDM_PETSC_CALL(KSPGetPC(ksp_, &pc));
    DDM_PETSC_CALL(PCSetType(pc, PCLU));
#ifdef PETSC_HAVE_MUMPS
    DDM_PETSC_CALL(PCFactorSetMatSolverType(pc, MATSOLVERMUMPS));
#endif
    DDM_PETSC_CALL(KSPSetFromOptions(ksp_));
    DDM_PETSC_CALL(MatCreateVecs(A_, x_.ptr(), b_.ptr()));

    Logger::ScopedLog sl{Logger::get().registerOrGetEvent("Coarse correction", "factorize")};
    DDM_PETSC_CALL(KSPSetUp(ksp_));
    DDM_PETSC_CALL(KSPSetUpOnBlocks(ksp_));
    DDM_PETSC_CALL(KSPGetPC(ksp_, &pc));
    PetscBool telescope = PETSC_FALSE;
    DDM_PETSC_CALL(PetscObjectTypeCompare(reinterpret_cast<PetscObject>(pc), PCTELESCOPE, &telescope));
    if (telescope) {
      KSP inner = nullptr;
      DDM_PETSC_CALL(PCTelescopeGetKSP(pc, &inner));
      if (inner) { // only on the ranks of the subcommunicator
        DDM_PETSC_CALL(KSPSetUp(inner));
        DDM_PETSC_CALL(KSPSetUpOnBlocks(inner));
      }
    }
  }

  void solve(Vec<T>& c) override
  {
    {
      const auto view = c.host_view(read);
      PetscScalar* b = nullptr;
      DDM_PETSC_CALL(VecGetArrayWrite(b_, &b));
      std::copy_n(view.data(), view.size(), b);
      DDM_PETSC_CALL(VecRestoreArrayWrite(b_, &b));
    }
    solve(b_, x_);
    {
      auto view = c.host_view(write);
      const PetscScalar* x = nullptr;
      DDM_PETSC_CALL(VecGetArrayRead(x_, &x));
      std::copy_n(x, view.size(), view.data());
      DDM_PETSC_CALL(VecRestoreArrayRead(x_, &x));
    }
  }

  /// Solves A_0 x = b for vectors with the row layout of A_0. Collective.
  void solve(::Vec b, ::Vec x)
  {
    Logger::ScopedLog sl{solve_event_};
    DDM_PETSC_CALL(KSPSolve(ksp_, b, x));
    PetscInt its = 0;
    DDM_PETSC_CALL(KSPGetIterationNumber(ksp_, &its));
    iterations_ += its;
    Logger::get().set_stat("Coarse correction/coarse iterations", static_cast<double>(iterations_));
  }

  void info() const override
  {
    PetscInt n = 0;
    DDM_PETSC_CALL(MatGetSize(A_, &n, nullptr));
    logger::info("Coarse problem solved with PETSc, size {}", n);
    DDM_PETSC_CALL(KSPView(ksp_, PETSC_VIEWER_STDOUT_(comm_)));
  }

private:
  // Creates the MATAIJ with our rows, which PETSc then owns: the columns of our rows are its diagonal part, the other
  // columns its off-diagonal part. Collective.
  static detail::PetscMatHandle assemble(MPI_Comm comm, const CoarseRows<T>& rows, bool hermitian)
  {
    Logger::ScopedLog sl{Logger::get().registerOrGetEvent("Coarse correction", "assemble")};
    PetscBool initialized = PETSC_FALSE;
    DDM_PETSC_CALL(PetscInitialized(&initialized));
    DDM_CHECK(initialized, "coarse correction: PETSc is not initialized, call PetscInitialize() first");

    detail::PetscMatHandle A0;
    const auto n = static_cast<PetscInt>(rows.n_rows);
    DDM_PETSC_CALL(MatCreate(comm, A0.ptr()));
    DDM_PETSC_CALL(MatSetSizes(A0, n, n, PETSC_DETERMINE, PETSC_DETERMINE));
    DDM_PETSC_CALL(MatSetType(A0, MATAIJ));

    // All rows of a row block have the same columns
    std::vector<PetscInt> d_nnz;
    std::vector<PetscInt> o_nnz;
    for (const auto& row_block : rows.blocks) {
      const auto d = std::ranges::count_if(row_block.cols, [&](Index c) { return c >= rows.first_row && c < rows.first_row + rows.n_rows; });
      const auto o = std::ssize(row_block.cols) - d;
      d_nnz.insert(d_nnz.end(), row_block.values->rows(), static_cast<PetscInt>(d));
      o_nnz.insert(o_nnz.end(), row_block.values->rows(), static_cast<PetscInt>(o));
    }
    DDM_CHECK(std::ssize(d_nnz) == rows.n_rows, "coarse correction: the row blocks have {} rows, expected {}", d_nnz.size(), rows.n_rows);
    DDM_PETSC_CALL(MatXAIJSetPreallocation(A0, 1, d_nnz.data(), o_nnz.data(), nullptr, nullptr));

    // The values of a row block are stored column by column
    DDM_PETSC_CALL(MatSetOption(A0, MAT_ROW_ORIENTED, PETSC_FALSE));
    DDM_PETSC_CALL(MatSetOption(A0, MAT_NO_OFF_PROC_ENTRIES, PETSC_TRUE));
    PetscInt first = static_cast<PetscInt>(rows.first_row);
    std::vector<PetscInt> block_rows;
    std::vector<PetscInt> block_cols;
    for (const auto& row_block : rows.blocks) {
      const auto& values = *row_block.values;
      block_rows.resize(static_cast<std::size_t>(values.rows()));
      std::iota(block_rows.begin(), block_rows.end(), first);
      first += static_cast<PetscInt>(values.rows());
      if (values.rows() == 0 || values.cols() == 0) continue;
      block_cols.assign(row_block.cols.begin(), row_block.cols.end());
      const auto view = values.host_view(read);
      DDM_PETSC_CALL(MatSetValues(A0, static_cast<PetscInt>(block_rows.size()), block_rows.data(), static_cast<PetscInt>(block_cols.size()), block_cols.data(), view.data(), INSERT_VALUES));
    }
    DDM_PETSC_CALL(MatAssemblyBegin(A0, MAT_FINAL_ASSEMBLY));
    DDM_PETSC_CALL(MatAssemblyEnd(A0, MAT_FINAL_ASSEMBLY));
    if (hermitian) DDM_PETSC_CALL(MatSetOption(A0, detail::petsc_hermitian_option, PETSC_TRUE));
    return A0;
  }

  inline static int next_id_ = 0; // makes the options prefixes unique

  MPI_Comm comm_ = MPI_COMM_NULL;
  PetscInt iterations_{}; // of all solves
  PetscHandle<KSP, KSPDestroy> ksp_;
  detail::PetscMatHandle A_;
  detail::PetscVecHandle x_; // the solution in solve(Vec<T>&)
  detail::PetscVecHandle b_; // the right-hand side in solve(Vec<T>&)
  Logger::Event* solve_event_;
};
} // namespace ddm
