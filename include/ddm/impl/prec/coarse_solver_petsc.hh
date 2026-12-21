#pragma once

// Only available if dune-ddm was built with PETSc (DUNE_DDM_HAVE_PETSC)

#include "ddm/check.hh"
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
      : comm_(comm)
      , n_rows_(rows.n_rows)
      , solve_event_(Logger::get().registerOrGetEvent("Coarse correction", "coarse solve"))
  {
    PetscBool initialized = PETSC_FALSE;
    DDM_PETSC_CALL(PetscInitialized(&initialized));
    DDM_CHECK(initialized, "coarse correction: PETSc is not initialized, call PetscInitialize() first");

    const auto prefix = std::format("ddm_coarse{}_", next_id_++);
    set_petsc_options(config.sub("petsc"), prefix);

    {
      Logger::ScopedLog sl{Logger::get().registerOrGetEvent("Coarse correction", "assemble")};
      assemble(rows, hermitian);
    }

    DDM_PETSC_CALL(KSPCreate(comm_, &obj_.ksp));
    DDM_PETSC_CALL(KSPSetOptionsPrefix(obj_.ksp, prefix.c_str()));
    DDM_PETSC_CALL(KSPSetOperators(obj_.ksp, obj_.A, obj_.A));
    DDM_PETSC_CALL(KSPSetType(obj_.ksp, KSPPREONLY));
    DDM_PETSC_CALL(KSPSetErrorIfNotConverged(obj_.ksp, PETSC_TRUE));
    PC pc = nullptr;
    DDM_PETSC_CALL(KSPGetPC(obj_.ksp, &pc));
    DDM_PETSC_CALL(PCSetType(pc, PCLU));
#ifdef PETSC_HAVE_MUMPS
    DDM_PETSC_CALL(PCFactorSetMatSolverType(pc, MATSOLVERMUMPS));
#endif
    DDM_PETSC_CALL(KSPSetFromOptions(obj_.ksp));
    DDM_PETSC_CALL(MatCreateVecs(obj_.A, &obj_.x, &obj_.b));

    Logger::ScopedLog sl{Logger::get().registerOrGetEvent("Coarse correction", "factorize")};
    DDM_PETSC_CALL(KSPSetUp(obj_.ksp));
    DDM_PETSC_CALL(KSPSetUpOnBlocks(obj_.ksp));
    DDM_PETSC_CALL(KSPGetPC(obj_.ksp, &pc));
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
    Logger::ScopedLog sl{solve_event_};
    {
      const auto view = c.host_view(read);
      PetscScalar* b = nullptr;
      DDM_PETSC_CALL(VecGetArrayWrite(obj_.b, &b));
      std::copy_n(view.data(), n_rows_, b);
      DDM_PETSC_CALL(VecRestoreArrayWrite(obj_.b, &b));
    }
    DDM_PETSC_CALL(KSPSolve(obj_.ksp, obj_.b, obj_.x));
    {
      auto view = c.host_view(write);
      const PetscScalar* x = nullptr;
      DDM_PETSC_CALL(VecGetArrayRead(obj_.x, &x));
      std::copy_n(x, n_rows_, view.data());
      DDM_PETSC_CALL(VecRestoreArrayRead(obj_.x, &x));
    }

    PetscInt its = 0;
    DDM_PETSC_CALL(KSPGetIterationNumber(obj_.ksp, &its));
    iterations_ += its;
    Logger::get().set_stat("Coarse correction/coarse iterations", static_cast<double>(iterations_));
  }

  void info() const override
  {
    PetscInt n = 0;
    DDM_PETSC_CALL(MatGetSize(obj_.A, &n, nullptr));
    logger::info("Coarse problem solved with PETSc, size {}", n);
    DDM_PETSC_CALL(KSPView(obj_.ksp, PETSC_VIEWER_STDOUT_(comm_)));
  }

private:
  // The PETSc objects. A member of its own, so that they are destroyed also if the constructor throws.
  struct Objects {
    Objects() = default;
    Objects(const Objects&) = delete;
    Objects& operator=(const Objects&) = delete;

    ~Objects()
    {
      // Destroying after PetscFinalize() would crash, leaking is the lesser evil. Errors are ignored, a destructor must
      // not throw.
      PetscBool finalized = PETSC_TRUE;
      if (PetscFinalized(&finalized) != PETSC_SUCCESS || finalized) return;
      (void)KSPDestroy(&ksp);
      (void)MatDestroy(&A);
      (void)VecDestroy(&x);
      (void)VecDestroy(&b);
    }

    KSP ksp = nullptr;
    ::Mat A = nullptr; // the global namespace has PETSc's Mat and Vec, ddm the templates
    ::Vec x = nullptr; // the solution of KSPSolve()
    ::Vec b = nullptr; // the right-hand side of KSPSolve()
  };

  // Creates the MATAIJ with our rows, which PETSc then owns: the columns of our rows are its diagonal part, the other
  // columns its off-diagonal part. Collective.
  void assemble(const CoarseRows<T>& rows, bool hermitian)
  {
    const auto n = static_cast<PetscInt>(rows.n_rows);
    DDM_PETSC_CALL(MatCreate(comm_, &obj_.A));
    DDM_PETSC_CALL(MatSetSizes(obj_.A, n, n, PETSC_DETERMINE, PETSC_DETERMINE));
    DDM_PETSC_CALL(MatSetType(obj_.A, MATAIJ));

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
    DDM_PETSC_CALL(MatXAIJSetPreallocation(obj_.A, 1, d_nnz.data(), o_nnz.data(), nullptr, nullptr));

    // The values of a row block are stored column by column
    DDM_PETSC_CALL(MatSetOption(obj_.A, MAT_ROW_ORIENTED, PETSC_FALSE));
    DDM_PETSC_CALL(MatSetOption(obj_.A, MAT_NO_OFF_PROC_ENTRIES, PETSC_TRUE));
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
      DDM_PETSC_CALL(MatSetValues(obj_.A, static_cast<PetscInt>(block_rows.size()), block_rows.data(), static_cast<PetscInt>(block_cols.size()), block_cols.data(), view.data(), INSERT_VALUES));
    }
    DDM_PETSC_CALL(MatAssemblyBegin(obj_.A, MAT_FINAL_ASSEMBLY));
    DDM_PETSC_CALL(MatAssemblyEnd(obj_.A, MAT_FINAL_ASSEMBLY));
    if (hermitian) DDM_PETSC_CALL(MatSetOption(obj_.A, hermitian_option, PETSC_TRUE));

    PetscInt n_global = 0;
    DDM_PETSC_CALL(MatGetSize(obj_.A, &n_global, nullptr));
    MatInfo info;
    DDM_PETSC_CALL(MatGetInfo(obj_.A, MAT_GLOBAL_SUM, &info));
    Logger::get().set_stat("Coarse correction/coarse dofs", static_cast<double>(n_global));
    Logger::get().set_stat("Coarse correction/coarse nnz", info.nz_used);
  }

  inline static int next_id_ = 0; // makes the options prefixes unique

#if defined(PETSC_USE_COMPLEX)
  static constexpr MatOption hermitian_option = MAT_HERMITIAN;
#else
  static constexpr MatOption hermitian_option = MAT_SYMMETRIC;
#endif
  MPI_Comm comm_;
  Index n_rows_;          // our rows of A_0
  PetscInt iterations_{}; // of all solves
  Logger::Event* solve_event_;
  Objects obj_;
};
} // namespace ddm
