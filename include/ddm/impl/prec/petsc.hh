#pragma once

#include "ddm/check.hh"
#include "ddm/index.hh"
#include "ddm/logger.hh"
#include "ddm/mat/mat.hh"
#include "ddm/petsc.hh"
#include "ddm/prec/prec.hh"
#include "ddm/vec/vec.hh"

#include <algorithm>
#include <dune/common/parametertree.hh>
#include <format>
#include <memory>
#include <mpi.h>
#include <numeric>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wcast-qual"
#include <petscpc.h>
#pragma GCC diagnostic pop

namespace ddm {
/** A preconditioner of PETSc (a PC).
 *
 *  A sequential matrix is copied to a MATSEQAIJ. A parallel matrix becomes a MATIS, PETSc's additive format, with the
 *  local matrices as its local matrices, as PCBDDC needs them. PCs that need an assembled parallel matrix (e.g. GAMG)
 *  do not work with it.
 *
 *  For PETSc, every rank numbers the indices it owns consecutively in local order, after those of the lower ranks.
 *  Every apply() copies the owned entries of `r` into a PETSc vector, and the owned entries of the result into `z`,
 *  then broadcasts them to the other holders.
 *
 *  PETSc must be initialized with PetscInitialize() before the preconditioner is created, and finalized after it is
 *  destroyed. Only for `T = PetscScalar`, the scalar type of the PETSc build.
 *
 *  @config `type = petsc`
 *  - `petsc`: subtree of PETSc options for the PC, see set_petsc_options(), e.g. `pc_type = lu`. They get a prefix of
 *    this preconditioner (`ddm_petsc<n>_`), so they do not affect other PETSc objects.
 *
 *  @ingroup precs
 */
template <class T>
class PetscPrec final : public Prec<T> {
  static_assert(std::is_same_v<T, PetscScalar>, "PetscPrec: T must be the scalar type of the PETSc build");
  static_assert(sizeof(PetscInt) >= sizeof(Index), "PetscPrec: PetscInt is smaller than Index");

public:
  PetscPrec(const Dune::ParameterTree& config, std::shared_ptr<const Mat<T>> A)
      : Prec<T>(std::move(A))
      , setup_event_(Logger::get().registerOrGetEvent("PETSc", "setup"))
      , apply_event_(Logger::get().registerOrGetEvent("PETSc", "apply"))
      , vectors_event_(Logger::get().registerOrGetEvent("PETSc", "vectors"))
  {
    PetscBool initialized = PETSC_FALSE;
    DDM_PETSC_CALL(PetscInitialized(&initialized));
    DDM_CHECK(initialized, "petsc: PETSc is not initialized, call PetscInitialize() first");

    const auto prefix = std::format("ddm_petsc{}_", next_id_++);
    set_petsc_options(config.sub("petsc"), prefix);

    comm_ = this->mat()->sequential() ? PETSC_COMM_SELF : this->mat()->communication()->communication_pattern().communicator();
    number_indices();
    DDM_PETSC_CALL(PCCreate(comm_, &obj_.pc));
    DDM_PETSC_CALL(PCSetOptionsPrefix(obj_.pc, prefix.c_str()));
    update_matrix();
    DDM_PETSC_CALL(MatCreateVecs(obj_.A, &obj_.x, &obj_.y));
    DDM_PETSC_CALL(PCSetFromOptions(obj_.pc));
    setup();
  }

  /// The ISTL solver category of the matrix
  Dune::SolverCategory::Category category() const override
  {
    return this->mat()->category();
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
      (void)PCDestroy(&pc);
      (void)MatDestroy(&A);
      (void)VecDestroy(&x);
      (void)VecDestroy(&y);
      (void)ISLocalToGlobalMappingDestroy(&l2g);
    }

    PC pc = nullptr;
    ::Mat A = nullptr;                    // the global namespace has PETSc's Mat and Vec, ddm the templates
    ::Vec x = nullptr;                    // the input of PCApply()
    ::Vec y = nullptr;                    // the output of PCApply()
    ISLocalToGlobalMapping l2g = nullptr; // the PETSc numbers of the local indices, for a parallel matrix
  };

  void do_apply(Vec<T>& z, const Vec<T>& r) override
  {
    Logger::ScopedLog sl{apply_event_};
    {
      Logger::ScopedLog sl_vectors{vectors_event_};
      const auto view = r.host_view(read);
      PetscScalar* x = nullptr;
      DDM_PETSC_CALL(VecGetArrayWrite(obj_.x, &x));
      for (std::size_t k = 0; k < owned_.size(); ++k) x[k] = view[static_cast<std::size_t>(owned_[k])];
      DDM_PETSC_CALL(VecRestoreArrayWrite(obj_.x, &x));
    }
    DDM_PETSC_CALL(PCApply(obj_.pc, obj_.x, obj_.y));
    {
      Logger::ScopedLog sl_vectors{vectors_event_};
      {
        auto view = z.host_view(read_write);
        const PetscScalar* y = nullptr;
        DDM_PETSC_CALL(VecGetArrayRead(obj_.y, &y));
        for (std::size_t k = 0; k < owned_.size(); ++k) view[static_cast<std::size_t>(owned_[k])] = y[k];
        DDM_PETSC_CALL(VecRestoreArrayRead(obj_.y, &y));
      }
      if (!this->mat()->sequential()) this->mat()->communication()->broadcast(z);
    }
  }

  void do_update() override
  {
    update_matrix();
    setup();
  }

  void do_info() const override
  {
    PCType type = nullptr;
    DDM_PETSC_CALL(PCGetType(obj_.pc, &type));
    logger::info("PETSc preconditioner ({}) on a {}", type ? type : "no type", this->mat()->sequential() ? "MATSEQAIJ" : "MATIS");
  }

  // Sets owned_, the global size and, for a parallel matrix, the local-to-global map, see the class description.
  // Collective.
  void number_indices()
  {
    const auto& A = *this->mat();
    if (A.sequential()) {
      owned_.resize(static_cast<std::size_t>(A.rows()));
      std::iota(owned_.begin(), owned_.end(), Index{0});
      n_global_ = A.rows();
      return;
    }

    const auto& comm = *A.communication();
    for (Index i = 0; i < A.rows(); ++i)
      if (comm.roots()[static_cast<std::size_t>(i)].rank == comm.rank()) owned_.push_back(i);

    const auto n_owned = static_cast<PetscInt>(owned_.size());
    PetscInt offset = 0;
    MPI_Exscan(&n_owned, &offset, 1, MPIU_INT, MPI_SUM, comm_);
    if (comm.rank() == 0) offset = 0; // MPI_Exscan leaves the result on rank 0 undefined
    MPI_Allreduce(&n_owned, &n_global_, 1, MPIU_INT, MPI_SUM, comm_);

    // The owners send the numbers to the other holders, as entries of a vector (exact in double up to 2^53)
    auto numbers = A.create_range_vector();
    {
      auto view = numbers.host_view(write);
      std::fill(view.begin(), view.end(), T{0});
      for (std::size_t k = 0; k < owned_.size(); ++k) view[static_cast<std::size_t>(owned_[k])] = T(static_cast<double>(offset) + static_cast<double>(k));
    }
    comm.broadcast(numbers);

    std::vector<PetscInt> global(static_cast<std::size_t>(A.rows()));
    {
      const auto view = numbers.host_view(read);
      for (std::size_t i = 0; i < global.size(); ++i) global[i] = static_cast<PetscInt>(std::real(view[i]));
    }
    DDM_PETSC_CALL(ISLocalToGlobalMappingCreate(comm_, 1, A.rows(), global.data(), PETSC_COPY_VALUES, &obj_.l2g));
  }

  // Copies the local matrix to a new MATSEQAIJ, wraps it in a new MATIS for a parallel matrix, and hands the result to
  // the PC
  void update_matrix()
  {
    const auto& A = *this->mat();
    const auto csr = A.local().host_csr();
    const std::vector<PetscInt> row_ptr(csr.row_ptr.begin(), csr.row_ptr.end());
    const std::vector<PetscInt> cols(csr.cols.begin(), csr.cols.end());

    ::Mat local = nullptr;
    DDM_PETSC_CALL(MatCreate(PETSC_COMM_SELF, &local));
    DDM_PETSC_CALL(MatSetSizes(local, A.rows(), A.cols(), A.rows(), A.cols()));
    DDM_PETSC_CALL(MatSetType(local, MATSEQAIJ));
    DDM_PETSC_CALL(MatSeqAIJSetPreallocationCSR(local, row_ptr.data(), cols.data(), csr.values.data()));

    DDM_PETSC_CALL(MatDestroy(&obj_.A));
    if (A.sequential()) obj_.A = local;
    else {
      const auto n_owned = static_cast<PetscInt>(owned_.size());
      DDM_PETSC_CALL(MatCreateIS(comm_, 1, n_owned, n_owned, n_global_, n_global_, obj_.l2g, obj_.l2g, &obj_.A));
      DDM_PETSC_CALL(MatISSetLocalMat(obj_.A, local));
      DDM_PETSC_CALL(MatDestroy(&local)); // the MATIS holds a reference
      DDM_PETSC_CALL(MatAssemblyBegin(obj_.A, MAT_FINAL_ASSEMBLY));
      DDM_PETSC_CALL(MatAssemblyEnd(obj_.A, MAT_FINAL_ASSEMBLY));
    }
    DDM_PETSC_CALL(PCSetOperators(obj_.pc, obj_.A, obj_.A));
  }

  void setup()
  {
    Logger::ScopedLog sl{setup_event_};
    DDM_PETSC_CALL(PCSetUp(obj_.pc));
    PCFailedReason reason = PC_NOERROR;
    DDM_PETSC_CALL(PCGetFailedReason(obj_.pc, &reason));
    DDM_CHECK(reason == PC_NOERROR, "petsc: the setup of the PC failed: {}", PCFailedReasons[reason]);
  }

  inline static int next_id_ = 0; // makes the options prefixes unique

  Logger::Event* setup_event_;
  Logger::Event* apply_event_;
  Logger::Event* vectors_event_;      // the copies into and out of PETSc and the broadcast, part of apply_event_
  MPI_Comm comm_ = MPI_COMM_NULL;     // of the PETSc objects
  std::vector<Index> owned_;          // the local indices this rank owns, in the order of the PETSc numbering
  PetscInt n_global_ = 0;             // the global number of indices
  Objects obj_;
};
} // namespace ddm
