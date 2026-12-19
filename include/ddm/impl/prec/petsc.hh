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
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wcast-qual"
#include <petscpc.h>
#pragma GCC diagnostic pop

namespace ddm {
/** A preconditioner of PETSc (a PC). Sequential matrices only, which are copied to a MATSEQAIJ.
 *
 *  PETSc must be initialized with PetscInitialize() before the preconditioner is created, and finalized after it is
 *  destroyed. Only for `T = PetscScalar`, the scalar type of the PETSc build.
 *
 *  Every apply() copies `r` into a PETSc vector and the result back into `z`.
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
  {
    PetscBool initialized = PETSC_FALSE;
    DDM_PETSC_CALL(PetscInitialized(&initialized));
    DDM_CHECK(initialized, "petsc: PETSc is not initialized, call PetscInitialize() first");
    DDM_CHECK(this->mat()->sequential(), "petsc: only sequential matrices are supported");

    const auto prefix = std::format("ddm_petsc{}_", next_id_++);
    set_petsc_options(config.sub("petsc"), prefix);

    const auto n = static_cast<PetscInt>(this->mat()->rows());
    DDM_PETSC_CALL(VecCreateSeq(PETSC_COMM_SELF, n, &obj_.x));
    DDM_PETSC_CALL(VecDuplicate(obj_.x, &obj_.y));
    DDM_PETSC_CALL(PCCreate(PETSC_COMM_SELF, &obj_.pc));
    DDM_PETSC_CALL(PCSetOptionsPrefix(obj_.pc, prefix.c_str()));
    update_matrix();
    DDM_PETSC_CALL(PCSetFromOptions(obj_.pc));
    setup();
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
    }

    PC pc = nullptr;
    ::Mat A = nullptr; // the global namespace has PETSc's Mat and Vec, ddm the templates
    ::Vec x = nullptr; // the input of PCApply()
    ::Vec y = nullptr; // the output of PCApply()
  };

  void do_apply(Vec<T>& z, const Vec<T>& r) override
  {
    Logger::ScopedLog sl{apply_event_};
    {
      const auto view = r.host_view(read);
      PetscScalar* x = nullptr;
      DDM_PETSC_CALL(VecGetArrayWrite(obj_.x, &x));
      std::copy(view.begin(), view.end(), x);
      DDM_PETSC_CALL(VecRestoreArrayWrite(obj_.x, &x));
    }
    DDM_PETSC_CALL(PCApply(obj_.pc, obj_.x, obj_.y));
    {
      auto view = z.host_view(write);
      const PetscScalar* y = nullptr;
      DDM_PETSC_CALL(VecGetArrayRead(obj_.y, &y));
      std::copy_n(y, view.size(), view.begin());
      DDM_PETSC_CALL(VecRestoreArrayRead(obj_.y, &y));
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
    logger::info("PETSc preconditioner ({})", type ? type : "no type");
  }

  // Copies the local matrix to a new MATSEQAIJ and hands it to the PC
  void update_matrix()
  {
    const auto csr = this->mat()->local().host_csr();
    const std::vector<PetscInt> row_ptr(csr.row_ptr.begin(), csr.row_ptr.end());
    const std::vector<PetscInt> cols(csr.cols.begin(), csr.cols.end());

    DDM_PETSC_CALL(MatDestroy(&obj_.A));
    DDM_PETSC_CALL(MatCreate(PETSC_COMM_SELF, &obj_.A));
    DDM_PETSC_CALL(MatSetSizes(obj_.A, this->mat()->rows(), this->mat()->cols(), this->mat()->rows(), this->mat()->cols()));
    DDM_PETSC_CALL(MatSetType(obj_.A, MATSEQAIJ));
    DDM_PETSC_CALL(MatSeqAIJSetPreallocationCSR(obj_.A, row_ptr.data(), cols.data(), csr.values.data()));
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
  Objects obj_;
};
} // namespace ddm
