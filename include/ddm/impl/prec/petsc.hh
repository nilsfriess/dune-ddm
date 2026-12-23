#pragma once

#include "ddm/check.hh"
#include "ddm/impl/petsc_mat.hh"
#include "ddm/index.hh"
#include "ddm/logger.hh"
#include "ddm/mat/mat.hh"
#include "ddm/neumann.hh"
#include "ddm/overlap.hh"
#include "ddm/petsc.hh"
#include "ddm/prec/prec.hh"
#include "ddm/region.hh"
#include "ddm/vec/vec.hh"

#include <algorithm>
#include <dune/common/parametertree.hh>
#include <format>
#include <memory>
#include <mpi.h>
#include <optional>
#include <span>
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
 *  local matrices as its local matrices, as PCBDDC needs them, or with `mat_type = aij` the MATAIJ assembled from it,
 *  for PCs that need an assembled matrix (e.g. GAMG). The Dirichlet rows of the matrix (Mat::zeroed_rows()) are given
 *  to PCBDDC as its Dirichlet boundary.
 *
 *  See detail::PetscNumbering for PETSc's numbering of the indices of a parallel matrix.
 *
 *  Every apply() costs two vector copies and, for a parallel matrix, a broadcast in addition to PETSc's PCApply(): the
 *  owned entries of `r` are copied into a PETSc vector, the owned entries of the result are copied into `z`, and
 *  Communication::broadcast() sends them to the other holders.
 *
 *  PETSc must be initialized with PetscInitialize() before the preconditioner is created, and finalized after it is
 *  destroyed. Only for `T = PetscScalar`, the scalar type of the PETSc build.
 *
 *  If the matrix is declared Hermitian (see Mat::set_hermitian()), PETSc is told so (MAT_SYMMETRIC, or MAT_HERMITIAN
 *  for complex PetscScalar), e.g. for the Cholesky factorizations of PCBDDC, and so are the auxiliary matrices of
 *  PCHPDDM (see `hpddm_overlap`).
 *
 *  @config `type = petsc`
 *  - `petsc`:     subtree of PETSc options for the PC, see set_petsc_options(), e.g. `pc_type = lu`. They get a prefix
 *                 of this preconditioner (`ddm_petsc<n>_`), so they do not affect other PETSc objects.
 *  - `mat_type`:  is | aij, the PETSc matrix of a parallel matrix (default is)
 *  - `hpddm_overlap`: if > 0, give PCHPDDM the overlapping subdomains with this many layers (see extend_overlap()) and
 *                 the Neumann matrices on them, with the Dirichlet rows eliminated symmetrically. PCHPDDM uses these
 *                 subdomains for the eigenproblems and for the fine level (`pc_hpddm_define_subdomains` is set), so
 *                 `pc_hpddm_levels_1_pc_asm_overlap` must not be set. Needs `mat_type = aij` and a matrix with
 *                 recorded element matrices (default 0: none)
 *
 *  @ingroup precs
 */
template <class T>
class PetscPrec final : public Prec<T> {
  static_assert(std::is_same_v<T, PetscScalar>, "PetscPrec: T must be the scalar type of the PETSc build");

public:
  PetscPrec(const Dune::ParameterTree& config, std::shared_ptr<const Mat<T>> A)
      : Prec<T>(std::move(A))
      , setup_event_(Logger::get().registerOrGetEvent("PETSc", "setup"))
      , apply_event_(Logger::get().registerOrGetEvent("PETSc", "apply"))
      , vectors_event_(Logger::get().registerOrGetEvent("PETSc", "vectors"))
      , convert_event_(Logger::get().registerOrGetEvent("PETSc", "convert"))
      , aij_(parse_mat_type(config.get("mat_type", "is")))
      , hpddm_overlap_(config.get("hpddm_overlap", 0))
  {
    PetscBool initialized = PETSC_FALSE;
    DDM_PETSC_CALL(PetscInitialized(&initialized));
    DDM_CHECK(initialized, "petsc: PETSc is not initialized, call PetscInitialize() first");

    const auto prefix = std::format("ddm_petsc{}_", next_id_++);
    set_petsc_options(config.sub("petsc"), prefix);
    if (hpddm_overlap_ > 0) {
      DDM_CHECK(!config.hasKey("petsc.pc_hpddm_levels_1_pc_asm_overlap"), "petsc: pc_hpddm_levels_1_pc_asm_overlap must not be set, hpddm_overlap defines the subdomains");
      Dune::ParameterTree options;
      options["pc_hpddm_define_subdomains"] = "true";
      set_petsc_options(options, prefix);
    }

    comm_ = this->mat()->sequential() ? PETSC_COMM_SELF : this->mat()->communication()->mpi_comm();
    DDM_PETSC_CALL(PCCreate(comm_, pc_.ptr()));
    DDM_PETSC_CALL(PCSetOptionsPrefix(pc_, prefix.c_str()));
    {
      Logger::ScopedLog sl{convert_event_};
      if (!this->mat()->sequential()) numbering_.emplace(*this->mat()->communication());
      update_matrix();
    }
    DDM_PETSC_CALL(MatCreateVecs(A_, x_.ptr(), y_.ptr()));
    DDM_PETSC_CALL(PCSetFromOptions(pc_));
    set_dirichlet_boundary();
    setup();
  }

  /// The ISTL solver category of the matrix
  Dune::SolverCategory::Category category() const override
  {
    return this->mat()->category();
  }

private:
  void do_apply(Vec<T>& z, const Vec<T>& r) override
  {
    Logger::ScopedLog sl{apply_event_};
    {
      Logger::ScopedLog sl_vectors{vectors_event_};
      if (numbering_) numbering_->to_petsc(r, x_);
      else {
        const auto view = r.host_view(read);
        PetscScalar* x = nullptr;
        DDM_PETSC_CALL(VecGetArrayWrite(x_, &x));
        std::copy_n(view.begin(), view.size(), x);
        DDM_PETSC_CALL(VecRestoreArrayWrite(x_, &x));
      }
    }
    DDM_PETSC_CALL(PCApply(pc_, x_, y_));
    {
      Logger::ScopedLog sl_vectors{vectors_event_};
      if (numbering_) {
        numbering_->from_petsc(y_, z);
        this->mat()->communication()->broadcast(z);
      }
      else {
        auto view = z.host_view(write);
        const PetscScalar* y = nullptr;
        DDM_PETSC_CALL(VecGetArrayRead(y_, &y));
        std::copy_n(y, view.size(), view.begin());
        DDM_PETSC_CALL(VecRestoreArrayRead(y_, &y));
      }
    }
  }

  void do_update() override
  {
    {
      Logger::ScopedLog sl{convert_event_};
      update_matrix();
    }
    setup();
  }

  void do_info() const override
  {
    PCType type = nullptr;
    DDM_PETSC_CALL(PCGetType(pc_, &type));
    logger::info("PETSc preconditioner ({}) on a {}", type ? type : "no type", this->mat()->sequential() ? "MATSEQAIJ" : (aij_ ? "MATAIJ" : "MATIS"));
    DDM_PETSC_CALL(PCView(pc_, PETSC_VIEWER_STDOUT_(comm_)));
  }

  static bool parse_mat_type(const std::string& type)
  {
    DDM_CHECK(type == "is" || type == "aij", "petsc: unknown mat_type '{}', expected 'is' or 'aij'", type);
    return type == "aij";
  }

  // Gives the rows of Mat::zeroed_rows() to PCBDDC, other PCs ignore them. Only for a MATIS.
  void set_dirichlet_boundary()
  {
    if (this->mat()->sequential() || aij_) return;
    std::vector<PetscInt> rows(this->mat()->zeroed_rows().begin(), this->mat()->zeroed_rows().end());
    std::ranges::sort(rows);
    const auto [first, last] = std::ranges::unique(rows);
    rows.erase(first, last);

    IS is = nullptr;
    DDM_PETSC_CALL(ISCreateGeneral(comm_, static_cast<PetscInt>(rows.size()), rows.data(), PETSC_COPY_VALUES, &is));
    const auto ierr = PCBDDCSetDirichletBoundariesLocal(pc_, is);
    DDM_PETSC_CALL(ISDestroy(&is));
    DDM_PETSC_CALL(ierr);
  }

  // Gives PCHPDDM the Neumann matrices on our overlapping subdomains, see hpddm_overlap in the class description. Other
  // PCs ignore them. Collective.
  void set_hpddm_auxiliary_mat()
  {
    if (hpddm_overlap_ == 0) return;
#ifndef PETSC_HAVE_HPDDM
    DDM_CHECK(false, "petsc: hpddm_overlap needs a PETSc with HPDDM");
#else
    const auto& A = *this->mat();
    DDM_CHECK(!A.sequential() && aij_, "petsc: hpddm_overlap needs a parallel matrix and mat_type = aij");
    const auto ovlp = std::make_shared<const Overlap>(extend_overlap(*A.communication(), A.local().pattern(), hpddm_overlap_));
    const auto n = static_cast<Index>(ovlp->comm->roots().size());

    // The owners send the PETSc numbers and Dirichlet flags of their indices to the other holders
    std::vector<PetscInt> numbers(n);
    std::ranges::copy(numbering_->global(), numbers.begin());
    ovlp->comm->broadcast(std::span(numbers));
    std::vector<unsigned char> is_dirichlet(n);
    for (auto i : A.zeroed_rows()) is_dirichlet[i] = 1;
    ovlp->comm->broadcast(std::span(is_dirichlet));
    std::vector<Index> dirichlet;
    for (Index i = 0; i < n; ++i)
      if (is_dirichlet[i]) dirichlet.push_back(i);

    const NeumannAssembler<T> na(this->mat(), ovlp);
    auto neumann = na.matrix({}, Region::whole_subdomain(n));
    neumann->zero_rows_and_cols(dirichlet, T{1});
    neumann->set_hermitian(this->mat()->hermitian()); // a Hermitian A comes from Hermitian element matrices

    const auto aux = detail::petsc_seqaij(*neumann);
    IS is = nullptr;
    DDM_PETSC_CALL(ISCreateGeneral(PETSC_COMM_SELF, n, numbers.data(), PETSC_COPY_VALUES, &is));
    const auto ierr = PCHPDDMSetAuxiliaryMat(pc_, is, aux, nullptr, nullptr);
    DDM_PETSC_CALL(ISDestroy(&is)); // the PC holds references
    DDM_PETSC_CALL(ierr);
    DDM_PETSC_CALL(PCHPDDMHasNeumannMat(pc_, PETSC_TRUE));
#endif
  }

  // Copies the matrix to PETSc and hands it to the PC. Collective.
  void update_matrix()
  {
    const auto& A = *this->mat();
    A_ = A.sequential() ? detail::petsc_seqaij(A.local()) : detail::petsc_parallel_mat(A, *numbering_, aij_);
    DDM_PETSC_CALL(PCSetOperators(pc_, A_, A_));
  }

  void setup()
  {
    Logger::ScopedLog sl{setup_event_};
    set_hpddm_auxiliary_mat();
    DDM_PETSC_CALL(PCSetUp(pc_));
    // PCSetUp() leaves the subdomain solvers of e.g. PCASM and PCBJACOBI to the first PCApply(). Set them up here, so that
    // their factorizations are part of the setup.
    DDM_PETSC_CALL(PCSetUpOnBlocks(pc_));
    PCFailedReason reason = PC_NOERROR;
    DDM_PETSC_CALL(PCGetFailedReason(pc_, &reason));
    DDM_CHECK(reason == PC_NOERROR, "petsc: the setup of the PC failed: {}", PCFailedReasons[reason]);
  }

  inline static int next_id_ = 0; // makes the options prefixes unique

  Logger::Event* setup_event_;
  Logger::Event* apply_event_;
  Logger::Event* vectors_event_;                    // the copies into and out of PETSc and the broadcast, part of apply_event_
  Logger::Event* convert_event_;                    // the numbering and the copy of the matrix into PETSc
  bool aij_;                                        // whether a parallel matrix becomes a MATAIJ instead of a MATIS
  int hpddm_overlap_;                               // the layers of the overlapping subdomains for PCHPDDM, 0 for none
  MPI_Comm comm_ = MPI_COMM_NULL;                   // of the PETSc objects
  std::optional<detail::PetscNumbering> numbering_; // only for a parallel matrix
  PetscHandle<PC, PCDestroy> pc_;
  detail::PetscMatHandle A_;
  detail::PetscVecHandle x_; // the input of PCApply()
  detail::PetscVecHandle y_; // the output of PCApply()
};
} // namespace ddm
