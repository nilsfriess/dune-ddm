#pragma once

#include "ddm/check.hh"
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
 *  For PETSc, every rank numbers the indices it owns consecutively in local order, after those of the lower ranks.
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
 *  - `hpddm_overlap`: if > 0, give PCHPDDM the Neumann matrices on the overlapping subdomains with this many layers as
 *                 its auxiliary matrices, with the Dirichlet rows eliminated symmetrically. PETSc creates the
 *                 subdomains (MatIncreaseOverlap() on the owned indices), so they are the ones of PCASM with
 *                 `pc_hpddm_levels_1_pc_asm_overlap` set to the same number. Needs `mat_type = aij` and a matrix with
 *                 recorded element matrices (default 0: none)
 *
 *  @ingroup precs
 */
template <class T>
class PetscPrec final : public Prec<T> {
  static_assert(std::is_same_v<T, PetscScalar>, "PetscPrec: T must be the scalar type of the PETSc build");
  static_assert(sizeof(PetscInt) >= sizeof(Index), "PetscPrec: PetscInt is smaller than ddm::Index");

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

    comm_ = this->mat()->sequential() ? PETSC_COMM_SELF : this->mat()->communication()->mpi_comm();
    DDM_PETSC_CALL(PCCreate(comm_, &obj_.pc));
    DDM_PETSC_CALL(PCSetOptionsPrefix(obj_.pc, prefix.c_str()));
    {
      Logger::ScopedLog sl{convert_event_};
      if (!this->mat()->sequential()) number_indices();
      update_matrix();
    }
    DDM_PETSC_CALL(MatCreateVecs(obj_.A, &obj_.x, &obj_.y));
    DDM_PETSC_CALL(PCSetFromOptions(obj_.pc));
    set_dirichlet_boundary();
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
      // Destroying after PetscFinalize() would crash, leaking is the lesser evil. A destructor must not throw, so errors
      // are only logged.
      PetscBool finalized = PETSC_TRUE;
      if (PetscFinalized(&finalized) != PETSC_SUCCESS || finalized) return;
      const auto log_error = [](PetscErrorCode ierr, const char* call) {
        if (ierr != PETSC_SUCCESS) logger::error_all("petsc: {} failed with error code {}", call, static_cast<int>(ierr));
      };
      log_error(PCDestroy(&pc), "PCDestroy()");
      log_error(MatDestroy(&A), "MatDestroy()");
      log_error(VecDestroy(&x), "VecDestroy()");
      log_error(VecDestroy(&y), "VecDestroy()");
      log_error(ISLocalToGlobalMappingDestroy(&l2g), "ISLocalToGlobalMappingDestroy()");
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
    const bool sequential = this->mat()->sequential();
    {
      Logger::ScopedLog sl_vectors{vectors_event_};
      const auto view = r.host_view(read);
      PetscScalar* x = nullptr;
      DDM_PETSC_CALL(VecGetArrayWrite(obj_.x, &x));
      if (sequential) std::copy_n(view.begin(), view.size(), x);
      else
        for (std::size_t k = 0; k < owned_.size(); ++k) x[k] = view[owned_[k]];
      DDM_PETSC_CALL(VecRestoreArrayWrite(obj_.x, &x));
    }
    DDM_PETSC_CALL(PCApply(obj_.pc, obj_.x, obj_.y));
    {
      Logger::ScopedLog sl_vectors{vectors_event_};
      {
        auto view = z.host_view(read_write);
        const PetscScalar* y = nullptr;
        DDM_PETSC_CALL(VecGetArrayRead(obj_.y, &y));
        if (sequential) std::copy_n(y, view.size(), view.begin());
        else
          for (std::size_t k = 0; k < owned_.size(); ++k) view[owned_[k]] = y[k];
        DDM_PETSC_CALL(VecRestoreArrayRead(obj_.y, &y));
      }
      if (!sequential) this->mat()->communication()->broadcast(z);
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
    DDM_PETSC_CALL(PCGetType(obj_.pc, &type));
    logger::info("PETSc preconditioner ({}) on a {}", type ? type : "no type", this->mat()->sequential() ? "MATSEQAIJ" : (aij_ ? "MATAIJ" : "MATIS"));
    DDM_PETSC_CALL(PCView(obj_.pc, PETSC_VIEWER_STDOUT_(comm_)));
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
    const auto ierr = PCBDDCSetDirichletBoundariesLocal(obj_.pc, is);
    DDM_PETSC_CALL(ISDestroy(&is));
    DDM_PETSC_CALL(ierr);
  }

  // Gives PCHPDDM the Neumann matrices on PETSc's overlapping subdomains, see hpddm_overlap in the class description.
  // Other PCs ignore them. Collective.
  void set_hpddm_auxiliary_mat()
  {
    if (hpddm_overlap_ == 0) return;
#ifndef PETSC_HAVE_HPDDM
    DDM_CHECK(false, "petsc: hpddm_overlap needs a PETSc with HPDDM");
#else
    const auto& A = *this->mat();
    DDM_CHECK(!A.sequential() && aij_, "petsc: hpddm_overlap needs a parallel matrix and mat_type = aij");
    const auto subdomain = petsc_subdomain(hpddm_overlap_);

    // Our overlapping subdomain with as many layers contains the one of PETSc: it starts from all indices we hold, not
    // only from the owned ones. The owners send the PETSc numbers and Dirichlet flags of their indices to the other
    // holders.
    const auto ovlp = std::make_shared<const Overlap>(extend_overlap(*A.communication(), A.local().pattern(), hpddm_overlap_));
    const auto n = static_cast<Index>(ovlp->comm->roots().size());
    std::vector<PetscInt> numbers(n);
    const PetscInt* original_numbers = nullptr;
    DDM_PETSC_CALL(ISLocalToGlobalMappingGetIndices(obj_.l2g, &original_numbers));
    std::copy_n(original_numbers, ovlp->n_original, numbers.begin());
    DDM_PETSC_CALL(ISLocalToGlobalMappingRestoreIndices(obj_.l2g, &original_numbers));
    ovlp->comm->broadcast(std::span(numbers));
    std::vector<unsigned char> is_dirichlet(n);
    for (auto i : A.zeroed_rows()) is_dirichlet[i] = 1;
    ovlp->comm->broadcast(std::span(is_dirichlet));

    // PETSc's subdomain as a region of ours
    std::vector<Index> indices;
    std::vector<PetscInt> global;
    std::vector<Index> dirichlet; // numbered by the region
    for (Index i = 0; i < n; ++i) {
      if (!std::ranges::binary_search(subdomain, numbers[i])) continue;
      if (is_dirichlet[i]) dirichlet.push_back(static_cast<Index>(indices.size()));
      indices.push_back(i);
      global.push_back(numbers[i]);
    }
    DDM_CHECK(indices.size() == subdomain.size(), "petsc: only {} of the {} indices of PETSc's overlapping subdomain are in ours", indices.size(), subdomain.size());

    const NeumannAssembler<T> na(this->mat(), ovlp);
    auto neumann = na.matrix({}, Region::from_indices(n, std::move(indices)));
    neumann->zero_rows_and_cols(dirichlet, T{1});
    neumann->set_hermitian(this->mat()->hermitian()); // a Hermitian A comes from Hermitian element matrices

    ::Mat aux = seqaij(*neumann);
    IS is = nullptr;
    DDM_PETSC_CALL(ISCreateGeneral(PETSC_COMM_SELF, std::ssize(global), global.data(), PETSC_COPY_VALUES, &is));
    const auto ierr = PCHPDDMSetAuxiliaryMat(obj_.pc, is, aux, nullptr, nullptr);
    DDM_PETSC_CALL(ISDestroy(&is)); // the PC holds references
    DDM_PETSC_CALL(MatDestroy(&aux));
    DDM_PETSC_CALL(ierr);
    DDM_PETSC_CALL(PCHPDDMHasNeumannMat(obj_.pc, PETSC_TRUE));
#endif
  }

  // The PETSc numbers of the indices we own and of `layers` layers of their neighbours in the MATAIJ, ascending.
  // Collective.
  std::vector<PetscInt> petsc_subdomain(PetscInt layers) const
  {
    PetscInt first = 0;
    PetscInt last = 0;
    DDM_PETSC_CALL(MatGetOwnershipRange(obj_.A, &first, &last));
    IS is = nullptr;
    DDM_PETSC_CALL(ISCreateStride(PETSC_COMM_SELF, last - first, first, 1, &is));
    DDM_PETSC_CALL(MatIncreaseOverlap(obj_.A, 1, &is, layers));

    PetscInt size = 0;
    const PetscInt* indices = nullptr;
    DDM_PETSC_CALL(ISGetLocalSize(is, &size));
    DDM_PETSC_CALL(ISGetIndices(is, &indices));
    std::vector<PetscInt> result(indices, indices + size);
    DDM_PETSC_CALL(ISRestoreIndices(is, &indices));
    DDM_PETSC_CALL(ISDestroy(&is));
    std::ranges::sort(result);
    return result;
  }

  // A new MATSEQAIJ with the entries of `A`
  ::Mat seqaij(const LocalMat<T>& A) const
  {
    const auto csr = A.host_csr();
    const std::vector<PetscInt> row_ptr(csr.row_ptr.begin(), csr.row_ptr.end());
    const std::vector<PetscInt> cols(csr.cols.begin(), csr.cols.end());

    ::Mat M = nullptr;
    DDM_PETSC_CALL(MatCreate(PETSC_COMM_SELF, &M));
    DDM_PETSC_CALL(MatSetSizes(M, A.rows(), A.cols(), A.rows(), A.cols()));
    DDM_PETSC_CALL(MatSetType(M, MATSEQAIJ));
    DDM_PETSC_CALL(MatSeqAIJSetPreallocationCSR(M, row_ptr.data(), cols.data(), csr.values.data()));
    if (A.hermitian()) DDM_PETSC_CALL(MatSetOption(M, hermitian_option, PETSC_TRUE));
    return M;
  }

  // Sets owned_, the global size and the local-to-global map of a parallel matrix, see the class description. Collective.
  void number_indices()
  {
    const auto& A = *this->mat();
    const auto& comm = *A.communication();
    owned_.reserve(A.rows());
    for (Index i = 0; i < A.rows(); ++i)
      if (comm.roots()[i].rank == comm.rank()) owned_.push_back(i);

    const PetscInt n_owned = std::ssize(owned_);
    PetscInt offset = 0;
    MPI_Exscan(&n_owned, &offset, 1, MPIU_INT, MPI_SUM, comm_);
    if (comm.rank() == 0) offset = 0; // MPI_Exscan leaves the result on rank 0 undefined
    MPI_Allreduce(&n_owned, &n_global_, 1, MPIU_INT, MPI_SUM, comm_);

    // The owners send the numbers to the other holders
    std::vector<PetscInt> global(A.rows());
    for (PetscInt k = 0; k < n_owned; ++k) global[owned_[k]] = offset + k;
    comm.broadcast(std::span(global));
    DDM_PETSC_CALL(ISLocalToGlobalMappingCreate(comm_, 1, A.rows(), global.data(), PETSC_COPY_VALUES, &obj_.l2g));
  }

  // Copies the local matrix to a new MATSEQAIJ, wraps it in a new MATIS for a parallel matrix, and hands the result to
  // the PC
  void update_matrix()
  {
    const auto& A = *this->mat();
    ::Mat local = seqaij(A.local());

    DDM_PETSC_CALL(MatDestroy(&obj_.A));
    if (A.sequential()) obj_.A = local;
    else {
      const PetscInt n_owned = std::ssize(owned_);
      DDM_PETSC_CALL(MatCreateIS(comm_, 1, n_owned, n_owned, n_global_, n_global_, obj_.l2g, obj_.l2g, &obj_.A));
      DDM_PETSC_CALL(MatISSetLocalMat(obj_.A, local));
      DDM_PETSC_CALL(MatDestroy(&local)); // the MATIS holds a reference
      DDM_PETSC_CALL(MatAssemblyBegin(obj_.A, MAT_FINAL_ASSEMBLY));
      DDM_PETSC_CALL(MatAssemblyEnd(obj_.A, MAT_FINAL_ASSEMBLY));
      if (aij_) DDM_PETSC_CALL(MatConvert(obj_.A, MATAIJ, MAT_INPLACE_MATRIX, &obj_.A));
    }
    if (A.hermitian()) DDM_PETSC_CALL(MatSetOption(obj_.A, hermitian_option, PETSC_TRUE));
    DDM_PETSC_CALL(PCSetOperators(obj_.pc, obj_.A, obj_.A));
  }

  void setup()
  {
    Logger::ScopedLog sl{setup_event_};
    set_hpddm_auxiliary_mat();
    DDM_PETSC_CALL(PCSetUp(obj_.pc));
    // PCSetUp() leaves the subdomain solvers of e.g. PCASM and PCBJACOBI to the first PCApply(). Set them up here, so that
    // their factorizations are part of the setup.
    DDM_PETSC_CALL(PCSetUpOnBlocks(obj_.pc));
    PCFailedReason reason = PC_NOERROR;
    DDM_PETSC_CALL(PCGetFailedReason(obj_.pc, &reason));
    DDM_CHECK(reason == PC_NOERROR, "petsc: the setup of the PC failed: {}", PCFailedReasons[reason]);
  }

  inline static int next_id_ = 0; // makes the options prefixes unique

#if defined(PETSC_USE_COMPLEX)
  static constexpr MatOption hermitian_option = MAT_HERMITIAN;
#else
  static constexpr MatOption hermitian_option = MAT_SYMMETRIC;
#endif
  Logger::Event* setup_event_;
  Logger::Event* apply_event_;
  Logger::Event* vectors_event_;      // the copies into and out of PETSc and the broadcast, part of apply_event_
  Logger::Event* convert_event_;      // the numbering and the copy of the matrix into PETSc
  bool aij_;                          // whether a parallel matrix becomes a MATAIJ instead of a MATIS
  int hpddm_overlap_;                 // the layers of the overlapping subdomains for PCHPDDM, 0 for none
  MPI_Comm comm_ = MPI_COMM_NULL;     // of the PETSc objects
  std::vector<Index> owned_;          // the local indices this rank owns, in the order of the PETSc numbering. Only for a
                                      // parallel matrix, like n_global_
  PetscInt n_global_ = 0;             // the global number of indices
  Objects obj_;
};
} // namespace ddm
