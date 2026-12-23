#pragma once

// Conversion of matrices and vectors to PETSc. Only available if dune-ddm was built with PETSc (DUNE_DDM_HAVE_PETSC)

#include "ddm/check.hh"
#include "ddm/communication.hh"
#include "ddm/index.hh"
#include "ddm/mat/local_mat.hh"
#include "ddm/mat/mat.hh"
#include "ddm/petsc.hh"
#include "ddm/vec/vec.hh"

#include <cstddef>
#include <iterator>
#include <mpi.h>
#include <span>
#include <type_traits>
#include <vector>

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wcast-qual"
#include <petscmat.h>
#pragma GCC diagnostic pop

namespace ddm::detail {
// The global namespace has PETSc's Mat and Vec, ddm the templates
using PetscMatHandle = PetscHandle<::Mat, MatDestroy>;
using PetscVecHandle = PetscHandle<::Vec, VecDestroy>;
using PetscL2GHandle = PetscHandle<ISLocalToGlobalMapping, ISLocalToGlobalMappingDestroy>;

#if defined(PETSC_USE_COMPLEX)
inline constexpr MatOption petsc_hermitian_option = MAT_HERMITIAN;
#else
inline constexpr MatOption petsc_hermitian_option = MAT_SYMMETRIC;
#endif

/// PETSc's numbering of the indices of a Communication: every rank numbers the indices it owns consecutively in local
/// order, after those of the lower ranks.
class PetscNumbering {
public:
  /// Collective
  explicit PetscNumbering(const Communication& comm)
      : comm_(comm.mpi_comm())
  {
    static_assert(sizeof(PetscInt) >= sizeof(Index), "PetscNumbering: PetscInt is smaller than ddm::Index");
    const auto n = std::ssize(comm.roots());
    owned_.reserve(n);
    for (Index i = 0; i < n; ++i)
      if (comm.roots()[i].rank == comm.rank()) owned_.push_back(i);

    const PetscInt n_owned = std::ssize(owned_);
    PetscInt offset = 0;
    MPI_Exscan(&n_owned, &offset, 1, MPIU_INT, MPI_SUM, comm_);
    if (comm.rank() == 0) offset = 0; // MPI_Exscan leaves the result on rank 0 undefined
    MPI_Allreduce(&n_owned, &n_global_, 1, MPIU_INT, MPI_SUM, comm_);

    // The owners send the numbers to the other holders
    global_.resize(n);
    for (PetscInt k = 0; k < n_owned; ++k) global_[owned_[k]] = offset + k;
    comm.broadcast(std::span(global_));
    DDM_PETSC_CALL(ISLocalToGlobalMappingCreate(comm_, 1, static_cast<PetscInt>(n), global_.data(), PETSC_COPY_VALUES, l2g_.ptr()));
  }

  MPI_Comm mpi_comm() const
  {
    return comm_;
  }
  /// The local indices this rank owns, in the order of their global numbers
  std::span<const Index> owned() const
  {
    return owned_;
  }
  /// The global number of every local index
  std::span<const PetscInt> global() const
  {
    return global_;
  }
  /// The number of indices of all ranks
  PetscInt n_global() const
  {
    return n_global_;
  }
  ISLocalToGlobalMapping l2g() const
  {
    return l2g_;
  }

  /// Copies the owned entries of `x` to `y`
  template <class T>
  void to_petsc(const Vec<T>& x, ::Vec y) const
  {
    const auto view = x.host_view(read);
    PetscScalar* values = nullptr;
    DDM_PETSC_CALL(VecGetArrayWrite(y, &values));
    for (std::size_t k = 0; k < owned_.size(); ++k) values[k] = view[owned_[k]];
    DDM_PETSC_CALL(VecRestoreArrayWrite(y, &values));
  }

  /// Copies `x` to the owned entries of `y`. The others are left unchanged, `y` becomes consistent with a broadcast.
  template <class T>
  void from_petsc(::Vec x, Vec<T>& y) const
  {
    auto view = y.host_view(read_write);
    const PetscScalar* values = nullptr;
    DDM_PETSC_CALL(VecGetArrayRead(x, &values));
    for (std::size_t k = 0; k < owned_.size(); ++k) view[owned_[k]] = values[k];
    DDM_PETSC_CALL(VecRestoreArrayRead(x, &values));
  }

private:
  MPI_Comm comm_;
  std::vector<Index> owned_;
  std::vector<PetscInt> global_;
  PetscInt n_global_ = 0;
  PetscL2GHandle l2g_;
};

/// A new MATSEQAIJ with the entries of `A`. PETSc is told if `A` is declared Hermitian.
template <class T>
PetscMatHandle petsc_seqaij(const LocalMat<T>& A)
{
  static_assert(std::is_same_v<T, PetscScalar>, "petsc_seqaij: T must be the scalar type of the PETSc build");
  const auto csr = A.host_csr();
  const std::vector<PetscInt> row_ptr(csr.row_ptr.begin(), csr.row_ptr.end());
  const std::vector<PetscInt> cols(csr.cols.begin(), csr.cols.end());

  PetscMatHandle M;
  DDM_PETSC_CALL(MatCreate(PETSC_COMM_SELF, M.ptr()));
  DDM_PETSC_CALL(MatSetSizes(M, A.rows(), A.cols(), A.rows(), A.cols()));
  DDM_PETSC_CALL(MatSetType(M, MATSEQAIJ));
  DDM_PETSC_CALL(MatSeqAIJSetPreallocationCSR(M, row_ptr.data(), cols.data(), csr.values.data()));
  if (A.hermitian()) DDM_PETSC_CALL(MatSetOption(M, petsc_hermitian_option, PETSC_TRUE));
  return M;
}

/// The parallel matrix `A` as a new MATIS, PETSc's additive format, with a copy of the local matrix as its local matrix,
/// or as the MATAIJ assembled from it. PETSc is told if `A` is declared Hermitian. Collective.
template <class T>
PetscMatHandle petsc_parallel_mat(const Mat<T>& A, const PetscNumbering& numbering, bool aij)
{
  const auto local = petsc_seqaij(A.local());
  const auto n_owned = static_cast<PetscInt>(numbering.owned().size());
  PetscMatHandle M;
  DDM_PETSC_CALL(MatCreateIS(numbering.mpi_comm(), 1, n_owned, n_owned, numbering.n_global(), numbering.n_global(), numbering.l2g(), numbering.l2g(), M.ptr()));
  DDM_PETSC_CALL(MatISSetLocalMat(M, local));
  DDM_PETSC_CALL(MatAssemblyBegin(M, MAT_FINAL_ASSEMBLY));
  DDM_PETSC_CALL(MatAssemblyEnd(M, MAT_FINAL_ASSEMBLY));
  if (aij) DDM_PETSC_CALL(MatConvert(M, MATAIJ, MAT_INPLACE_MATRIX, M.ptr()));
  if (A.hermitian()) DDM_PETSC_CALL(MatSetOption(M, petsc_hermitian_option, PETSC_TRUE));
  return M;
}
} // namespace ddm::detail
