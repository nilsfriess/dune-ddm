#pragma once

#include "ddm/backend_id.hh"
#include "ddm/check.hh"
#include "ddm/communication.hh"
#include "ddm/index.hh"
#include "ddm/mat/assembly.hh"
#include "ddm/mat/local_mat.hh"
#include "ddm/mat/pattern.hh"
#include "ddm/vec/vec.hh"
#include "ddm/logger.hh"

#include <algorithm>
#include <cstddef>
#include <dune/common/parametertree.hh>
#include <dune/istl/operators.hh>
#include <dune/istl/solvercategory.hh>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace ddm {
// A matrix that is stored additively across the ranks (like PETSc's MATIS): every rank holds a LocalMat<T> in its
// local numbering, and the global matrix is the sum of the local ones. The Communication relates the local indices of
// the ranks to each other. Without a Communication, the matrix is sequential and just the local matrix.
//
// As a linear operator, it expects consistent vectors (every rank holding an index has the same value for it) and
// returns consistent vectors: apply() multiplies with the local matrix and sums the result over all holders.
//
// The matrix is assembled locally: add_values() and zero_rows() take local indices and only change the local matrix.
template <class T>
class Mat final : public Dune::LinearOperator<Vec<T>, Vec<T>> {
public:
  using field_type = T;

  // Collective if comm is not nullptr
  Mat(const Dune::ParameterTree& config, std::shared_ptr<LocalMat<T>> local, std::shared_ptr<Communication> comm)
      : local_(std::move(local))
      , comm_(std::move(comm))
      , apply_event_(Logger::get().registerOrGetEvent("Mat", "apply"))
  {
    DDM_CHECK(local_ != nullptr, "mat: local matrix is nullptr");
    if (comm_) {
      DDM_CHECK(local_->rows() == local_->cols(), "mat: a parallel matrix must be square, but the local matrix is {}x{}", local_->rows(), local_->cols());
      compute_multiplicity();
    }
    set_record_values(config.get("record_values", false));
  }

  Mat(const Mat&) = delete;
  Mat& operator=(const Mat&) = delete;

  // The sizes are the local sizes
  Index rows() const { return local_->rows(); }
  Index cols() const { return local_->cols(); }
  BackendId backend() const { return local_->backend(); }

  Dune::SolverCategory::Category category() const override { return sequential() ? Dune::SolverCategory::sequential : Dune::SolverCategory::overlapping; }

  // See LocalMat::add_values(), the indices are local
  void add_values(std::span<const Index> rows, std::span<const Index> cols, std::span<const T> vals)
  {
    // TODO: This interface in principle allows device-resident data. But the element_blocks_ recording only works for host-data.
    if (record_values_) {
      DDM_ASSERT(std::ranges::equal(rows, cols), "mat: recording add_values() requires rows == cols (one element matrix per call)");
      DDM_ASSERT(vals.size() == rows.size() * rows.size(), "mat: recording add_values() got {} values for a {}x{} block", vals.size(), rows.size(), rows.size());
      element_blocks_->add(rows, vals);
    }
    local_->add_values(rows, cols, vals);
  }

  /** @brief Enable storing the element stiffness matrices passed to add_values during assembly
   *         of a finite-element problem.
   *
   *  If \p flag is true, then element stiffness matrices passed to add_values() will be stored
   *  and can later be queried. The parameters \p n_elements and \p n_dofs_per_element are performance
   *  hints to allocate the necessary space beforehand.
   *
   *  This only makes sense if add_values() is called one element-stiffness matrix at a time. This is not
   *  (and cannot) be checked at runtime, so the user is responsible to structure the assembly correctly.
   *
   *  This function should be called (or the corresponding flag -record_values be passed), e.g., if this
   *  matrix should be preconditioned with a two-level Schwarz method with a spectral coarse space (e.g.
   *  the GenEO coarse space).
   */
  void set_record_values(bool flag, Index n_elements = 0, Index n_dofs_per_element = 0)
  {
    DDM_CHECK((n_elements == 0 and n_dofs_per_element == 0) or (n_elements > 0 and n_dofs_per_element > 0),
              "Mat: set_record_values() argument mismatch, `n_elements` is {} and `n_dofs_per_element` is {}, they either need to be both zero or both non-zero", n_elements, n_dofs_per_element);
    record_values_ = flag;
    if (!flag) return; // keeps the blocks recorded so far
    if (!element_blocks_) element_blocks_.emplace();
    if (n_elements > 0 and n_dofs_per_element > 0) element_blocks_->reserve(n_elements, n_dofs_per_element);
  }

  // Must be called after the last add_values() and before the matrix is used
  void assemble() { local_->assemble(); }

  bool is_assembled() const { return local_->is_assembled(); }

  // Sets the given rows of the global matrix to zero and their diagonal entries to diag. Every rank holding one of the
  // rows must pass it: each of them sets its local diagonal entry to diag / (number of holders), so that the sum is
  // diag and the local matrices stay invertible.
  void zero_rows(std::span<const Index> rows, T diag = T{1})
  {
    zeroed_rows_.insert(zeroed_rows_.end(), rows.begin(), rows.end());
    if (!comm_) {
      local_->zero_rows(rows, diag);
      return;
    }

    for (auto i : rows) {
      DDM_CHECK(0 <= i && i < this->rows(), "mat: zero_rows() row {} out of range for {} rows", i, this->rows());
      local_->zero_rows(std::span(&i, 1), diag / multiplicity_[static_cast<std::size_t>(i)]);
    }
  }

  // All rows passed to zero_rows() so far (possibly with duplicates), e.g. the Dirichlet dofs
  const std::vector<Index>& zeroed_rows() const { return zeroed_rows_; }

  // y = A x. Collective
  void apply(const Vec<T>& x, Vec<T>& y) const override
  {
    Logger::ScopedLog sl{apply_event_};
    local_->mv(x, y);
    if (comm_) comm_->reduce(y);
  }

  // y = y + alpha * A x. Collective
  void applyscaleadd(T alpha, const Vec<T>& x, Vec<T>& y) const override
  {
    Logger::ScopedLog sl{apply_event_};
    if (!comm_) {
      local_->usmv(alpha, x, y);
      return;
    }

    // y is consistent already, so only alpha * A x must be summed up
    if (!tmp_) tmp_.emplace(local_->create_range_vector());
    tmp_->zero();
    local_->usmv(alpha, x, *tmp_);
    comm_->reduce(*tmp_);
    y += *tmp_;
  }

  // Returns a zero-initialized vector x from the domain of the matrix, i.e. one that can be used in apply(x, y)
  Vec<T> create_domain_vector() const { return local_->create_domain_vector(); }

  // Returns a zero-initialized vector y from the range of the matrix, i.e. one that can be used in apply(x, y)
  Vec<T> create_range_vector() const { return local_->create_range_vector(); }

  // Returns zero-initialized vectors {x, y} that are compatible with apply(x, y)
  std::pair<Vec<T>, Vec<T>> create_vectors() const { return {create_domain_vector(), create_range_vector()}; }

  // Fills the given vector with the diagonal of the global matrix (consistent). Collective
  void get_diag(Vec<T>& diag) const
  {
    local_->get_diag(diag);
    if (comm_) comm_->reduce(diag);
  }

  /** @brief Attach another matrix to this matrix that represents a symmetric part corresponding to it
   *
   *  Attaches the matrix \p A_sym to this matrix so that it can later be queried with get_symmetric_part().
   *  This is used for the MsGFEM preconditioner for unsymmetric problems. In these cases, MsGFEM requires a
   *  second matrix that represents a symmetric positive semidefinite problem associated with the original
   *  problem. E.g. for convection diffusion problems this would be the matrix corresponding to the PDE
   *  assembled without the convection part. Usually, -mat_record_values should be enabled for the matrix
   *  that is passed here when used in the MsGFEM method.
   */
  void attach_symmetric_matrix(std::shared_ptr<const Mat<T>> A_sym) { A_sym_ = std::move(A_sym); }

  // Returns the matrix attached with attach_symmetric_matrix(), nullptr if none was attached
  std::shared_ptr<const Mat<T>> get_symmetric_part() const { return A_sym_; }

  LocalMat<T>& local() { return *local_; }
  const LocalMat<T>& local() const { return *local_; }
  // Add vectors that represent the (near) kernel of the matrix
  void set_near_kernel(std::vector<Vec<T>> near_kernel)
  {
    for (const auto& v : near_kernel) DDM_CHECK(v.size() == rows(), "Mat: set_near_kernel() vector size mismatch, vector is {} but matrix has {} rows", v.size(), rows());
    near_kernel_ = std::move(near_kernel);
  }

  // Get the near kernel modes that were set via set_near_kernel(). Empty if none were set.
  const std::vector<Vec<T>>& get_near_kernel() const
  {
    return near_kernel_;
  }

  // nullptr if the matrix is sequential
  const std::shared_ptr<Communication>& communication() const { return comm_; }

  // Returns true if this is a sequential matrix (i.e. comm is nullptr)
  bool sequential() const { return comm_ == nullptr or comm_->size() == 1; }

  // Print info about the matrix
  void info() const
  {
    if (sequential()) logger::info("Matrix is sequential");
    else {
      logger::info("Matrix is parallel on {} ranks", communication()->size());
      logger::info("Unique `owner` nodes {}", communication()->count_owners());
    }
    logger::info("Recording values added in add_values is {}", record_values_ ? "enabled" : "disabled");
    logger::info("Local matrix info on rank 0");
    {
      logger::increase_indent();
      local().info();
      logger::decrease_indent();
    }
  }

  const ElementBlocks<T>* element_blocks() const { return element_blocks_.has_value() ? &element_blocks_.value() : nullptr; }

  // Replaces the recorded element blocks (see set_record_values()), e.g. by those of a matrix this one is a block of
  // (see extract_block())
  void set_element_blocks(ElementBlocks<T> blocks) { element_blocks_ = std::move(blocks); }

  // The field of every local index for a system of PDEs, e.g. 0 for the velocity and 1 for the pressure dofs of a
  // Stokes matrix (see field_indices())
  void set_fields(std::vector<int> fields)
  {
    DDM_CHECK(std::ssize(fields) == rows(), "Mat: set_fields() got {} fields for {} rows", fields.size(), rows());
    fields_ = std::move(fields);
  }

  // The fields set with set_fields(), empty if none were set
  const std::vector<int>& fields() const { return fields_; }

private:
  friend class LocalMat<T>;

  // The number of ranks holding each local index
  void compute_multiplicity()
  {
    auto ones = local_->create_range_vector();
    ones = T{1};
    comm_->reduce(ones);

    auto view = ones.host_view(read);
    multiplicity_.assign(view.begin(), view.end());
  }

  std::shared_ptr<LocalMat<T>> local_;
  std::shared_ptr<Communication> comm_;

  std::vector<T> multiplicity_;
  std::vector<Index> zeroed_rows_;    ///< see zeroed_rows()
  mutable std::optional<Vec<T>> tmp_; ///< temporary for applyscaleadd()

  bool record_values_ = false;
  std::optional<ElementBlocks<T>> element_blocks_;

  std::shared_ptr<const Mat<T>> A_sym_ = nullptr; // optional symmetric matrix that can be attached to this matrix, see attach_symmetric_matrix()

  std::vector<Vec<T>> near_kernel_; // (Near) kernel modes

  std::vector<int> fields_; ///< see fields()

  Logger::Event* apply_event_; ///< apply() and applyscaleadd()
};

// Creates a matrix whose local matrix has the type given by config["type"]. The pattern must be finalized. comm may
// be nullptr for a sequential matrix. Collective if comm is not nullptr
template <class T>
std::shared_ptr<Mat<T>> create_mat(const Dune::ParameterTree& config, const Pattern& pattern, std::shared_ptr<Communication> comm = nullptr)
{
  return std::make_shared<Mat<T>>(config, create_local_mat<T>(config, pattern), std::move(comm));
}
} // namespace ddm
