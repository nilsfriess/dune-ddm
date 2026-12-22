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
/** A matrix that is stored additively across the ranks, like PETSc's MATIS.
 *
 *  Every rank holds a LocalMat in its local numbering, and the global matrix is the sum of the local ones. The
 *  Communication relates the local indices of the ranks to each other. Without a Communication, the matrix is
 *  sequential and just the local matrix.
 *
 *  As a linear operator, it expects consistent vectors (every rank holding an index has the same value for it) and
 *  returns consistent vectors: apply() multiplies with the local matrix and sums the result over all holders.
 *
 *  The matrix is assembled locally: add_values() and zero_rows() take local indices and only change the local matrix.
 *  A matrix is usually made with create_mat().
 *
 *  @config the subtree passed to create_mat(), e.g. `mat`
 *  - `type`:          the type of the local matrix (default `istl`)
 *  - `record_values`: record the element matrices, see set_record_values() (default false)
 *
 *  @ingroup linalg
 */
template <class T>
class Mat final : public Dune::LinearOperator<Vec<T>, Vec<T>> {
public:
  using field_type = T; ///< the scalar type

  /// Wraps `local`, see create_mat(). Collective if `comm` is not `nullptr`.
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

  /// The number of rows of the local matrix
  Index rows() const { return local_->rows(); }
  /// The number of columns of the local matrix
  Index cols() const { return local_->cols(); }
  /// The backend of the local matrix
  BackendId backend() const { return local_->backend(); }

  /// The ISTL solver category: sequential if sequential() is true, overlapping otherwise
  Dune::SolverCategory::Category category() const override { return sequential() ? Dune::SolverCategory::sequential : Dune::SolverCategory::overlapping; }

  /// Adds a block of values to the local matrix, see LocalMat::add_values(). The indices are local.
  void add_values(std::span<const Index> rows, std::span<const Index> cols, std::span<const T> vals)
  {
    // TODO: This interface in principle allows device-resident data. But the element_blocks_ recording only works for host-data.
    if (record_values_) {
      DDM_CHECK(!rows.empty(), "mat: recording add_values() requires a non-empty element block");
      DDM_ASSERT(std::ranges::equal(rows, cols), "mat: recording add_values() requires rows == cols (one element matrix per call)");
      DDM_ASSERT(vals.size() == rows.size() * rows.size(), "mat: recording add_values() got {} values for a {}x{} block", vals.size(), rows.size(), rows.size());
      element_blocks_->add(rows, vals);
    }
    local_->add_values(rows, cols, vals);
  }

  /** Enables storing the element matrices that are passed to add_values() during the assembly of a finite element
   *  problem.
   *
   *  If `flag` is true, the element matrices passed to add_values() are stored, see element_blocks(). `n_elements` and
   *  `n_dofs_per_element` are hints to allocate the space beforehand. If `flag` is false, recording stops, and the
   *  blocks recorded so far are kept.
   *
   *  This only makes sense if add_values() is called with one element matrix at a time. This cannot be checked at
   *  runtime, so the assembly has to be structured that way.
   *
   *  The spectral coarse spaces of the two-level Schwarz preconditioner (e.g. GenEO) need the element matrices, so call
   *  this function (or set `record_values = true` in the config) before assembling a matrix for them.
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

  /// Finishes the assembly. Must be called after the last add_values() and before the matrix is used.
  void assemble() { local_->assemble(); }

  /// Whether assemble() has been called
  bool is_assembled() const { return local_->is_assembled(); }

  /** Sets the given rows of the global matrix to zero and their diagonal entries to `diag`, e.g. for Dirichlet
   *  boundary conditions.
   *
   *  Every rank holding one of the rows must pass it: each of them sets its local diagonal entry to `diag` / (number of
   *  holders), so that the sum is `diag` and the local matrices stay invertible.
   */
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

  /** As zero_rows(), but also sets the columns to zero, so that a symmetric matrix stays symmetric. For Dirichlet
   *  conditions, this gives the same solution if it is zero at these rows, e.g. a correction.
   */
  void zero_rows_and_cols(std::span<const Index> rows, T diag = T{1})
  {
    zeroed_rows_.insert(zeroed_rows_.end(), rows.begin(), rows.end());
    local_->zero_rows_and_cols(rows, diag);
    if (!comm_) return;

    // The rows are zero now, zero_rows() only sets the diagonal entries
    for (auto i : rows) local_->zero_rows(std::span(&i, 1), diag / multiplicity_[static_cast<std::size_t>(i)]);
  }

  /// All rows passed to zero_rows() or zero_rows_and_cols() so far (possibly with duplicates), e.g. the Dirichlet dofs
  const std::vector<Index>& zeroed_rows() const { return zeroed_rows_; }

  /// `y = A x`. Collective.
  void apply(const Vec<T>& x, Vec<T>& y) const override
  {
    Logger::ScopedLog sl{apply_event_};
    local_->mv(x, y);
    if (comm_) comm_->reduce(y);
  }

  /// `y = y + alpha A x`. Collective.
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

  /// A zero vector `x` from the domain of the matrix, i.e. one that can be used in `apply(x, y)`
  Vec<T> create_domain_vector() const { return local_->create_domain_vector(); }

  /// A zero vector `y` from the range of the matrix, i.e. one that can be used in `apply(x, y)`
  Vec<T> create_range_vector() const { return local_->create_range_vector(); }

  /// Zero vectors `{x, y}` that can be used in `apply(x, y)`
  std::pair<Vec<T>, Vec<T>> create_vectors() const { return {create_domain_vector(), create_range_vector()}; }

  /// Fills `diag` with the diagonal of the global matrix, a consistent vector. Collective.
  void get_diag(Vec<T>& diag) const
  {
    local_->get_diag(diag);
    if (comm_) comm_->reduce(diag);
  }

  /** Attaches a symmetric positive semidefinite matrix that belongs to this matrix, see get_symmetric_part().
   *
   *  The MS-GFEM coarse spaces need such a matrix for nonsymmetric problems. For a convection-diffusion problem, for
   *  example, it is the matrix of the PDE assembled without the convection term. Usually, the element matrices of
   *  `A_sym` should be recorded (see set_record_values()) when it is used for MS-GFEM.
   */
  void attach_symmetric_matrix(std::shared_ptr<const Mat<T>> A_sym) { A_sym_ = std::move(A_sym); }

  /// The matrix attached with attach_symmetric_matrix(), `nullptr` if none was attached
  std::shared_ptr<const Mat<T>> get_symmetric_part() const { return A_sym_; }

  /// The local matrix of this rank
  LocalMat<T>& local() { return *local_; }
  /// The local matrix of this rank
  const LocalMat<T>& local() const { return *local_; }

  /// Declares whether the matrix is Hermitian (symmetric for real `T`), see LocalMat::set_hermitian(). The flag is
  /// stored in the local matrix. Its restrictions to the overlapping subdomain (see overlapping_matrix()) take it over.
  void set_hermitian(bool hermitian) { local_->set_hermitian(hermitian); }
  /// Whether the matrix is declared Hermitian, see set_hermitian()
  bool hermitian() const { return local_->hermitian(); }

  /// Sets vectors that span the (near) kernel of the matrix, e.g. for the Nicolaides coarse space
  void set_near_kernel(std::vector<Vec<T>> near_kernel)
  {
    for (const auto& v : near_kernel) DDM_CHECK(v.size() == rows(), "Mat: set_near_kernel() vector size mismatch, vector is {} but matrix has {} rows", v.size(), rows());
    near_kernel_ = std::move(near_kernel);
  }

  /// The (near) kernel vectors set with set_near_kernel(), empty if none were set
  const std::vector<Vec<T>>& get_near_kernel() const
  {
    return near_kernel_;
  }

  /// The communication of the matrix, `nullptr` if it was created without one
  const std::shared_ptr<Communication>& communication() const { return comm_; }

  /// Whether the matrix is sequential, i.e. has no Communication or one on a single rank
  bool sequential() const { return comm_ == nullptr or comm_->size() == 1; }

  /// Prints information about the matrix and its local matrix on rank 0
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

  /// The element matrices recorded by add_values(), `nullptr` if recording was never enabled (see set_record_values())
  const ElementBlocks<T>* element_blocks() const { return element_blocks_.has_value() ? &element_blocks_.value() : nullptr; }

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

  Logger::Event* apply_event_; ///< apply() and applyscaleadd()
};

/** Creates a matrix whose local matrix has the type `config["type"]` and the sparsity pattern `pattern`.
 *
 *  The pattern must be finalized. `comm` may be `nullptr` for a sequential matrix. Collective if `comm` is not
 *  `nullptr`. See Mat for the config.
 *
 *  @ingroup linalg
 */
template <class T>
std::shared_ptr<Mat<T>> create_mat(const Dune::ParameterTree& config, const Pattern& pattern, std::shared_ptr<Communication> comm = nullptr)
{
  return std::make_shared<Mat<T>>(config, create_local_mat<T>(config, pattern), std::move(comm));
}
} // namespace ddm
