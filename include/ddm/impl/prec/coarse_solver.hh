#pragma once

#include "ddm/check.hh"
#include "ddm/index.hh"
#include "ddm/logger.hh"
#include "ddm/mat/local_mat.hh"
#include "ddm/mat/mat.hh"
#include "ddm/mat/pattern.hh"
#include "ddm/multivec/multivec.hh"
#include "ddm/registry.hh"
#include "ddm/solver/solver.hh"
#include "ddm/vec/vec.hh"

#include <dune/common/parallel/mpitraits.hh>
#include <dune/common/parametertree.hh>
#include <memory>
#include <mpi.h>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace ddm {
/** The rows of the coarse matrix A_0 that one rank holds: the rows `first_row`, ..., `first_row + n_rows - 1`. The
 *  ranks hold consecutive ranges of rows, rank by rank.
 *
 *  The rows come in row blocks, one after the other: row block 0 holds the first rows, row block 1 the next ones, and
 *  so on. A row block is dense on its columns.
 */
template <class T>
struct CoarseRows {
  struct RowBlock {
    std::vector<Index> cols;             ///< global number of each column of values, increasing
    std::shared_ptr<MultiVec<T>> values; ///< the entries, values->cols() == cols.size()
  };

  Index first_row = 0;          ///< global number of our first row
  Index n_rows = 0;             ///< number of our rows, the sum of the rows of all row blocks
  std::vector<RowBlock> blocks; ///< our rows, in order
};

/** Solver for the coarse problem A_0 x_0 = d_0 of a coarse correction, set up from the rows of A_0 that every rank
 *  holds (see CoarseRows). Every rank holds the entries of d_0 and x_0 with the numbers of its rows.
 *
 *  Made by create_coarse_solver().
 *
 *  @ingroup extending
 */
template <class T>
class CoarseSolver {
public:
  virtual ~CoarseSolver() = default;

  /// Overwrites `c`, our entries of d_0, with our entries of x_0. Collective.
  virtual void solve(Vec<T>& c) = 0;

  /// Logs what the solver is. Collective.
  virtual void info() const = 0;
};

/** Gathers the coarse matrix on rank 0 and solves the coarse problem there with a sequential solver. Every solve
 *  gathers d_0 on rank 0 and scatters x_0 from there.
 *
 *  @config the subtree `coarse` of TwoLevelSchwarzPrec, `type = rank0`
 *  - `mat`:    config of the coarse matrix (see create_local_mat_like(), default: the type of the local matrix of A)
 *  - `solver`: config of the solver for the coarse problem (see create_subproblem_solver(), default: exact solve)
 *  - `prec`:   config of the preconditioner of that solver (see create_subproblem_solver())
 */
template <class T>
class Rank0CoarseSolver final : public CoarseSolver<T> {
public:
  /** Gathers the rows on rank 0 and sets up the solver there. Collective.
   *
   *  @param config the subtree `coarse`
   *  @param comm   the communicator of the ranks that hold rows
   *  @param rows   our rows of A_0
   *  @param A      the matrix of the fine level, the coarse matrix gets the type of its local matrix by default, and is
   *                declared Hermitian if `A` is
   */
  Rank0CoarseSolver(const Dune::ParameterTree& config, MPI_Comm comm, const CoarseRows<T>& rows, const Mat<T>& A)
      : comm_(comm)
      , solve_event_(Logger::get().registerOrGetEvent("Coarse correction", "coarse solve"))
  {
    MPI_Comm_rank(comm_, &rank_);
    int size{};
    MPI_Comm_size(comm_, &size);

    // Every rank sends the number of its rows, the shape (rows and columns) of every row block, the columns of all row
    // blocks, and their values (column by column, one row block after the other). The rows are numbered rank by rank,
    // so the row counts also give the position of every rank's part of the coarse vectors.
    // TODO(20261126-093234): Avoid the host views
    std::vector<Index> shapes;
    std::vector<Index> cols;
    std::vector<T> values;
    for (const auto& row_block : rows.blocks) {
      shapes.push_back(row_block.values->rows());
      shapes.push_back(row_block.values->cols());
      cols.insert(cols.end(), row_block.cols.begin(), row_block.cols.end());
      const auto view = row_block.values->host_view(read);
      values.insert(values.end(), view.data(), view.data() + view.size());
    }

    // counts[k][p] and displs[k][p] for the shapes (k = 0), columns (1) and values (2) of rank p
    std::vector<int> counts[3];
    std::vector<int> displs[3];
    std::vector<Index> all_shapes;
    std::vector<Index> all_cols;
    std::vector<T> all_values;
    {
      Logger::ScopedLog sl{Logger::get().registerOrGetEvent("Coarse correction", "gather")};
      const Index sizes[4] = {rows.n_rows, static_cast<Index>(shapes.size()), static_cast<Index>(cols.size()), static_cast<Index>(values.size())};
      std::vector<Index> all_sizes(rank_ == 0 ? 4 * size : 0);
      MPI_Gather(sizes, 4, Dune::MPITraits<Index>::getType(), all_sizes.data(), 4, Dune::MPITraits<Index>::getType(), 0, comm_);

      if (rank_ == 0) {
        row_counts_.assign(size, 0);
        row_displs_.assign(size, 0);
        for (int k = 0; k < 3; ++k) {
          counts[k].assign(size, 0);
          displs[k].assign(size, 0);
        }
        for (int p = 0; p < size; ++p) {
          row_counts_[p] = static_cast<int>(all_sizes[4 * p]);
          for (int k = 0; k < 3; ++k) counts[k][p] = static_cast<int>(all_sizes[4 * p + 1 + k]);
          if (p > 0) {
            row_displs_[p] = row_displs_[p - 1] + row_counts_[p - 1];
            for (int k = 0; k < 3; ++k) displs[k][p] = displs[k][p - 1] + counts[k][p - 1];
          }
        }
      }

      const auto gather = [&]<class U>(const std::vector<U>& local, int k) {
        std::vector<U> all(rank_ == 0 ? displs[k].back() + counts[k].back() : 0);
        MPI_Gatherv(local.data(), static_cast<int>(local.size()), Dune::MPITraits<U>::getType(), all.data(), counts[k].data(), displs[k].data(), Dune::MPITraits<U>::getType(), 0, comm_);
        return all;
      };
      all_shapes = gather(shapes, 0);
      all_cols = gather(cols, 1);
      all_values = gather(values, 2);
    }

    if (rank_ != 0) return;

    // Calls f(rows, cols, values) for every row block of every rank, with the global numbers of its rows and columns
    // and its values column by column
    const auto for_each_row_block = [&](auto&& f) {
      std::vector<Index> block_rows;
      for (int p = 0; p < size; ++p) {
        Index row = row_displs_[p];
        const Index* col = all_cols.data() + displs[1][p];
        const T* value = all_values.data() + displs[2][p];
        for (int b = 0; b < counts[0][p] / 2; ++b) {
          const Index r = all_shapes[displs[0][p] + 2 * b];
          const Index c = all_shapes[displs[0][p] + 2 * b + 1];
          block_rows.resize(r);
          std::iota(block_rows.begin(), block_rows.end(), row);
          f(std::span<const Index>(block_rows), std::span<const Index>(col, c), std::span<const T>(value, r * c));
          row += r;
          col += c;
          value += r * c;
        }
      }
    };

    std::shared_ptr<const Mat<T>> A0;
    const Index n0 = row_displs_.back() + row_counts_.back();
    {
      Logger::ScopedLog sl{Logger::get().registerOrGetEvent("Coarse correction", "assemble")};
      Pattern pattern(n0, n0);
      for_each_row_block([&](std::span<const Index> block_rows, std::span<const Index> block_cols, std::span<const T>) {
        for (auto r : block_rows)
          for (auto c : block_cols) pattern.add(r, c);
      });
      pattern.finalize();

      // The values of a row block are stored column by column like add_values() expects it
      auto A0_local = create_local_mat_like<T>(config.sub("mat"), pattern, A.local());
      for_each_row_block([&](std::span<const Index> block_rows, std::span<const Index> block_cols, std::span<const T> block_values) {
        if (!block_rows.empty() && !block_cols.empty()) A0_local->add_values(block_rows, block_cols, block_values);
      });
      A0_local->assemble();
      A0_local->set_hermitian(A.hermitian());
      A0 = std::make_shared<const Mat<T>>(config.sub("mat"), A0_local, nullptr);
      Logger::get().set_stat("Coarse correction/coarse dofs", static_cast<double>(n0));
      Logger::get().set_stat("Coarse correction/coarse nnz", static_cast<double>(pattern.nnz()));
    }

    Logger::ScopedLog sl{Logger::get().registerOrGetEvent("Coarse correction", "factorize")};
    Logger::DiagnosticScope scope("coarse correction");
    solver_ = create_subproblem_solver<T>(config.sub("solver"), config.sub("prec"), A0);
    d0_.emplace(A0->create_range_vector());
    x0_.emplace(A0->create_domain_vector());
  }

  void solve(Vec<T>& c) override
  {
    Logger::ScopedLog sl{solve_event_};
    gather_defect(c);
    if (rank_ == 0) {
      *x0_ = T{0};
      solver_->solve(*d0_, *x0_);
    }
    scatter_solution(c);
  }

  void info() const override
  {
    logger::info("Coarse problem solved on rank 0");
    if (!solver_) return; // the coarse problem only exists on rank 0

    logger::increase_indent();
    logger::info("Coarse problem size: {}", d0_->size());
    logger::info("Coarse solver info");
    logger::increase_indent();
    solver_->info();
    logger::decrease_indent();
    logger::decrease_indent();
  }

private:
  // Collects every rank's part of d_0 (in c) in d0_ on rank 0. Collective
  // TODO(20261126-093234): Avoid the host views, this is done in every apply()
  void gather_defect(const Vec<T>& c)
  {
    const auto view = c.host_view(read);
    if (rank_ == 0) {
      auto d0 = d0_->host_view(write);
      MPI_Gatherv(view.data(), static_cast<int>(view.size()), Dune::MPITraits<T>::getType(), d0.data(), row_counts_.data(), row_displs_.data(), Dune::MPITraits<T>::getType(), 0, comm_);
    }
    else {
      MPI_Gatherv(view.data(), static_cast<int>(view.size()), Dune::MPITraits<T>::getType(), nullptr, nullptr, nullptr, Dune::MPITraits<T>::getType(), 0, comm_);
    }
  }

  // Hands every rank its part of x_0 (x0_ on rank 0) in c. Collective
  // TODO(20261126-093234): Avoid the host views, this is done in every apply()
  void scatter_solution(Vec<T>& c)
  {
    auto view = c.host_view(write);
    if (rank_ == 0) {
      const auto x0 = x0_->host_view(read);
      MPI_Scatterv(x0.data(), row_counts_.data(), row_displs_.data(), Dune::MPITraits<T>::getType(), view.data(), static_cast<int>(view.size()), Dune::MPITraits<T>::getType(), 0, comm_);
    }
    else {
      MPI_Scatterv(nullptr, nullptr, nullptr, Dune::MPITraits<T>::getType(), view.data(), static_cast<int>(view.size()), Dune::MPITraits<T>::getType(), 0, comm_);
    }
  }

  MPI_Comm comm_;
  int rank_{};
  Logger::Event* solve_event_;

  // Only on rank 0
  std::vector<int> row_counts_;       ///< number of rows of every rank
  std::vector<int> row_displs_;       ///< global number of the first row of every rank
  std::shared_ptr<Solver<T>> solver_; ///< solver for the coarse problem
  std::optional<Vec<T>> d0_;          ///< coarse defect
  std::optional<Vec<T>> x0_;          ///< coarse solution
};

/// The coarse solvers by name, see register_coarse_solver()
/// @ingroup extending
template <class T>
using CoarseSolverRegistry = Registry<std::unique_ptr<CoarseSolver<T>>, MPI_Comm, const CoarseRows<T>&, const Mat<T>&>;

/** Registers a coarse solver: `type = name` in the subtree `coarse` of TwoLevelSchwarzPrec selects it (see
 *  create_coarse_solver()). The factory gets that subtree and the arguments of create_coarse_solver().
 *
 *  @ingroup extending
 */
template <class T>
void register_coarse_solver(std::string name, typename CoarseSolverRegistry<T>::Factory factory)
{
  CoarseSolverRegistry<T>::instance().add(std::move(name), std::move(factory));
}

/** Creates the solver for the coarse problem with the rows `rows` of A_0, of the type `config["type"]`: `rank0` (the
 *  default) for Rank0CoarseSolver, `petsc` for PetscCoarseSolver (only if dune-ddm was built with PETSc, and only for
 *  `T = PetscScalar`). Collective.
 *
 *  @param config the subtree `coarse` of TwoLevelSchwarzPrec
 *  @param comm   the communicator of the ranks that hold rows
 *  @param rows   our rows of A_0
 *  @param A      the matrix of the fine level, A_0 is Hermitian if `A` is declared Hermitian
 */
template <class T>
std::unique_ptr<CoarseSolver<T>> create_coarse_solver(const Dune::ParameterTree& config, MPI_Comm comm, const CoarseRows<T>& rows, const Mat<T>& A)
{
  initialize();
  return CoarseSolverRegistry<T>::instance().create("coarse correction", config, "rank0", comm, rows, A);
}
} // namespace ddm
