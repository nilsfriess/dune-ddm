#pragma once

// Only available if dune-ddm was built with PETSc (DUNE_DDM_HAVE_PETSC)

#include "ddm/check.hh"
#include "ddm/communication.hh"
#include "ddm/eigensolver/eigensolver.hh"
#include "ddm/impl/petsc_interface.hh"
#include "ddm/impl/petsc_mat.hh"
#include "ddm/impl/prec/coarse_correction_petsc.hh"
#include "ddm/impl/prec/coarse_spaces/common.hh"
#include "ddm/index.hh"
#include "ddm/logger.hh"
#include "ddm/mat/local_mat.hh"
#include "ddm/mat/mat.hh"
#include "ddm/mat/pattern.hh"
#include "ddm/multivec/multivec.hh"
#include "ddm/neumann.hh"
#include "ddm/overlap.hh"
#include "ddm/region.hh"
#include "ddm/solver/solver.hh"
#include "ddm/sparse_exchange.hh"

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wextra-semi"
#include <Eigen/Dense>
#pragma GCC diagnostic pop

#include <algorithm>
#include <cstddef>
#include <dune/common/parametertree.hh>
#include <map>
#include <memory>
#include <mpi.h>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ddm {
namespace detail {
inline constexpr int agdsw_columns_tag = 130;
inline constexpr int agdsw_values_tag = 131;

/// The coarse functions of one interface component e, with their values on e
template <class T>
struct ComponentFunctions {
  PetscInt first_col = 0; ///< the global number of the first function
  PetscInt n = 0;         ///< the number of functions
  std::vector<T> values;  ///< dofs x n, column-major, the dofs in the order of InterfaceComponent::dofs
};

/// The slab of the dofs `component`: all indices with a distance of at most `layers` to them in `graph`, a graph on the
/// overlapping index set. This is the union of `layers` layers of elements around the component.
inline Region slab_region(std::span<const Index> component, const Pattern& graph, int layers)
{
  std::vector<bool> reached(static_cast<std::size_t>(graph.rows()), false);
  std::vector<Index> indices(component.begin(), component.end());
  for (auto i : indices) reached[i] = true;
  std::size_t first = 0; // the indices added in the previous round start here
  for (int round = 0; round < layers; ++round) {
    const auto last = indices.size();
    for (; first < last; ++first)
      for (auto j : graph.row(indices[first]))
        if (!reached[j]) {
          reached[j] = true;
          indices.push_back(static_cast<Index>(j));
        }
  }
  std::ranges::sort(indices);
  return Region::from_indices(graph.rows(), std::move(indices));
}

/** Eigenvectors of A u = lambda B u with lambda below the threshold (at least one), restricted to the rows `e`, for a B
 *  that is zero outside of the rows and columns `e`. Returns them column-major.
 *
 *  Eliminating the other rows gives the dense problem S v = lambda B_ee v with the Schur complement S of A on e. It is
 *  computed from the block of (A - sigma B)^{-1} on e, which is (S - sigma B_ee)^{-1}: with G = B_ee (S - sigma B_ee)^{-1} B_ee,
 *  it is equivalent to G v = 1 / (lambda - sigma) B_ee v. This takes |e| solves.
 *
 *  Uses the keys `threshold`, `nev_max`, `shift`, `solver` and `prec` of `config`, the config of the eigensolver.
 */
template <class T>
std::vector<T> solve_component_gevp_dense(const Dune::ParameterTree& config, const LocalMat<T>& A, const LocalMat<T>& B, std::span<const Index> e)
{
  using Matrix = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic>;
  const Index n = std::ssize(e);
  const T sigma = config.get("shift", T{-1e-3});
  const auto threshold = config.get<T>("threshold");
  const auto nev_max = config.get<Index>("nev_max");

  auto unit = A.create_domain_multivector(n);
  unit->zero();
  {
    auto view = unit->host_view(read_write);
    for (Index k = 0; k < n; ++k) view(e[k], k) = T{1};
  }
  auto rhs = A.create_range_multivector(n);
  B.spmm(*unit, *rhs); // the columns e of B

  const auto shifted = std::make_shared<const Mat<T>>(Dune::ParameterTree{}, add(A, -sigma, B), nullptr);
  auto X = A.create_domain_multivector(n);
  X->zero();
  create_subproblem_solver<T>(config.sub("solver"), config.sub("prec"), shifted)->solve(*rhs, *X);

  auto X_e = X->create_multivector(n, n);
  auto B_e = rhs->create_multivector(n, n);
  X->pack_rows(e, *X_e);
  rhs->pack_rows(e, *B_e);
  const auto x_view = X_e->host_view(read);
  const auto b_view = B_e->host_view(read);
  const Eigen::Map<const Matrix> x(x_view.data(), n, n);
  const Eigen::Map<const Matrix> b(b_view.data(), n, n);

  const Matrix G = b * x;
  const Eigen::GeneralizedSelfAdjointEigenSolver<Matrix> eig(T(0.5) * (G + G.transpose()), b);
  DDM_CHECK(eig.info() == Eigen::Success, "agdsw: the dense eigensolver failed for a component of {} dofs", n);

  // The eigenvalues mu = 1 / (lambda - sigma) are in increasing order
  Index count = 1;
  while (count < std::min<Index>(n, nev_max) && sigma + 1 / eig.eigenvalues()[n - 1 - count] < threshold) ++count;
  const Matrix v = eig.eigenvectors().rightCols(count).rowwise().reverse();
  return {v.data(), v.data() + v.size()};
}
/// The rank that solves the eigenproblem of a component. The sharing ranks take turns to spread the work.
inline int component_owner(const InterfaceComponent& c)
{
  return c.ranks[static_cast<std::size_t>(c.first_dof % std::ssize(c.ranks))];
}

/** Solves the eigenproblem of one interface component, see agdsw_coarse_space(). Returns the eigenvectors on its dofs,
 *  column-major.
 *
 *  @param config    the subtree `coarse_space`, with all keys of `eigensolver` set that have a default for AGDSW
 *  @param neumann   assembles the Neumann matrix on the slab
 *  @param graph     the graph of the overlapping index set, which defines the slab
 *  @param A         the entries of the assembled matrix on the overlapping index set
 *  @param dirichlet the Dirichlet dofs in the overlapping index set
 *  @param dofs      the dofs of the component, none of them is a Dirichlet dof
 *  @param layers    the number of layers of the slab
 */
template <class T>
std::vector<T> solve_component_gevp(const Dune::ParameterTree& config,
                                    const NeumannAssembler<T>& neumann,
                                    const Pattern& graph,
                                    const HostCsr<T>& A,
                                    std::span<const Index> dirichlet,
                                    std::span<const Index> dofs,
                                    int layers)
{
  const auto slab = slab_region(dofs, graph, layers);
  auto lhs = neumann.matrix(config.sub("neumann_mat"), slab);
  check_hermitian_neumann_matrix(*lhs, "agdsw_coarse_space");
  lhs->zero_rows_and_cols(slab.region_indices(dirichlet), T{1});
  lhs->set_hermitian(true);

  // A_ee on the slab, zero outside of e
  std::vector<Index> e;                          // the component in the numbering of the slab
  std::unordered_map<Index, Index> slab_indices; // the same as a map: overlapping index -> slab index
  for (auto i : dofs) {
    e.push_back(slab.region_index(i));
    slab_indices.emplace(i, e.back());
  }
  const auto for_each_entry = [&](auto&& visit) {
    for (auto i : dofs)
      for (auto k = A.row_ptr[i]; k < A.row_ptr[i + 1]; ++k)
        if (const auto it = slab_indices.find(A.cols[k]); it != slab_indices.end()) visit(slab_indices.at(i), it->second, A.values[k]);
  };
  Pattern pattern(slab.size(), slab.size());
  for_each_entry([&](Index i, Index j, T) { pattern.add(i, j); });
  pattern.finalize();
  auto rhs = lhs->create_like(pattern);
  for_each_entry([&](Index i, Index j, T v) { rhs->add_values(std::span(&i, 1), std::span(&j, 1), std::span(&v, 1)); });
  rhs->assemble();
  rhs->set_hermitian(true);

  const auto n = std::ssize(dofs);
  auto eigen_config = config.sub("eigensolver");
  if (!eigen_config.hasKey("nev_max")) eigen_config["nev_max"] = std::to_string(n);
  // The iterative eigensolvers need many more dofs than Lanczos vectors, since the rank of B is only n
  if (n <= std::max(config.get("dense_max_size", 500), 4 * eigen_config.get<int>("ncv"))) return solve_component_gevp_dense<T>(eigen_config, *lhs, *rhs, e);

  auto eigensolver = create_eigensolver<T>(eigen_config, lhs, rhs);
  eigensolver->solve();
  const auto vectors = eigensolver->vectors();
  const auto v_e = vectors->create_multivector(static_cast<Index>(n), vectors->cols());
  vectors->pack_rows(e, *v_e);
  const auto view = v_e->host_view(read);
  return {view.begin(), view.end()};
}

/** Completes `functions` with those of the components that other ranks own. Both sides go through the components in the
 *  same order, so the messages need no information on the components. Collective.
 */
template <class T>
void exchange_component_functions(const Communication& comm, std::span<const InterfaceComponent> components, std::span<ComponentFunctions<T>> functions)
{
  std::map<int, std::vector<PetscInt>> columns_out;
  std::map<int, std::vector<T>> values_out;
  for (std::size_t k = 0; k < components.size(); ++k) {
    if (component_owner(components[k]) != comm.rank()) continue;
    const auto& f = functions[k];
    for (auto peer : components[k].ranks) {
      if (peer == comm.rank()) continue;
      columns_out[peer].insert(columns_out[peer].end(), {f.first_col, f.n});
      values_out[peer].insert(values_out[peer].end(), f.values.begin(), f.values.end());
    }
  }
  const auto columns_in = sparse_exchange(comm.mpi_comm(), agdsw_columns_tag, columns_out);
  const auto values_in = sparse_exchange(comm.mpi_comm(), agdsw_values_tag, values_out);

  std::map<int, std::pair<std::size_t, std::size_t>> next; // peer -> the next entry of its columns and of its values
  for (std::size_t k = 0; k < components.size(); ++k) {
    const auto peer = component_owner(components[k]);
    if (peer == comm.rank()) continue;
    auto& f = functions[k];
    auto& [c, v] = next[peer];
    f.first_col = columns_in.at(peer).at(c++);
    f.n = columns_in.at(peer).at(c++);
    const auto values = std::span(values_in.at(peer)).subspan(v, f.n * components[k].dofs.size());
    f.values.assign(values.begin(), values.end());
    v += values.size();
  }
}

/** The coarse functions of `components` on the original index set, one column per function: the values on the component,
 *  zero on the rest of the interface, and u_I = -A_II^{-1} A_IG u_G in the interior dofs `interior`.
 *
 *  `config` is the subtree `coarse_space.extension`.
 */
template <class T>
std::unique_ptr<MultiVec<T>> extend_component_functions(const Dune::ParameterTree& config,
                                                        const LocalMat<T>& A,
                                                        std::span<const InterfaceComponent> components,
                                                        std::span<const ComponentFunctions<T>> functions,
                                                        const std::vector<Index>& interior)
{
  Index m = 0;
  for (const auto& f : functions) m += static_cast<Index>(f.n);
  auto Phi = A.create_domain_multivector(m);
  Phi->zero();
  {
    auto phi = Phi->host_view(read_write);
    Index col = 0;
    for (std::size_t k = 0; k < components.size(); ++k) {
      const auto& dofs = components[k].dofs;
      for (PetscInt j = 0; j < functions[k].n; ++j, ++col)
        for (std::size_t i = 0; i < dofs.size(); ++i) phi(dofs[i], col) = functions[k].values[j * dofs.size() + i];
    }
  }
  if (m == 0 || interior.empty()) return Phi;

  // No other rank has contributions to the interior rows, so they are complete in the local matrix
  auto A_Phi = A.create_range_multivector(m);
  A.spmm(*Phi, *A_Phi);
  auto rhs = A_Phi->create_multivector(std::ssize(interior), m);
  A_Phi->pack_rows(interior, *rhs);
  rhs->scale(T{-1});

  const auto A_II = std::make_shared<const Mat<T>>(Dune::ParameterTree{}, submatrix(A, Region::from_indices(A.rows(), interior)), nullptr);
  auto X = Phi->create_multivector(std::ssize(interior), m);
  X->zero();
  create_subproblem_solver<T>(config.sub("solver"), config.sub("prec"), A_II)->solve(*rhs, *X);
  Phi->unpack_rows(*X, interior, 0);
  return Phi;
}

/** The prolongation, a MATAIJ whose rows are distributed by `numbering`. Every rank only sets the rows of the dofs it
 *  owns. Collective.
 *
 *  @param numbering       the global numbers of the fine dofs
 *  @param components      the interface components of this rank
 *  @param functions       their coarse functions
 *  @param interior        the interior dofs
 *  @param Phi             the coarse functions on the original index set, see extend_component_functions()
 *  @param n_own_functions the number of functions this rank owns
 */
template <class T>
PetscMatHandle assemble_prolongation(const PetscNumbering& numbering,
                                     std::span<const InterfaceComponent> components,
                                     std::span<const ComponentFunctions<T>> functions,
                                     std::span<const Index> interior,
                                     const MultiVec<T>& Phi,
                                     PetscInt n_own_functions)
{
  // An interior row has entries in all columns of Phi, an interface row only in those of its component, and the row of a
  // Dirichlet dof has none
  struct Columns {
    std::size_t first = 0;
    std::size_t count = 0;
  };
  std::vector<PetscInt> cols; // column of Phi -> global number of the function
  std::vector<Columns> row_cols(numbering.global().size());
  for (std::size_t k = 0; k < components.size(); ++k) {
    for (auto i : components[k].dofs) row_cols[i] = {cols.size(), static_cast<std::size_t>(functions[k].n)};
    for (PetscInt j = 0; j < functions[k].n; ++j) cols.push_back(functions[k].first_col + j);
  }
  for (auto i : interior) row_cols[i] = {0, cols.size()};

  PetscMatHandle P;
  const auto n_owned = static_cast<PetscInt>(numbering.owned().size());
  DDM_PETSC_CALL(MatCreate(numbering.mpi_comm(), P.ptr()));
  DDM_PETSC_CALL(MatSetSizes(P, n_owned, n_own_functions, PETSC_DETERMINE, PETSC_DETERMINE));
  DDM_PETSC_CALL(MatSetType(P, MATAIJ));
  PetscInt first_own = 0;
  PetscInt end_own = 0;
  DDM_PETSC_CALL(MatGetOwnershipRangeColumn(P, &first_own, &end_own));
  std::vector<PetscInt> d_nnz;
  std::vector<PetscInt> o_nnz;
  for (auto i : numbering.owned()) {
    const auto row = std::span(cols).subspan(row_cols[i].first, row_cols[i].count);
    d_nnz.push_back(static_cast<PetscInt>(std::ranges::count_if(row, [&](PetscInt c) { return first_own <= c && c < end_own; })));
    o_nnz.push_back(static_cast<PetscInt>(row.size()) - d_nnz.back());
  }
  DDM_PETSC_CALL(MatXAIJSetPreallocation(P, 1, d_nnz.data(), o_nnz.data(), nullptr, nullptr));
  DDM_PETSC_CALL(MatSetOption(P, MAT_NO_OFF_PROC_ENTRIES, PETSC_TRUE));

  const auto phi = Phi.host_view(read);
  std::vector<T> values;
  for (auto i : numbering.owned()) {
    const auto [first, count] = row_cols[i];
    values.clear();
    for (auto c = first; c < first + count; ++c) values.push_back(phi(i, static_cast<Index>(c)));
    DDM_PETSC_CALL(MatSetValues(P, 1, &numbering.global()[i], static_cast<PetscInt>(count), cols.data() + first, values.data(), INSERT_VALUES));
  }
  DDM_PETSC_CALL(MatAssemblyBegin(P, MAT_FINAL_ASSEMBLY));
  DDM_PETSC_CALL(MatAssemblyEnd(P, MAT_FINAL_ASSEMBLY));
  return P;
}
} // namespace detail

/** The coarse space of the adaptive GDSW method (AGDSW, Heinlein, Klawonn, Knepper, Rheinbach) with eigenproblems on
 *  slabs. The interface between the nonoverlapping subdomains of the ranks is split into vertices, edges and faces (see
 *  detail::interface_components()). For every component e,
 *
 *      S_e v = lambda A_ee v
 *
 *  is solved, where A_ee is the block of the assembled matrix A, and S_e is the Schur complement on e of the Neumann
 *  matrix on the slab of e, i.e. of the `slab_layers` layers of elements around e. The eigenvectors with lambda below a
 *  threshold tau are extended by zero to the rest of the interface, and with minimal energy to the interiors of the
 *  subdomains: u_I = -A_II^{-1} A_IG u_G. These extensions are the coarse functions. They are nonzero on all
 *  subdomains that share e.
 *
 *  The original method takes S_e on all of the subdomains that share e. Fewer elements have less energy, so the
 *  eigenvalues on a slab inside of them are smaller, and the same tau gives at least as many coarse functions. The bound
 *  of the condition number with 1 / tau still holds, since every element is in a bounded number of slabs. For the same
 *  reason, the slab does not have to stop at the subdomains that share e, and it does not.
 *
 *  A component of a single dof always gives one coarse function, without an eigenproblem.
 *
 *  One of the ranks that share a component solves its eigenproblem and sends the eigenvectors to the others. This rank
 *  has the elements of the slab in its overlapping subdomain. If `slab_layers` is larger than the overlap of the fine
 *  level, a larger overlapping subdomain is built for this.
 *
 *  If a symmetric matrix is attached to A (see Mat::get_symmetric_part()), the eigenproblems use it instead of A. The
 *  matrix of the eigenproblems must have been assembled with record_values.
 *
 *  Collective.
 *
 *  @config the subtree `coarse_space` of TwoLevelSchwarzPrec with `coarse_space_type = agdsw`
 *  - `slab_layers`:     layers of elements on each side of a component (default: the overlap of the fine level)
 *  - `eigensolver`:     config of the eigensolver (see create_eigensolver()). For AGDSW, the default type is lanczos, the
 *                       default threshold is 0.1, and nev, the minimum number of functions per component, is 1.
 *                       nev_max defaults to the number of dofs of the component
 *  - `dense_max_size`:  components with at most this many dofs, or at most 4 ncv, use a dense eigensolver instead, with
 *                       the threshold, nev_max, shift, solver and prec of `eigensolver` (default 500)
 *  - `neumann_mat`:     config of the Neumann matrices
 *  - `extension.solver`, `extension.prec`: config of the solver for A_II (see create_subproblem_solver())
 *
 *  @ingroup coarse_spaces
 */
template <class T>
PetscCoarseSpace agdsw_coarse_space(const Dune::ParameterTree& config, const FineLevel<T>& fine, std::shared_ptr<const Mat<T>> A)
{
  DDM_CHECK(!A->sequential(), "agdsw_coarse_space: needs a parallel matrix");
  const auto& comm = *A->communication();
  const auto& graph = A->local().pattern();
  const Index n = A->rows();
  auto& logger = Logger::get();

  auto component_config = config;
  const auto set_default = [&](const std::string& key, const std::string& value) {
    if (!component_config.hasKey(key)) component_config[key] = value;
  };
  set_default("eigensolver.type", "lanczos");
  set_default("eigensolver.threshold", "0.1");
  set_default("eigensolver.nev", "1");
  set_default("eigensolver.ncv", "32");

  // The matrix of the eigenproblems on an overlapping subdomain that contains the slabs
  const int layers = config.get("slab_layers", fine.overlap->layers);
  DDM_CHECK(layers >= 1, "agdsw_coarse_space: slab_layers must be at least 1, got {}", layers);
  const auto A_eig = A->get_symmetric_part() ? A->get_symmetric_part() : A;
  auto overlap = fine.overlap;
  auto A_ovlp = fine.A_full;
  if (layers > overlap->layers) overlap = std::make_shared<const Overlap>(extend_overlap(comm, graph, layers));
  if (overlap != fine.overlap || A_eig != A) A_ovlp = overlapping_matrix<T>({}, *A_eig, *overlap);
  const auto dirichlet = detail::overlapping_dirichlet_dofs(*A, *A_ovlp, *overlap);

  // The original indices are the first n ones of the overlapping index set
  const std::span original_dirichlet(dirichlet.begin(), std::ranges::lower_bound(dirichlet, n));
  detail::PetscNumbering numbering(comm);
  std::vector<detail::InterfaceComponent> components;
  {
    Logger::ScopedLog sl{logger.registerOrGetEvent("AGDSW", "interface")};
    components = detail::interface_components(numbering, graph, original_dirichlet);
  }

  // Compute the functions of the components we own, and number them rank by rank
  std::vector<detail::ComponentFunctions<T>> functions(components.size());
  PetscInt n_own_functions = 0;
  {
    const NeumannAssembler<T> neumann(A_eig, overlap);
    Logger::ScopedLog sl{logger.registerOrGetEvent("AGDSW", "eigenproblems")};
    const auto csr = A_ovlp->host_csr();
    int n_eigenproblems = 0;
    for (std::size_t k = 0; k < components.size(); ++k) {
      const auto& dofs = components[k].dofs;
      if (detail::component_owner(components[k]) != comm.rank()) continue;
      auto& f = functions[k];
      if (dofs.size() == 1) f.values.assign(1, T{1});
      else {
        f.values = detail::solve_component_gevp<T>(component_config, neumann, A_ovlp->pattern(), csr, dirichlet, dofs, layers);
        ++n_eigenproblems;
      }
      f.n = static_cast<PetscInt>(f.values.size() / dofs.size());
      f.first_col = n_own_functions;
      n_own_functions += f.n;
    }
    logger.set_stat("AGDSW/eigenproblems", n_eigenproblems);
    logger.set_stat("Coarse space/basis size", static_cast<double>(n_own_functions));
  }
  {
    Logger::ScopedLog sl{logger.registerOrGetEvent("AGDSW", "exchange")};
    PetscInt offset = 0;
    MPI_Exscan(&n_own_functions, &offset, 1, MPIU_INT, MPI_SUM, comm.mpi_comm());
    if (comm.rank() == 0) offset = 0; // MPI_Exscan leaves the result on rank 0 undefined
    for (auto& f : functions) f.first_col += offset;
    detail::exchange_component_functions<T>(comm, components, functions);
  }

  // The interior dofs: all but the interface and the Dirichlet dofs
  std::vector<bool> is_interior(static_cast<std::size_t>(n), true);
  for (auto i : original_dirichlet) is_interior[i] = false;
  for (const auto& c : components)
    for (auto i : c.dofs) is_interior[i] = false;
  std::vector<Index> interior;
  for (Index i = 0; i < n; ++i)
    if (is_interior[i]) interior.push_back(i);

  std::unique_ptr<MultiVec<T>> Phi;
  {
    Logger::ScopedLog sl{logger.registerOrGetEvent("AGDSW", "extension")};
    Phi = detail::extend_component_functions<T>(config.sub("extension"), A->local(), components, functions, interior);
  }
  Logger::ScopedLog sl{logger.registerOrGetEvent("AGDSW", "prolongation")};
  auto P = detail::assemble_prolongation<T>(numbering, components, functions, interior, *Phi, n_own_functions);
  return {std::move(numbering), std::move(P)};
}
} // namespace ddm
