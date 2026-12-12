#pragma once

// A small distributed Q1 Laplacian with recorded element matrices, the one-level Schwarz preconditioners and coarse
// spaces on it, dense reference matrices of the coarse level and the next level of a multilevel method, for the tests
// (see test_local_subdomains.cc, test_coarse_elements.cc, test_aggregation.cc, test_coarse_level.cc, test_next_level.cc
// and test_multilevel.cc). Run on 1, 2 and 4 ranks; with 1 rank there is no communication.

#include "ddm/aggregation.hh"
#include "ddm/check.hh"
#include "ddm/coarse_elements.hh"
#include "ddm/coarse_level.hh"
#include "ddm/coarse_space.hh"
#include "ddm/communication.hh"
#include "ddm/communication_nodes.hh"
#include "ddm/impl/prec/coarse_spaces/common.hh"
#include "ddm/impl/prec/coarse_spaces/geneo.hh"
#include "ddm/impl/prec/coarse_spaces/msgfem.hh"
#include "ddm/impl/prec/coarse_spaces/nicolaides.hh"
#include "ddm/impl/prec/coarse_spaces/ring.hh"
#include "ddm/impl/prec/galerkin.hh"
#include "ddm/impl/prec/schwarz.hh"
#include "ddm/index.hh"
#include "ddm/mat/assembly.hh"
#include "ddm/mat/mat.hh"
#include "ddm/mat/pattern.hh"
#include "ddm/unique_comm.hh"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <dune/common/parallel/mpitraits.hh>
#include <dune/common/parametertree.hh>
#include <map>
#include <memory>
#include <mpi.h>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace ddm::testing {
inline int mpi_rank()
{
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  return rank;
}

inline int mpi_size()
{
  int size = 1;
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  return size;
}

// The concatenation of v over all ranks of comm, in rank order, on all of them. Collective on comm
template <class U>
std::vector<U> all_gather(const std::vector<U>& v, MPI_Comm comm = MPI_COMM_WORLD)
{
  const auto type = Dune::MPITraits<U>::getType();
  const int n = std::ssize(v);
  int size = 1;
  MPI_Comm_size(comm, &size);
  std::vector<int> counts(size);
  MPI_Allgather(&n, 1, MPI_INT, counts.data(), 1, MPI_INT, comm);
  std::vector<int> displs(counts.size());
  std::exclusive_scan(counts.begin(), counts.end(), displs.begin(), 0);
  std::vector<U> all(displs.back() + counts.back());
  MPI_Allgatherv(v.data(), n, type, all.data(), counts.data(), displs.data(), type, comm);
  return all;
}

/** A Q1 Laplacian on the unit square with n x n square elements and Dirichlet conditions on the left edge.
 *
 *  The rows of elements are split into strips, one per rank. A rank holds the vertices of its elements, numbered row
 *  by row. The global id of a vertex is its number in the whole grid, and its owner is the lowest rank that holds it.
 *  Each element matrix is added with one add_values() call and recorded (for the Neumann matrices). The rows of the
 *  vertices on the left edge are unit rows (see Mat::zero_rows()).
 */
struct Laplacian {
  int n;         ///< elements per direction
  int first_row; ///< the first row of vertices of this rank
  int rows;      ///< the number of rows of vertices of this rank
  std::shared_ptr<Mat<double>> A;

  // The grid coordinates of local index k
  int x(Index k) const
  {
    return static_cast<int>(k % (n + 1));
  }
  int y(Index k) const
  {
    return first_row + static_cast<int>(k / (n + 1));
  }

  bool is_dirichlet(Index k) const
  {
    return x(k) == 0;
  }
};

// The element matrix of the Laplacian on a square (it does not depend on the size of the square), for the vertices
// numbered counterclockwise from the lower left one
inline std::array<double, 16> element_matrix()
{
  std::array<double, 16> K{4, -1, -2, -1, -1, 4, -1, -2, -2, -1, 4, -1, -1, -2, -1, 4};
  for (auto& v : K) v /= 6;
  return K;
}

// The matrix on the vertices of L with the element matrix K on every element of L, recorded, with the communication
// comm and unit rows at the Dirichlet vertices. Collective
inline std::shared_ptr<Mat<double>> q1_matrix(const Laplacian& L, std::shared_ptr<Communication> comm, const std::array<double, 16>& K)
{
  const int n = L.n;
  const Index N = static_cast<Index>(L.rows) * (n + 1);
  // The local indices of the vertices of element (ex, ey), counterclockwise from the lower left one
  const auto element = [&](int ex, int ey) {
    const Index k = static_cast<Index>(ey - L.first_row) * (n + 1) + ex;
    return std::array<Index, 4>{k, k + 1, k + n + 2, k + n + 1};
  };
  const int last = L.first_row + L.rows - 1;

  Pattern pattern(N, N, 9);
  for (int ey = L.first_row; ey < last; ++ey)
    for (int ex = 0; ex < n; ++ex)
      for (auto i : element(ex, ey))
        for (auto j : element(ex, ey)) pattern.add(i, j);
  pattern.finalize();

  Dune::ParameterTree config;
  config["record_values"] = "true";
  auto A = create_mat<double>(config, pattern, std::move(comm));
  for (int ey = L.first_row; ey < last; ++ey)
    for (int ex = 0; ex < n; ++ex) {
      const auto dofs = element(ex, ey);
      A->add_values(dofs, dofs, K);
    }
  A->assemble();

  std::vector<Index> dirichlet;
  for (Index k = 0; k < N; ++k)
    if (L.is_dirichlet(k)) dirichlet.push_back(k);
  A->zero_rows(dirichlet);
  return A;
}

// Collective
inline Laplacian laplacian(int n)
{
  int size = 1;
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  const int rank = mpi_rank();
  DDM_CHECK(n >= size, "laplacian: need at least one row of elements per rank, got {} rows for {} ranks", n, size);

  // The rows of elements [first, last) of this rank
  const int first = rank * n / size;
  const int last = (rank + 1) * n / size;
  Laplacian L{.n = n, .first_row = first, .rows = last - first + 1, .A = nullptr};
  const Index N = static_cast<Index>(L.rows) * (n + 1);

  // The first row of vertices is shared with the rank below, which owns it
  std::vector<CommunicationNodes> nodes(N);
  for (Index k = 0; k < N; ++k) nodes[k] = {.rank = (rank > 0 && L.y(k) == first) ? rank - 1 : rank, .gid = std::int64_t{L.y(k)} * (n + 1) + L.x(k)};
  L.A = q1_matrix(L, std::make_shared<Communication>(MPI_COMM_WORLD, nodes), element_matrix());
  return L;
}

/** The matrix of L.A with the element matrices K + shift M instead of K, where M is the Q1 mass matrix of an element (a
 *  square with side 1 / L.n): with a negative shift -k^2, the Helmholtz operator -Laplace - k^2, with a positive one
 *  its energy matrix. The same rows, communication and Dirichlet rows as L.A. Collective
 */
inline std::shared_ptr<Mat<double>> shifted_laplacian(const Laplacian& L, double shift)
{
  const double h = 1. / L.n;
  auto K = element_matrix();
  const std::array<double, 16> M{4, 2, 1, 2, 2, 4, 2, 1, 1, 2, 4, 2, 2, 1, 2, 4};
  for (std::size_t i = 0; i < K.size(); ++i) K[i] += shift * h * h / 36 * M[i];
  return q1_matrix(L, L.A->communication(), K);
}

// The one-level Schwarz preconditioner for A with the given overlap, number of local subdomains per rank and type of
// the partition of unity (see partition_of_unity()). The subdomain matrices are not factorised. Collective
inline std::unique_ptr<SchwarzPrec<double>> schwarz(std::shared_ptr<const Mat<double>> A, int overlap, int local_subdomains, const std::string& pou = "distance")
{
  Dune::ParameterTree config;
  config["overlap"] = std::to_string(overlap);
  config["local_subdomains"] = std::to_string(local_subdomains);
  config["pou.type"] = pou;
  return std::make_unique<SchwarzPrec<double>>(config, std::move(A), true);
}

// What the coarse spaces need from prec, as in TwoLevelSchwarzPrec. The subdomain solvers are always set up, which is
// cheap for the small test problems
inline FineLevel<double> fine_level(SchwarzPrec<double>& prec)
{
  return {.overlap = prec.get_overlap(),
          .subdomains = prec.get_subdomains(),
          .pous = prec.get_pous(),
          .A_full = prec.get_full_overlapping_mat(),
          .A_subs = prec.get_overlapping_mats(),
          .solvers = prec.get_subdomain_solvers()};
}

// A coarse space of the tests: the coarse_space_type of TwoLevelSchwarzPrec and its config, in addition to
// eigensolver.nev (see coarse_space())
struct CoarseSpaceCase {
  std::string name;
  std::string type;
  std::vector<std::pair<std::string, std::string>> config;

  // True for the coarse spaces whose basis vectors are A-harmonic inside of their subdomain, see test_harmonic()
  bool harmonic() const
  {
    return type != "nicolaides" && type != "geneo";
  }
};

inline const std::vector<CoarseSpaceCase> coarse_space_cases{
    {"nicolaides", "nicolaides", {}},
    {"geneo", "geneo", {}},
    {"msgfem saddle_point", "msgfem", {{"method", "saddle_point"}}},
    {"msgfem projected", "msgfem", {{"method", "projected"}}},
    {"msgfem two_sided", "msgfem", {{"method", "two_sided"}}},
    {"msgfem two_sided, ring inner product", "msgfem", {{"method", "two_sided"}, {"inner_product", "ring"}}},
    {"geneo_ring from_ring", "geneo_ring", {{"extension", "from_ring"}}},
    {"geneo_ring from_boundary", "geneo_ring", {{"extension", "from_boundary"}}},
    {"msgfem_ring from_ring", "msgfem_ring", {{"method", "saddle_point"}, {"extension", "from_ring"}}},
    {"msgfem_ring from_boundary", "msgfem_ring", {{"method", "saddle_point"}, {"extension", "from_boundary"}}},
};

// The coarse space of c for the fine level fine of the matrix A with nev vectors per local subdomain, built as in
// TwoLevelSchwarzPrec. Collective
inline std::shared_ptr<const CoarseSpace<double>> coarse_space(const CoarseSpaceCase& c, const FineLevel<double>& fine, std::shared_ptr<const Mat<double>> A, int nev = 3)
{
  Dune::ParameterTree config;
  config["eigensolver.nev"] = std::to_string(nev);
  for (const auto& [key, value] : c.config) config[key] = value;

  if (c.type == "nicolaides") return nicolaides_coarse_space<double>(fine, *A);
  if (c.type == "geneo") return geneo_coarse_space<double>(config, fine, A);
  if (c.type == "msgfem") return msgfem_coarse_space<double>(config, fine, A);
  return ring_coarse_space<double>(config, fine, A, c.type == "msgfem_ring");
}

// The matrix of every block of the coarse space cs on the fine level fine, as TwoLevelSchwarzPrec passes them to
// CoarseCorrection. Not collective
inline std::vector<const LocalMat<double>*> block_matrices(const FineLevel<double>& fine, const CoarseSpace<double>& cs)
{
  std::vector<const LocalMat<double>*> A_blocks;
  if (cs.blocks().size() == 1 && cs.blocks()[0].covers_all()) A_blocks.push_back(fine.A_full.get());
  else
    for (const auto& A_sub : fine.A_subs) A_blocks.push_back(&A_sub->local());
  return A_blocks;
}

// The coarse matrix P^T A P of the coarse space cs on the fine level fine, from coarse_matrix_rows() as in
// TwoLevelSchwarzPrec: dense, n x n for the n coarse vectors of all ranks, row-major, on all ranks. Collective on the
// communicator of cs
inline std::vector<double> dense_coarse_matrix(const FineLevel<double>& fine, const CoarseSpace<double>& cs)
{
  const auto n = cs.numbering().vector_offsets.back();
  std::vector<double> dense(n * n, 0);
  const auto coarse_rows = detail::coarse_matrix_rows<double>(block_matrices(fine, cs), cs);
  auto row = coarse_rows.first_row;
  for (const auto& row_block : coarse_rows.blocks) {
    const auto& V = *row_block.values;
    const auto view = V.host_view(ddm::read);
    for (Index r = 0; r < V.rows(); ++r, ++row)
      for (Index col = 0; col < V.cols(); ++col) dense[row * n + row_block.cols[col]] = view(r, col);
  }
  MPI_Allreduce(MPI_IN_PLACE, dense.data(), n * n, MPI_DOUBLE, MPI_SUM, cs.overlap()->comm->communication_pattern().communicator());
  return dense;
}

/* How far M is from the dense matrix (n x n, row-major, rows and columns numbered by the global ids of M, e.g. from
 * dense_coarse_matrix()): the largest difference between M x and dense x at our local indices, relative to the largest
 * entry of dense x there (or to 1 if that is smaller), for x_gid = sin(0.7 gid + 0.1). Collective on the communicator
 * of M
 */
inline double apply_error(const Mat<double>& M, const std::vector<double>& dense)
{
  const auto n = static_cast<Index>(std::llround(std::sqrt(static_cast<double>(dense.size()))));
  const auto& roots = M.communication()->roots();
  const auto f = [](Index gid) {
    return std::sin(0.7 * static_cast<double>(gid) + 0.1);
  };
  auto x = M.create_domain_vector();
  auto y = M.create_range_vector();
  {
    auto view = x.host_view(ddm::write);
    for (Index i = 0; i < x.size(); ++i) view[i] = f(roots[i].gid);
  }
  M.apply(x, y);
  double difference = 0;
  double size = 0;
  const auto view = std::as_const(y).host_view(ddm::read);
  for (Index i = 0; i < y.size(); ++i) {
    const auto row = roots[i].gid;
    double expected = 0;
    for (Index col = 0; col < n; ++col) expected += dense[row * n + col] * f(col);
    difference = std::max(difference, std::abs(view[i] - expected));
    size = std::max(size, std::abs(expected));
  }
  return difference / std::max(size, 1.0);
}

// The sum of the element blocks of all ranks, whose dofs are numbers in [0, n): dense, n x n, row-major, on all ranks.
// Collective
inline std::vector<double> dense_sum(const ElementBlocks<double>& elements, Index n)
{
  std::vector<double> dense(n * n, 0);
  for (std::size_t b = 0; b < elements.size(); ++b) {
    const auto dofs = elements.dofs(b);
    const auto values = elements.values(b); // column-major
    const auto m = dofs.size();
    for (std::size_t q = 0; q < m; ++q)
      for (std::size_t p = 0; p < m; ++p) dense[dofs[p] * n + dofs[q]] += values[q * m + p];
  }
  MPI_Allreduce(MPI_IN_PLACE, dense.data(), n * n, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  return dense;
}

/* The next level of the coarse space cs of A, with aggregates of aggregate_size blocks: its matrix (see
 * next_level_matrix(), nullptr on the ranks that host no aggregate), and the coarse elements and the blocks of the
 * aggregates this rank hosts.
 */
struct NextLevel {
  std::shared_ptr<const Mat<double>> M;
  HostedElements<double> hosted;
  std::map<Index, std::vector<Index>> blocks;
};

// Collective on the communicator of cs
inline NextLevel next_level(const Mat<double>& A, const CoarseSpace<double>& cs, Index aggregate_size)
{
  const auto rows = detail::nonzero_rows(cs, detail::neighbour_basis(cs));
  const auto keys = element_keys(A, rows);
  const auto parts = coarse_elements(A, cs, rows, keys);
  const auto aggregates = aggregate_blocks(cs, block_graph(cs, keys), aggregate_size);
  const auto hosts = aggregate_hosts(cs, aggregates);
  NextLevel next{.M = nullptr, .hosted = coarse_elements_on_hosts(cs, keys, parts, aggregates, hosts), .blocks = hosted_blocks(cs, aggregates, hosts)};
  const auto comm = split_hosts(cs.overlap()->comm->communication_pattern().communicator(), hosts);
  next.M = next_level_matrix(Dune::ParameterTree{}, cs.numbering(), next.hosted, next.blocks, hosts, comm.get());
  return next;
}
} // namespace ddm::testing
