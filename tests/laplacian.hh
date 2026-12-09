#pragma once

// A small distributed Q1 Laplacian with recorded element matrices, and the one-level Schwarz preconditioners and
// coarse spaces on it, for the tests (see test_local_subdomains.cc and test_coarse_elements.cc). Run on 1, 2 and 4
// ranks; with 1 rank there is no communication.

#include "ddm/check.hh"
#include "ddm/coarse_space.hh"
#include "ddm/communication.hh"
#include "ddm/communication_nodes.hh"
#include "ddm/impl/prec/coarse_spaces/common.hh"
#include "ddm/impl/prec/coarse_spaces/geneo.hh"
#include "ddm/impl/prec/coarse_spaces/msgfem.hh"
#include "ddm/impl/prec/coarse_spaces/nicolaides.hh"
#include "ddm/impl/prec/coarse_spaces/ring.hh"
#include "ddm/impl/prec/schwarz.hh"
#include "ddm/index.hh"
#include "ddm/mat/mat.hh"
#include "ddm/mat/pattern.hh"

#include <array>
#include <cstdint>
#include <dune/common/parametertree.hh>
#include <memory>
#include <mpi.h>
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
  auto comm = std::make_shared<Communication>(MPI_COMM_WORLD, nodes);

  // The local indices of the vertices of element (ex, ey), counterclockwise from the lower left one
  const auto element = [&](int ex, int ey) {
    const Index k = static_cast<Index>(ey - first) * (n + 1) + ex;
    return std::array<Index, 4>{k, k + 1, k + n + 2, k + n + 1};
  };

  Pattern pattern(N, N, 9);
  for (int ey = first; ey < last; ++ey)
    for (int ex = 0; ex < n; ++ex)
      for (auto i : element(ex, ey))
        for (auto j : element(ex, ey)) pattern.add(i, j);
  pattern.finalize();

  Dune::ParameterTree config;
  config["record_values"] = "true";
  L.A = create_mat<double>(config, pattern, std::move(comm));

  const auto K = element_matrix();
  for (int ey = first; ey < last; ++ey)
    for (int ex = 0; ex < n; ++ex) {
      const auto dofs = element(ex, ey);
      L.A->add_values(dofs, dofs, K);
    }
  L.A->assemble();

  std::vector<Index> dirichlet;
  for (Index k = 0; k < N; ++k)
    if (L.is_dirichlet(k)) dirichlet.push_back(k);
  L.A->zero_rows(dirichlet);
  return L;
}

// The one-level Schwarz preconditioner for A with the given overlap and number of local subdomains per rank. The
// subdomain matrices are not factorised. Collective
inline std::unique_ptr<SchwarzPrec<double>> schwarz(std::shared_ptr<const Mat<double>> A, int overlap, int local_subdomains)
{
  Dune::ParameterTree config;
  config["overlap"] = std::to_string(overlap);
  config["local_subdomains"] = std::to_string(local_subdomains);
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
// eigensolver.nev = 3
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

// The coarse space of c for the fine level fine of the matrix A, built as in TwoLevelSchwarzPrec. Collective
inline std::shared_ptr<const CoarseSpace<double>> coarse_space(const CoarseSpaceCase& c, const FineLevel<double>& fine, std::shared_ptr<const Mat<double>> A)
{
  Dune::ParameterTree config;
  config["eigensolver.nev"] = "3";
  for (const auto& [key, value] : c.config) config[key] = value;

  if (c.type == "nicolaides") return nicolaides_coarse_space<double>(fine, *A);
  if (c.type == "geneo") return geneo_coarse_space<double>(config, fine, A);
  if (c.type == "msgfem") return msgfem_coarse_space<double>(config, fine, A);
  return ring_coarse_space<double>(config, fine, A, c.type == "msgfem_ring");
}
} // namespace ddm::testing
