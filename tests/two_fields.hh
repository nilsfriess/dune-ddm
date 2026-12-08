#pragma once

// A small distributed matrix with two fields for the unit tests of blocks (extract_block(), BlockTriangularPrec)

#include "ddm/check.hh"
#include "ddm/communication.hh"
#include "ddm/communication_nodes.hh"
#include "ddm/index.hh"
#include "ddm/mat/mat.hh"
#include "ddm/mat/pattern.hh"

#include <array>
#include <cstdint>
#include <dune/common/parametertree.hh>
#include <memory>
#include <mpi.h>
#include <utility>
#include <vector>

namespace ddm::test {
inline int mpi_rank()
{
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  return rank;
}

/** A matrix on the vertices of the unit square with n x n square elements and two dofs per vertex, one of each field.
 *
 *  The rows of elements are split into strips, one per rank, as in test_local_subdomains.cc. A rank holds the vertices
 *  of its elements, numbered row by row; vertex v has the local indices 2v (field 0) and 2v + 1 (field 1). The global
 *  id of a vertex is its number g in the whole grid, its dofs have the global ids 2g and 2g + 1, and their owner is
 *  the lowest rank that holds the vertex. Each element matrix is added with one add_values() call and recorded. The
 *  field 0 rows of the vertices on the left edge are unit rows.
 */
struct TwoFields {
  int n;         ///< elements per direction
  int first_row; ///< the first row of vertices of this rank
  int rows;      ///< the number of rows of vertices of this rank
  std::shared_ptr<Mat<double>> A;

  Index vertices() const
  {
    return static_cast<Index>(rows) * (n + 1);
  }

  // The grid coordinates and the global id of vertex v
  int x(Index v) const
  {
    return static_cast<int>(v % (n + 1));
  }
  int y(Index v) const
  {
    return first_row + static_cast<int>(v / (n + 1));
  }
  std::int64_t gid(Index v) const
  {
    return std::int64_t{y(v)} * (n + 1) + x(v);
  }

  bool is_dirichlet(Index v) const
  {
    return x(v) == 0;
  }
};

// The blocks of the element matrix for the vertices numbered counterclockwise from the lower left one: block(c, d, a, b)
// couples vertex a of field c to vertex b of field d. The block of field 0 is the Q1 Laplacian, the other blocks are not
// symmetric, and the coupling blocks are not transposes of each other
inline double block(int c, int d, int a, int b)
{
  static constexpr std::array<double, 16> laplacian{4, -1, -2, -1, -1, 4, -1, -2, -2, -1, 4, -1, -1, -2, -1, 4};
  if (c == 0 && d == 0) return laplacian[4 * a + b] / 6;
  if (c == 1 && d == 1) return a == b ? 2.0 : 0.5 + 0.1 * a - 0.05 * b;
  if (c == 0) return 0.1 * (a + 1) + 0.01 * b;
  return -0.2 * (b + 1) + 0.03 * a;
}

// Collective
inline TwoFields two_fields(int n)
{
  int size = 1;
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  const int rank = mpi_rank();
  DDM_CHECK(n >= size, "two_fields: need at least one row of elements per rank, got {} rows for {} ranks", n, size);

  // The rows of elements [first, last) of this rank
  const int first = rank * n / size;
  const int last = (rank + 1) * n / size;
  TwoFields P{.n = n, .first_row = first, .rows = last - first + 1, .A = nullptr};
  const Index N = 2 * P.vertices();

  // The first row of vertices is shared with the rank below, which owns it
  std::vector<CommunicationNodes> nodes(N);
  for (Index v = 0; v < P.vertices(); ++v) {
    const int owner = (rank > 0 && P.y(v) == first) ? rank - 1 : rank;
    for (int c = 0; c < 2; ++c) nodes[2 * v + c] = {.rank = owner, .gid = 2 * P.gid(v) + c};
  }
  auto comm = std::make_shared<Communication>(MPI_COMM_WORLD, nodes);

  // The local indices of the dofs of element (ex, ey): dof 2a + c is field c at vertex a (counterclockwise from the
  // lower left one)
  const auto element = [&](int ex, int ey) {
    const Index v = static_cast<Index>(ey - first) * (n + 1) + ex;
    const std::array<Index, 4> vs{v, v + 1, v + n + 2, v + n + 1};
    std::array<Index, 8> dofs{};
    for (int a = 0; a < 4; ++a)
      for (int c = 0; c < 2; ++c) dofs[2 * a + c] = 2 * vs[a] + c;
    return dofs;
  };

  Pattern pattern(N, N, 18);
  for (int ey = first; ey < last; ++ey)
    for (int ex = 0; ex < n; ++ex)
      for (auto i : element(ex, ey))
        for (auto j : element(ex, ey)) pattern.add(i, j);
  pattern.finalize();

  Dune::ParameterTree config;
  config["record_values"] = "true";
  P.A = create_mat<double>(config, pattern, std::move(comm));

  // Column-major, see LocalMat::add_values()
  std::array<double, 64> K{};
  for (int a = 0; a < 4; ++a)
    for (int c = 0; c < 2; ++c)
      for (int b = 0; b < 4; ++b)
        for (int d = 0; d < 2; ++d) K[(2 * b + d) * 8 + 2 * a + c] = block(c, d, a, b);
  for (int ey = first; ey < last; ++ey)
    for (int ex = 0; ex < n; ++ex) {
      const auto dofs = element(ex, ey);
      P.A->add_values(dofs, dofs, K);
    }
  P.A->assemble();

  std::vector<Index> dirichlet;
  for (Index v = 0; v < P.vertices(); ++v)
    if (P.is_dirichlet(v)) dirichlet.push_back(2 * v);
  P.A->zero_rows(dirichlet);

  std::vector<int> fields(N);
  for (Index i = 0; i < N; ++i) fields[i] = static_cast<int>(i % 2);
  P.A->set_fields(std::move(fields));
  return P;
}
} // namespace ddm::test
