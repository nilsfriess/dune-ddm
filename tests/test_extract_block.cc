// Tests of Communication::subcommunication() and extract_block() on a small distributed matrix with two fields. Run on 1, 2 and 4 ranks; with 1 rank there is
// no communication.

#include "ddm/check.hh"
#include "ddm/communication.hh"
#include "ddm/communication_nodes.hh"
#include "ddm/index.hh"
#include "ddm/mat/block.hh"
#include "ddm/mat/mat.hh"
#include "ddm/mat/pattern.hh"
#include "ddm/neumann.hh"
#include "ddm/overlap.hh"
#include "ddm/region.hh"
#include "ddm/vec/vec.hh"
#include "two_fields.hh"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <dune/common/exceptions.hh>
#include <dune/common/parallel/mpihelper.hh>
#include <dune/common/parametertree.hh>
#include <dune/common/test/testsuite.hh>
#include <format>
#include <memory>
#include <mpi.h>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace {
using namespace ddm;
using ddm::test::mpi_rank;
using ddm::test::TwoFields;
using Dune::TestSuite;

/* Checks the Communication of the dofs of field 0:
 * - it has their owners and global ids, and every vertex has exactly one owner
 * - on more than one rank, leaving out the vertices that rank 0 shares with rank 1 on rank 0 only throws on all ranks
 */
TestSuite test_subcommunication(const TwoFields& P)
{
  TestSuite t("subcommunication");
  const auto& comm = *P.A->communication();
  const auto indices = field_indices(*P.A, 0);
  const auto sub = comm.subcommunication(indices);

  bool same_roots = sub.roots().size() == indices.size();
  for (std::size_t k = 0; same_roots && k < indices.size(); ++k) {
    const auto& node = sub.roots()[k];
    const auto& expected = comm.roots()[static_cast<std::size_t>(indices[k])];
    same_roots = node.rank == expected.rank && node.gid == expected.gid;
  }
  t.check(same_roots, std::format("rank {}: the owners or global ids differ from the ones of the indices", mpi_rank()));
  const auto vertices = static_cast<std::size_t>((P.n + 1) * (P.n + 1));
  t.check(sub.count_owners() == vertices, std::format("rank {}: the ranks own {} indices together, expected {}", mpi_rank(), sub.count_owners(), vertices));

  if (comm.size() > 1) {
    auto partial = indices;
    const int last_row = P.first_row + P.rows - 1;
    if (mpi_rank() == 0) std::erase_if(partial, [&](Index i) { return P.y(i / 2) == last_row; });
    bool threw = false;
    try {
      [[maybe_unused]] const auto inconsistent = comm.subcommunication(partial);
    }
    catch (const Dune::InvalidStateException& e) {
      threw = std::string_view(e.what()).find("on some of their ranks only") != std::string_view::npos;
    }
    t.check(threw, std::format("rank {}: an index left out on one of its ranks only does not throw the consistency error", mpi_rank()));
  }
  return t;
}

/* Checks the block of one field:
 * - B u equals the rows of the field of A (u, 0) (or A (0, u) for field 1), with u = sin(1 + global id of the vertex)
 * - its zeroed rows are the ones of the Dirichlet vertices for field 0, and there are none for field 1
 */
TestSuite test_block(const TwoFields& P, int field)
{
  TestSuite t(std::format("block of field {}", field));
  const auto B = extract_block(*P.A, field_indices(*P.A, field));
  t.require(B->rows() == P.vertices(), std::format("rank {}: the block has {} rows, expected {}", mpi_rank(), B->rows(), P.vertices()));

  auto [x, z] = P.A->create_vectors();
  auto [u, y] = B->create_vectors();
  {
    auto x_view = x.host_view(ddm::write);
    auto u_view = u.host_view(ddm::write);
    for (Index v = 0; v < P.vertices(); ++v) {
      u_view[v] = std::sin(1.0 + static_cast<double>(P.gid(v)));
      x_view[2 * v + field] = u_view[v];
      x_view[2 * v + 1 - field] = 0;
    }
  }
  P.A->apply(x, z);
  B->apply(u, y);

  double max_error = 0;
  {
    const auto y_view = y.host_view(ddm::read);
    const auto z_view = z.host_view(ddm::read);
    for (Index v = 0; v < P.vertices(); ++v) max_error = std::max(max_error, std::abs(y_view[v] - z_view[2 * v + field]));
  }
  t.check(max_error < 1e-14, std::format("rank {}: B u differs from the rows of A x by up to {}", mpi_rank(), max_error));

  std::vector<Index> expected;
  if (field == 0)
    for (Index v = 0; v < P.vertices(); ++v)
      if (P.is_dirichlet(v)) expected.push_back(v);
  auto zeroed = B->zeroed_rows();
  std::ranges::sort(zeroed);
  t.check(zeroed == expected, std::format("rank {}: the block has {} zeroed rows, expected {}", mpi_rank(), zeroed.size(), expected.size()));
  return t;
}

/* Checks the element blocks of the block of one field: the Neumann matrix on its overlapping subdomain with one layer
 * is the sum of the field's diagonal blocks of the element matrix over all elements with all four vertices in it
 */
TestSuite test_neumann(const TwoFields& P, int field)
{
  TestSuite t(std::format("Neumann matrix of the block of field {}", field));
  const auto B = extract_block(*P.A, field_indices(*P.A, field));
  const auto ovlp = std::make_shared<const Overlap>(extend_overlap(*B->communication(), B->local().pattern(), 1));
  const NeumannAssembler<double> na(B, ovlp);
  const auto region = Region::whole_subdomain(*ovlp);
  const auto m = region.size();

  // Global id of a vertex -> index in the overlapping index set
  std::unordered_map<std::int64_t, Index> index_of_vertex;
  const auto& roots = ovlp->comm->roots();
  for (Index i = 0; i < std::ssize(roots); ++i) index_of_vertex[roots[i].gid / 2] = i;

  // The expected matrix minus the Neumann matrix, as a dense m x m matrix (row-major)
  std::vector<double> difference(static_cast<std::size_t>(m) * m, 0);
  const int n = P.n;
  for (int ey = 0; ey < n; ++ey)
    for (int ex = 0; ex < n; ++ex) {
      // The vertices in the same order as in two_fields()
      const std::int64_t g = std::int64_t{ey} * (n + 1) + ex;
      const std::array<std::int64_t, 4> gids{g, g + 1, g + n + 2, g + n + 1};
      std::array<Index, 4> dofs{-1, -1, -1, -1}; // the indices of the vertices in the overlapping index set, -1 if not in it
      for (int a = 0; a < 4; ++a)
        if (const auto it = index_of_vertex.find(gids[a]); it != index_of_vertex.end()) dofs[a] = it->second;
      if (std::ranges::any_of(dofs, [](Index d) { return d < 0; })) continue;
      for (int a = 0; a < 4; ++a)
        for (int b = 0; b < 4; ++b) difference[dofs[a] * m + dofs[b]] += ddm::test::block(field, field, a, b);
    }

  const auto csr = na.matrix(Dune::ParameterTree{}, region)->host_csr();
  for (Index r = 0; r < m; ++r)
    for (auto p = csr.row_ptr[r]; p < csr.row_ptr[r + 1]; ++p) difference[r * m + csr.cols[p]] -= csr.values[p];
  double max_error = 0;
  for (auto d : difference) max_error = std::max(max_error, std::abs(d));
  t.check(max_error < 1e-14, std::format("rank {}: the Neumann matrix is off by up to {}", mpi_rank(), max_error));
  return t;
}
} // namespace

int main(int argc, char** argv)
{
  Dune::MPIHelper::instance(argc, argv);
  TestSuite t;
  const auto P = ddm::test::two_fields(8);
  t.subTest(test_subcommunication(P));
  for (int field : {0, 1}) {
    t.subTest(test_block(P, field));
    t.subTest(test_neumann(P, field));
  }
  return t.exit();
}
