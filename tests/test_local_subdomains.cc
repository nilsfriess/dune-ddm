// Tests of several local subdomains per rank (see partition_matrix_with_overlap()) on a small distributed Q1 Laplacian.
// Run on 1, 2 and 4 ranks; with 1 rank there is no communication.

#include "ddm/check.hh"
#include "ddm/coarse_space.hh"
#include "ddm/communication.hh"
#include "ddm/communication_nodes.hh"
#include "ddm/impl/prec/coarse_spaces/geneo.hh"
#include "ddm/impl/prec/coarse_spaces/nicolaides.hh"
#include "ddm/impl/prec/galerkin.hh"
#include "ddm/impl/prec/schwarz.hh"
#include "ddm/index.hh"
#include "ddm/mat/mat.hh"
#include "ddm/mat/pattern.hh"
#include "ddm/neumann.hh"
#include "ddm/vec/vec.hh"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <dune/common/parallel/mpihelper.hh>
#include <dune/common/parametertree.hh>
#include <dune/common/test/testsuite.hh>
#include <format>
#include <memory>
#include <mpi.h>
#include <string>
#include <unordered_map>
#include <vector>

namespace {
using namespace ddm;
using Dune::TestSuite;

int mpi_rank()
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
std::array<double, 16> element_matrix()
{
  std::array<double, 16> K{4, -1, -2, -1, -1, 4, -1, -2, -2, -1, 4, -1, -1, -2, -1, 4};
  for (auto& v : K) v /= 6;
  return K;
}

// Collective
Laplacian laplacian(int n)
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

/* Checks laplacian(): every vertex has exactly one owner, and A u is exact for the linear function u = x + 2y:
 * - u at the Dirichlet vertices (unit rows)
 * - zero at the inner vertices. On a vertex that two ranks hold, this needs the sum over both ranks
 * - at the other boundary vertices, the integral of du/dn times the hat function of the vertex over the boundary
 */
TestSuite test_laplacian()
{
  TestSuite t("laplacian");
  const int n = 8;
  const auto L = laplacian(n);
  const auto& A = *L.A;
  const double h = 1.0 / n;

  long long owned = std::ranges::count_if(A.communication()->roots(), [](const auto& node) { return node.rank == mpi_rank(); });
  MPI_Allreduce(MPI_IN_PLACE, &owned, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
  t.check(owned == (n + 1) * (n + 1), std::format("rank {}: the ranks own {} vertices together, expected {}", mpi_rank(), owned, (n + 1) * (n + 1)));

  auto [u, b] = A.create_vectors();
  {
    auto u_view = u.host_view(ddm::write);
    for (Index k = 0; k < A.rows(); ++k) u_view[k] = h * (L.x(k) + 2 * L.y(k));
  }
  A.apply(u, b);

  double max_error = 0;
  const auto b_view = b.host_view(ddm::read);
  for (Index k = 0; k < A.rows(); ++k) {
    const int i = L.x(k);
    const int j = L.y(k);
    double expected = 0;
    if (L.is_dirichlet(k)) expected = 2 * h * j;
    else {
      // The hat function integrates to h over the edges at a boundary vertex, and to h / 2 over each edge at a corner
      const double top_bottom = i == n ? h / 2 : h;
      const double right = (j == 0 || j == n) ? h / 2 : h;
      if (i == n) expected += right;          // du/dn = du/dx = 1
      if (j == n) expected += 2 * top_bottom; // du/dn = du/dy = 2
      if (j == 0) expected -= 2 * top_bottom; // du/dn = -du/dy = -2
    }
    max_error = std::max(max_error, std::abs(b_view[k] - expected));
  }
  t.check(max_error < 1e-12, std::format("rank {}: A u for u = x + 2y is off by up to {}", mpi_rank(), max_error));
  return t;
}

// The one-level Schwarz preconditioner for A with the given overlap and number of local subdomains per rank. The
// subdomain matrices are not factorised. Collective
std::unique_ptr<SchwarzPrec<double>> schwarz(std::shared_ptr<const Mat<double>> A, int overlap, int local_subdomains)
{
  Dune::ParameterTree config;
  config["overlap"] = std::to_string(overlap);
  config["local_subdomains"] = std::to_string(local_subdomains);
  return std::make_unique<SchwarzPrec<double>>(config, std::move(A), true);
}

/* Checks the local subdomains (see partition_matrix_with_overlap()):
 * - the cores (layer 0) only contain original indices, and together they contain all of them
 * - minimal overlap: for every matrix entry (i, j) between two original indices, i and j are in a common core
 * - the layers are the distances from the core in the graph of the overlapping matrix: an index in layer l >= 1 has a
 *   neighbour in layer l - 1, and all neighbours of an index in layer l < overlap are in the subdomain, in a layer
 *   <= l + 1. This only uses the rows of the inner layers, the rows of the outermost layer can be incomplete
 * - with one local subdomain, it is the whole overlapping index set with the layers of the overlap
 */
TestSuite test_partition(const SchwarzPrec<double>& prec, int overlap, int local_subdomains)
{
  TestSuite t(std::format("partition, overlap {}, {} local subdomains", overlap, local_subdomains));
  const auto& ovlp = *prec.get_overlap();
  const auto& subdomains = prec.get_subdomains();
  const auto& pattern = prec.get_full_overlapping_mat()->pattern();
  const auto n_ovlp = std::ssize(ovlp.layer);

  t.require(std::ssize(subdomains) == local_subdomains, std::format("rank {}: {} local subdomains, expected {}", mpi_rank(), subdomains.size(), local_subdomains));
  if (local_subdomains == 1)
    t.check(subdomains[0].region.is_subdomain() && subdomains[0].layer == ovlp.layer, std::format("rank {}: one local subdomain is not the whole overlapping index set", mpi_rank()));

  std::vector<std::vector<bool>> in_core(subdomains.size(), std::vector<bool>(n_ovlp, false)); // in_core[j][i]: index i is in the core of subdomain j
  bool layers_ok = true;
  for (std::size_t j = 0; j < subdomains.size(); ++j) {
    // The layer of every overlapping index in subdomain j, -1 outside of it
    std::vector<int> layer(n_ovlp, -1);
    const auto& region = subdomains[j].region;
    for (Index k = 0; k < region.size(); ++k) layer[region.subdomain_index(k)] = subdomains[j].layer[k];

    std::vector<bool> has_neighbour_below(n_ovlp, false);
    for (Index i = 0; i < n_ovlp; ++i) {
      if (layer[i] == 0) in_core[j][i] = true;
      if (layer[i] < 0 || layer[i] >= overlap) continue;
      for (auto c : pattern.row(i)) {
        if (layer[c] < 0 || layer[c] > layer[i] + 1) layers_ok = false;
        if (layer[c] == layer[i] + 1) has_neighbour_below[c] = true;
      }
    }
    for (Index i = 0; i < n_ovlp; ++i)
      if (layer[i] >= 1 && !has_neighbour_below[i]) layers_ok = false;
  }
  t.check(layers_ok, std::format("rank {}: the layers are not the distances from the core", mpi_rank()));

  bool cores_ok = true;
  for (Index i = 0; i < n_ovlp; ++i)
    if (std::ranges::any_of(in_core, [&](const auto& core) { return core[i]; }) != (i < ovlp.n_original)) cores_ok = false;
  t.check(cores_ok, std::format("rank {}: the cores are not the original indices", mpi_rank()));

  bool minimal_overlap = true;
  for (Index i = 0; i < ovlp.n_original; ++i)
    for (auto c : pattern.row(i))
      if (static_cast<Index>(c) < ovlp.n_original && std::ranges::none_of(in_core, [&](const auto& core) { return core[i] && core[c]; })) minimal_overlap = false;
  t.check(minimal_overlap, std::format("rank {}: two neighbouring original indices are not in a common core", mpi_rank()));
  return t;
}

/* Checks the partitions of unity: they are >= 0, zero on the outermost layer of their subdomain, and their sum over the
 * local subdomains of all ranks is 1 at every index
 */
TestSuite test_pou(const SchwarzPrec<double>& prec, int overlap, int local_subdomains)
{
  TestSuite t(std::format("partition of unity, overlap {}, {} local subdomains", overlap, local_subdomains));
  const auto& subdomains = prec.get_subdomains();
  const auto pous = prec.get_pous();
  t.require(pous.size() == subdomains.size(), std::format("rank {}: {} partitions of unity for {} local subdomains", mpi_rank(), pous.size(), subdomains.size()));

  auto sum = prec.get_full_overlapping_mat()->create_domain_vector();
  sum.zero();
  bool values_ok = true;
  for (std::size_t j = 0; j < subdomains.size(); ++j) {
    sum.multivec().add_rows(pous[j]->multivec(), subdomains[j].region.indices());
    const auto pou = pous[j]->host_view(ddm::read);
    for (Index k = 0; k < pous[j]->size(); ++k)
      if (pou[k] < 0 || (subdomains[j].layer[k] == overlap && pou[k] != 0)) values_ok = false;
  }
  t.check(values_ok, std::format("rank {}: a partition of unity is negative, or not zero on the outermost layer", mpi_rank()));

  prec.get_overlap()->comm->reduce(sum);
  double max_error = 0;
  const auto sum_view = sum.host_view(ddm::read);
  for (Index i = 0; i < sum.size(); ++i) max_error = std::max(max_error, std::abs(sum_view[i] - 1));
  t.check(max_error < 1e-14, std::format("rank {}: the sum of the partitions of unity is off by up to {}", mpi_rank(), max_error));
  return t;
}

/* Checks the Neumann matrices of the local subdomains (see NeumannAssembler): each must be the sum of the element
 * matrices of all elements of the grid that have all four vertices in the subdomain, including the elements of other
 * ranks. A is the matrix of laplacian(n). The global ids of the overlapping index set give the grid position of each
 * index.
 */
TestSuite test_neumann(const SchwarzPrec<double>& prec, std::shared_ptr<const Mat<double>> A, int n, int overlap, int local_subdomains)
{
  TestSuite t(std::format("Neumann matrices, overlap {}, {} local subdomains", overlap, local_subdomains));
  const auto ovlp = prec.get_overlap();
  const NeumannAssembler<double> na(std::move(A), ovlp);
  const auto K = element_matrix();

  // Global id -> index in the overlapping index set
  std::unordered_map<std::int64_t, Index> index_of_gid;
  const auto& roots = ovlp->comm->roots();
  for (Index i = 0; i < std::ssize(roots); ++i) index_of_gid[roots[i].gid] = i;

  double max_error = 0;
  for (const auto& sd : prec.get_subdomains()) {
    const auto& region = sd.region;
    const auto m = region.size();

    // The expected matrix as a dense m x m matrix (row-major): all elements with all four vertices in the region
    std::vector<double> difference(static_cast<std::size_t>(m) * m, 0);
    for (int ey = 0; ey < n; ++ey)
      for (int ex = 0; ex < n; ++ex) {
        // The vertices in the same order as in laplacian()
        const std::int64_t g = std::int64_t{ey} * (n + 1) + ex;
        const std::array<std::int64_t, 4> gids{g, g + 1, g + n + 2, g + n + 1};
        std::array<Index, 4> dofs{-1, -1, -1, -1}; // the region indices of the vertices, -1 if not in the region
        for (int a = 0; a < 4; ++a)
          if (const auto it = index_of_gid.find(gids[a]); it != index_of_gid.end()) dofs[a] = region.region_index(it->second);
        if (std::ranges::any_of(dofs, [](Index d) { return d < 0; })) continue;
        for (int a = 0; a < 4; ++a)
          for (int b = 0; b < 4; ++b) difference[dofs[a] * m + dofs[b]] -= K[a * 4 + b];
      }

    const auto csr = na.matrix(Dune::ParameterTree{}, region)->host_csr();
    for (Index r = 0; r < m; ++r)
      for (auto p = csr.row_ptr[r]; p < csr.row_ptr[r + 1]; ++p) difference[r * m + csr.cols[p]] += csr.values[p];
    for (auto d : difference) max_error = std::max(max_error, std::abs(d));
  }
  t.check(max_error < 1e-14, std::format("rank {}: a Neumann matrix is off by up to {}", mpi_rank(), max_error));
  return t;
}

// A vector for the matrix of laplacian(): f(global id) at every vertex, except 0 at the Dirichlet vertices. All ranks
// that hold a vertex get the same value
template <class F>
Vec<double> vertex_vector(const Laplacian& L, F&& f)
{
  auto v = L.A->create_domain_vector();
  const auto& roots = L.A->communication()->roots();
  {
    auto view = v.host_view(ddm::write);
    for (Index k = 0; k < v.size(); ++k)
      if (L.is_dirichlet(k)) view[k] = 0;
      else view[k] = f(roots[k].gid);
  }
  return v;
}

// What the coarse spaces need from prec, as in TwoLevelSchwarzPrec (without the subdomain solvers)
FineLevel<double> fine_level(const SchwarzPrec<double>& prec)
{
  return {.overlap = prec.get_overlap(), .subdomains = prec.get_subdomains(), .pous = prec.get_pous(), .A_full = prec.get_full_overlapping_mat(), .A_subs = prec.get_overlapping_mats(), .solvers = {}};
}

// The coarse correction Q = R0^T A0^{-1} R0 for the coarse space cs, set up as in TwoLevelSchwarzPrec. Collective
std::unique_ptr<CoarseCorrection<double>> coarse_correction(const SchwarzPrec<double>& prec, std::shared_ptr<const CoarseSpace<double>> cs)
{
  // The matrix of every block: the matrix on the whole overlapping index set for a single block that covers all
  // indices, otherwise the matrix of the block's local subdomain
  std::vector<const LocalMat<double>*> A_blocks;
  if (cs->blocks.size() == 1 && cs->blocks[0].covers_all()) A_blocks.push_back(prec.get_full_overlapping_mat().get());
  else
    for (const auto& A_sub : prec.get_overlapping_mats()) A_blocks.push_back(&A_sub->local());
  return std::make_unique<CoarseCorrection<double>>(Dune::ParameterTree{}, prec.mat(), A_blocks, std::move(cs));
}

// The basis vectors of cs (which has several blocks) in a single block that covers the whole overlapping index set
std::shared_ptr<const CoarseSpace<double>> single_block(const CoarseSpace<double>& cs)
{
  DDM_CHECK(!cs.blocks[0].covers_all(), "single_block: the coarse space already is a single block");
  std::shared_ptr<MultiVec<double>> V = cs.blocks[0].vectors->create_multivector(static_cast<Index>(cs.overlap->layer.size()), cs.size());
  V->zero();
  Index first_col = 0;
  for (const auto& block : cs.blocks) {
    V->unpack_rows(*block.vectors, block.indices, first_col);
    first_col += block.vectors->cols();
  }
  return std::make_shared<const CoarseSpace<double>>(cs.overlap, std::move(V));
}

/* Checks the coarse correction Q = R0^T A0^{-1} R0 of a Nicolaides or GenEO coarse space for the local subdomains of
 * prec. If A0 = R0 A R0^T, then P = Q A is the A-orthogonal projection onto the coarse space. For x and y that are zero
 * at the Dirichlet vertices (A is symmetric on these vectors):
 * - P (P x) = P x
 * - (P x, A y) = (x, A P y)
 * - Nicolaides: P u0 = u0 for u0 = 1 (0 at the Dirichlet vertices), because u0 is in the coarse space: it is the sum of
 *   all basis vectors, since the partitions of unity add up to 1
 * - with several local subdomains: Q is the same if all basis vectors are put in a single block that covers all indices
 */
TestSuite test_coarse_correction(const SchwarzPrec<double>& prec, const Laplacian& L, const std::string& type, int overlap, int local_subdomains)
{
  TestSuite t(std::format("coarse correction, {}, overlap {}, {} local subdomains", type, overlap, local_subdomains));
  const auto& A = *L.A;
  const auto& comm = *A.communication();
  const auto fine = fine_level(prec);

  std::shared_ptr<const CoarseSpace<double>> cs;
  if (type == "nicolaides") cs = nicolaides_coarse_space<double>(fine, A);
  else {
    Dune::ParameterTree config;
    config["eigensolver.nev"] = "3";
    cs = geneo_coarse_space<double>(config, fine, L.A);
  }
  const auto Q = coarse_correction(prec, cs);

  const auto A_times = [&](const Vec<double>& v) {
    auto w = A.create_range_vector();
    A.apply(v, w);
    return w;
  };
  const auto P = [&](const Vec<double>& v) {
    auto w = A.create_domain_vector();
    Q->apply(w, A_times(v));
    return w;
  };
  const auto norm_of_difference = [&](Vec<double> v, const Vec<double>& w) {
    v -= w;
    return comm.norm(v);
  };
  const auto dot = [&](const Vec<double>& v, const Vec<double>& w) {
    double result = 0;
    comm.dot(v, w, result);
    return result;
  };

  const auto x = vertex_vector(L, [](std::int64_t gid) { return std::sin(1.3 * gid); });
  const auto y = vertex_vector(L, [](std::int64_t gid) { return std::cos(0.7 * gid); });
  const auto Px = P(x);
  const auto Ay = A_times(y);
  t.check(norm_of_difference(P(Px), Px) <= 1e-10 * comm.norm(Px), std::format("rank {}: P (P x) != P x", mpi_rank()));
  t.check(std::abs(dot(Px, Ay) - dot(x, A_times(P(y)))) <= 1e-10 * comm.norm(Px) * comm.norm(Ay), std::format("rank {}: (P x, A y) != (x, A P y)", mpi_rank()));

  if (type == "nicolaides") {
    const auto u0 = vertex_vector(L, [](std::int64_t) { return 1.0; });
    t.check(norm_of_difference(P(u0), u0) <= 1e-10 * comm.norm(u0), std::format("rank {}: P u0 != u0", mpi_rank()));
  }

  if (local_subdomains > 1) {
    const auto Q_single = coarse_correction(prec, single_block(*cs));
    const auto r = A_times(x);
    auto z = A.create_domain_vector();
    auto z_single = A.create_domain_vector();
    Q->apply(z, r);
    Q_single->apply(z_single, r);
    t.check(norm_of_difference(z, z_single) <= 1e-10 * comm.norm(z), std::format("rank {}: Q differs from Q with a single block", mpi_rank()));
  }
  return t;
}
} // namespace

int main(int argc, char** argv)
{
  Dune::MPIHelper::instance(argc, argv);
  TestSuite t;
  t.subTest(test_laplacian());

  const auto L = laplacian(16);
  for (int overlap : {1, 2})
    for (int local_subdomains : {1, 3}) {
      const auto prec = schwarz(L.A, overlap, local_subdomains);
      t.subTest(test_partition(*prec, overlap, local_subdomains));
      t.subTest(test_pou(*prec, overlap, local_subdomains));
      t.subTest(test_neumann(*prec, L.A, L.n, overlap, local_subdomains));
      for (const std::string type : {"nicolaides", "geneo"}) t.subTest(test_coarse_correction(*prec, L, type, overlap, local_subdomains));
    }
  return t.exit();
}
