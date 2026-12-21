// Tests of several local subdomains per rank (see partition_matrix_with_overlap()) on a small distributed Q1 Laplacian.
// Run on 1, 2 and 4 ranks; with 1 rank there is no communication.

#include "ddm/check.hh"
#include "ddm/coarse_space.hh"
#include "ddm/communication.hh"
#include "ddm/communication_nodes.hh"
#include "ddm/debug/vec_sink.hh"
#include "ddm/impl/prec/coarse_spaces/geneo.hh"
#include "ddm/impl/prec/coarse_spaces/msgfem.hh"
#include "ddm/impl/prec/coarse_spaces/nicolaides.hh"
#include "ddm/impl/prec/coarse_spaces/ring.hh"
#include "ddm/impl/prec/galerkin.hh"
#include "ddm/impl/prec/schwarz.hh"
#include "ddm/impl/prec/two_level_schwarz.hh"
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
#include <string_view>
#include <unordered_map>
#include <utility>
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

// The Laplacian with n x n elements. skew is added to entry (0, 1) of every element matrix and subtracted from entry (1, 0),
// so the matrix is nonsymmetric if it is not zero. Collective
Laplacian laplacian(int n, double skew = 0)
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

  auto K = element_matrix(); // column-major
  K[4] += skew;
  K[1] -= skew;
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
std::unique_ptr<SchwarzPrec<double>> schwarz(std::shared_ptr<const Mat<double>> A, int overlap, int local_subdomains, const std::string& variant = "additive")
{
  Dune::ParameterTree config;
  config["variant"] = variant;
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

/* Checks SchwarzPrec::apply against its definition: z = sum_j R_j^T X_j A_j^{-1} B_j R_j r over the local subdomains j
 * of all ranks. B_j zeroes the defect on the eliminated outermost layer, X_j is the partition of unity D_j for the
 * restricted variant and the identity for the additive one. The local solves use the solvers of the preconditioner, so
 * this checks how apply() restricts, masks, weights and adds up. It applies twice with different defects, starting
 * from a nonzero z, so that leftovers of an earlier apply would show up as well.
 */
TestSuite test_schwarz_apply(const Laplacian& L, int overlap, int local_subdomains, const std::string& variant)
{
  TestSuite t(std::format("schwarz apply, {}, overlap {}, {} local subdomains", variant, overlap, local_subdomains));
  const auto prec = schwarz(L.A, overlap, local_subdomains, variant);
  const auto& A = *L.A;
  const auto& comm = *A.communication();
  const auto& ovlp = *prec->get_overlap();
  const auto& subdomains = prec->get_subdomains();
  const auto& A_full = *prec->get_full_overlapping_mat();
  const auto A_subs = prec->get_overlapping_mats();
  const auto pous = prec->get_pous();
  const auto solvers = prec->get_subdomain_solvers();

  const auto reference = [&](const Vec<double>& r) {
    auto d_full = A_full.create_domain_vector();
    d_full.zero();
    d_full.copy_n_from(r, ovlp.n_original);
    ovlp.comm->broadcast(d_full);
    auto x_full = A_full.create_domain_vector();
    x_full.zero();
    for (std::size_t j = 0; j < subdomains.size(); ++j) {
      const auto& sd = subdomains[j];
      auto d = A_subs[j]->create_range_vector();
      auto x = A_subs[j]->create_domain_vector();
      {
        const auto d_full_view = d_full.host_view(ddm::read);
        auto d_view = d.host_view(ddm::write);
        for (Index k = 0; k < sd.region.size(); ++k) d_view[k] = prec->eliminates_boundary() && sd.layer[k] == overlap ? 0.0 : d_full_view[sd.region.subdomain_index(k)];
      }
      x.zero();
      solvers[j]->solve(d, x);
      {
        const auto x_view = x.host_view(ddm::read);
        const auto pou = pous[j]->host_view(ddm::read);
        auto x_full_view = x_full.host_view(ddm::read_write);
        for (Index k = 0; k < sd.region.size(); ++k) x_full_view[sd.region.subdomain_index(k)] += (variant == "restricted" ? pou[k] : 1.0) * x_view[k];
      }
    }
    ovlp.comm->reduce(x_full);
    auto z = A.create_domain_vector();
    z.copy_n_from(x_full, ovlp.n_original);
    return z;
  };

  auto z = A.create_domain_vector();
  z = 1.0;
  const auto r1 = vertex_vector(L, [](std::int64_t gid) { return std::sin(1.3 * gid); });
  const auto r2 = vertex_vector(L, [](std::int64_t gid) { return std::cos(0.7 * gid); });
  for (const auto* r : {&r1, &r2}) {
    prec->apply(z, *r);
    auto difference = reference(*r);
    difference -= z;
    t.check(comm.norm(difference) <= 1e-12 * comm.norm(z), std::format("rank {}: apply() differs from the sum of the local solves by {}", mpi_rank(), comm.norm(difference)));
  }
  return t;
}

// What the coarse spaces need from prec, as in TwoLevelSchwarzPrec. The subdomain solvers are always set up, which is
// cheap for the small test problems
FineLevel<double> fine_level(SchwarzPrec<double>& prec)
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

const std::vector<CoarseSpaceCase> coarse_space_cases{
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
std::shared_ptr<const CoarseSpace<double>> coarse_space(const CoarseSpaceCase& c, const FineLevel<double>& fine, std::shared_ptr<const Mat<double>> A)
{
  Dune::ParameterTree config;
  config["eigensolver.nev"] = "3";
  for (const auto& [key, value] : c.config) config[key] = value;

  if (c.type == "nicolaides") return nicolaides_coarse_space<double>(fine, *A);
  if (c.type == "geneo") return geneo_coarse_space<double>(config, fine, A);
  if (c.type == "msgfem") return msgfem_coarse_space<double>(config, fine, A);
  return ring_coarse_space<double>(config, fine, A, c.type == "msgfem_ring");
}

// The coarse correction Q = R0^T A0^{-1} R0 for the coarse space cs, set up as in TwoLevelSchwarzPrec. Collective
std::unique_ptr<CoarseCorrection<double>> coarse_correction(const FineLevel<double>& fine, std::shared_ptr<const Mat<double>> A, std::shared_ptr<const CoarseSpace<double>> cs,
                                                            const Dune::ParameterTree& config = {})
{
  // The matrix of every block: the matrix of its local subdomain, or the matrix on the whole overlapping index set for
  // a single block that covers all indices while there are several local subdomains (see single_block())
  std::vector<std::shared_ptr<const Mat<double>>> A_blocks = fine.A_subs;
  if (cs->blocks.size() == 1 && cs->blocks[0].covers_all() && fine.A_subs.size() > 1) A_blocks = {std::make_shared<const Mat<double>>(Dune::ParameterTree{}, fine.A_full->clone(), nullptr)};
  return std::make_unique<CoarseCorrection<double>>(config, std::move(A), A_blocks, std::move(cs));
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

/* Checks the coarse correction Q = R0^T A0^{-1} R0 of the coarse space cs of case c. If A0 = R0 A R0^T, then P = Q A is
 * the A-orthogonal projection onto the coarse space. For x and y that are zero at the Dirichlet vertices (A is symmetric
 * on these vectors):
 * - P (P x) = P x
 * - (P x, A y) = (x, A P y)
 * - Nicolaides: P u0 = u0 for u0 = 1 (0 at the Dirichlet vertices), because u0 is in the coarse space: it is the sum of
 *   all basis vectors, since the partitions of unity add up to 1
 * - with several local subdomains: Q is the same if all basis vectors are put in a single block that covers all indices
 */
TestSuite test_coarse_correction(const FineLevel<double>& fine, const Laplacian& L, const CoarseSpaceCase& c, std::shared_ptr<const CoarseSpace<double>> cs, int overlap, int local_subdomains)
{
  TestSuite t(std::format("coarse correction, {}, overlap {}, {} local subdomains", c.name, overlap, local_subdomains));
  const auto& A = *L.A;
  const auto& comm = *A.communication();
  const auto Q = coarse_correction(fine, L.A, cs);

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

  if (c.type == "nicolaides") {
    const auto u0 = vertex_vector(L, [](std::int64_t) { return 1.0; });
    t.check(norm_of_difference(P(u0), u0) <= 1e-10 * comm.norm(u0), std::format("rank {}: P u0 != u0", mpi_rank()));
  }

  if (local_subdomains > 1) {
    const auto Q_single = coarse_correction(fine, L.A, single_block(*cs));
    const auto r = A_times(x);
    auto z = A.create_domain_vector();
    auto z_single = A.create_domain_vector();
    Q->apply(z, r);
    Q_single->apply(z_single, r);
    t.check(norm_of_difference(z, z_single) <= 1e-10 * comm.norm(z), std::format("rank {}: Q differs from Q with a single block", mpi_rank()));
  }
  return t;
}
/* Checks that the coarse correction passes the basis vectors of the debug rank to the vector sink (save_vectors). This
 * is collective, so all ranks must take part as often as the debug rank has vectors, also if they have fewer or more.
 * Rank 1 has three local subdomains and the others one, so with Nicolaides rank 1 has three basis vectors and the
 * others one. Needs at least two ranks.
 */
TestSuite test_save_vectors(const Laplacian& L)
{
  TestSuite t("save basis vectors");
  const auto prec = schwarz(L.A, 1, mpi_rank() == 1 ? 3 : 1);
  const auto fine = fine_level(*prec);
  const auto cs = nicolaides_coarse_space<double>(fine, *L.A);
  Dune::ParameterTree config;
  config["save_vectors"] = "3";
  for (int debug_rank : {0, 1}) {
    int saved = 0;
    {
      const debug::VecSink<double> sink(debug_rank, [&](std::string_view, const Vec<double>&) { ++saved; });
      coarse_correction(fine, L.A, cs, config);
    }
    const int expected = debug_rank == 1 ? 3 : 1;
    t.check(saved == expected, std::format("rank {}: {} basis vectors of debug rank {} saved, expected {}", mpi_rank(), saved, debug_rank, expected));
  }
  return t;
}

/* Checks that the basis vectors of an MS-GFEM or ring coarse space are A-harmonic inside of their local subdomain. A
 * basis vector of block j is w = D_j v, with v harmonic at the rows of local subdomain j that are not Dirichlet rows:
 * (A_j v)_i = 0. At the rows i where D_j is 1 at i and at all its neighbours, w = v on the whole row, so (A_j w)_i = 0
 * as well. For the ring coarse spaces with extension from_ring, v is only harmonic further inside of the subdomain, but
 * that includes all these rows.
 */
TestSuite test_harmonic(const FineLevel<double>& fine, const Mat<double>& A, const CoarseSpaceCase& c, const CoarseSpace<double>& cs, int overlap, int local_subdomains)
{
  TestSuite t(std::format("harmonic basis, {}, overlap {}, {} local subdomains", c.name, overlap, local_subdomains));
  const auto dirichlet = detail::overlapping_dirichlet_dofs(A, *fine.A_full, *fine.overlap);

  double max_error = 0;  // max |(A_j w)_i| / max |w| over the checked rows i and all basis vectors w
  long long checked = 0; // the number of checked rows
  for (std::size_t j = 0; j < cs.blocks.size(); ++j) {
    const auto& A_j = fine.A_subs[j]->local();
    const auto& W = *cs.blocks[j].vectors;
    auto AW = A_j.create_range_multivector(W.cols());
    A_j.spmm(W, *AW);

    std::vector<bool> is_dirichlet(A_j.rows(), false);
    for (auto k : fine.subdomains[j].region.region_indices(dirichlet)) is_dirichlet[k] = true;
    const auto pou = fine.pous[j]->host_view(ddm::read);
    const auto w = W.host_view(ddm::read);
    const auto aw = AW->host_view(ddm::read);
    for (Index col = 0; col < W.cols(); ++col) {
      double w_max = 0;
      for (Index i = 0; i < W.rows(); ++i) w_max = std::max(w_max, std::abs(w(i, col)));
      if (w_max == 0) continue;
      for (Index i = 0; i < A_j.rows(); ++i) {
        if (is_dirichlet[i] || pou[i] != 1 || std::ranges::any_of(A_j.pattern().row(i), [&](auto k) { return pou[k] != 1; })) continue;
        if (col == 0) ++checked;
        max_error = std::max(max_error, std::abs(aw(i, col)) / w_max);
      }
    }
  }

  MPI_Allreduce(MPI_IN_PLACE, &checked, 1, MPI_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
  t.check(checked > 0, std::format("rank {}: no rows to check", mpi_rank()));
  t.check(max_error < 1e-10, std::format("rank {}: (A_j w)_i is off by up to {} (relative to max |w|)", mpi_rank(), max_error));
  return t;
}

/* The fine variant and the coarse mode of TwoLevelSchwarzPrec default to restricted + deflated for the MS-GFEM coarse
 * spaces and to additive + additive for the others: with the default config, apply() gives the same z as with these
 * values set, and another one than with the other combination. Two local subdomains per rank, so that the harmonic
 * spaces have a boundary on one rank as well. Collective
 */
TestSuite test_two_level_defaults(const Laplacian& L)
{
  TestSuite t("two-level schwarz, defaults of the fine variant and the coarse mode");
  const auto& comm = *L.A->communication();
  const auto r = vertex_vector(L, [](std::int64_t gid) { return std::sin(1.3 * gid); });
  // variant and mode are left out of the config if empty
  const auto apply = [&](const std::string& type, const std::string& variant, const std::string& mode) {
    Dune::ParameterTree config;
    config["coarse_space_type"] = type;
    config["coarse_space.eigensolver.nev"] = "4";
    config["fine.local_subdomains"] = "2";
    if (!variant.empty()) config["fine.variant"] = variant;
    if (!mode.empty()) config["coarse_mode"] = mode;
    TwoLevelSchwarzPrec<double> prec(config, L.A);
    auto z = L.A->create_domain_vector();
    prec.apply(z, r);
    return z;
  };

  const std::vector<std::pair<std::string, bool>> types = {{"msgfem", true}, {"msgfem_ring", true}, {"geneo", false}};
  for (const auto& [type, msgfem] : types) {
    const auto z = apply(type, "", "");
    auto same = msgfem ? apply(type, "restricted", "deflated") : apply(type, "additive", "additive");
    auto other = msgfem ? apply(type, "additive", "additive") : apply(type, "restricted", "deflated");
    same -= z;
    other -= z;
    t.check(comm.norm(same) <= 1e-12 * comm.norm(z), std::format("rank {}: {}: the defaults are not {}", mpi_rank(), type, msgfem ? "restricted + deflated" : "additive + additive"));
    t.check(comm.norm(other) > 1e-6 * comm.norm(z), std::format("rank {}: {}: the other combination gives the same z", mpi_rank(), type));
  }
  return t;
}

/* The GenEO coarse spaces throw if the Neumann matrix is not symmetric, unless a symmetric matrix is attached. Two local
 * subdomains per rank, so that there is a ring on one rank as well. Collective
 */
TestSuite test_geneo_nonsymmetric()
{
  TestSuite t("geneo, nonsymmetric matrix");
  const auto L = laplacian(16, 0.1);
  const auto prec = schwarz(L.A, 1, 2);
  const auto fine = fine_level(*prec);
  const auto throws = [&](const CoarseSpaceCase& c) {
    try {
      coarse_space(c, fine, L.A);
    }
    catch (const Dune::InvalidStateException& e) {
      return std::string_view(e.what()).find("not Hermitian") != std::string_view::npos;
    }
    return false;
  };

  const std::vector<CoarseSpaceCase> cases{{"geneo", "geneo", {}}, {"geneo_ring", "geneo_ring", {{"extension", "from_ring"}}}};
  for (const auto& c : cases) t.check(throws(c), std::format("rank {}: {} accepts a nonsymmetric matrix", mpi_rank(), c.name));
  L.A->attach_symmetric_matrix(laplacian(16).A);
  for (const auto& c : cases) t.check(coarse_space(c, fine, L.A)->size() > 0, std::format("rank {}: {} has no basis vectors", mpi_rank(), c.name));
  return t;
}
} // namespace

int main(int argc, char** argv)
{
  Dune::MPIHelper::instance(argc, argv);
  TestSuite t;
  t.subTest(test_laplacian());

  int size = 1;
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  const auto L = laplacian(16);
  for (int overlap : {1, 2})
    for (int local_subdomains : {1, 3}) {
      const auto prec = schwarz(L.A, overlap, local_subdomains);
      t.subTest(test_partition(*prec, overlap, local_subdomains));
      t.subTest(test_pou(*prec, overlap, local_subdomains));
      t.subTest(test_neumann(*prec, L.A, L.n, overlap, local_subdomains));
      for (const std::string variant : {"additive", "restricted"}) t.subTest(test_schwarz_apply(L, overlap, local_subdomains, variant));

      const auto fine = fine_level(*prec);
      for (const auto& c : coarse_space_cases) {
        // One rank with one local subdomain has no overlap, so there is no boundary for the harmonic functions
        if (c.harmonic() && size == 1 && local_subdomains == 1) continue;

        const auto cs = coarse_space(c, fine, L.A);
        t.subTest(test_coarse_correction(fine, L, c, cs, overlap, local_subdomains));
        if (c.harmonic()) t.subTest(test_harmonic(fine, *L.A, c, *cs, overlap, local_subdomains));
      }
    }
  t.subTest(test_two_level_defaults(L));
  t.subTest(test_geneo_nonsymmetric());
  if (size >= 2) t.subTest(test_save_vectors(L));
  return t.exit();
}
