// Tests of the Schwarz method on the next level of the multilevel methods: its subdomain layout (one local subdomain
// per aggregate a host hosts), the Neumann matrices of its local subdomains, its coarse spaces and the level after it,
// and a two-level Schwarz preconditioner for its matrix. With one local subdomain per rank on the fine level, every
// host hosts one aggregate, with several, a host can host several. Run on 1, 2 and 4 ranks.

#include "ddm/aggregation.hh"
#include "ddm/coarse_elements.hh"
#include "ddm/coarse_level.hh"
#include "ddm/coarse_space.hh"
#include "ddm/impl/prec/schwarz.hh"
#include "ddm/impl/prec/two_level_schwarz.hh"
#include "ddm/index.hh"
#include "ddm/mat/mat.hh"
#include "ddm/neumann.hh"
#include "ddm/overlap.hh"
#include "ddm/prec/prec.hh"
#include "ddm/region.hh"
#include "ddm/solver/solver.hh"
#include "ddm/unique_comm.hh"
#include "laplacian.hh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <dune/common/parallel/mpihelper.hh>
#include <dune/common/parallel/mpitraits.hh>
#include <dune/common/parametertree.hh>
#include <dune/common/test/testsuite.hh>
#include <format>
#include <map>
#include <memory>
#include <mpi.h>
#include <set>
#include <span>
#include <string>
#include <utility>
#include <vector>

using namespace ddm;
using namespace ddm::testing;
using Dune::TestSuite;

namespace {
const std::vector<std::string> next_level_cases{"geneo", "msgfem two_sided"};

const CoarseSpaceCase& case_named(const std::string& name)
{
  return *std::ranges::find(coarse_space_cases, name, &CoarseSpaceCase::name);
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
NextLevel next_level(const Mat<double>& A, const CoarseSpace<double>& cs, Index aggregate_size)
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

/* True if one of the local subdomains of the ranks covers all indices of the matrix M of the next level. It then has
 * no boundary for the harmonic functions of MS-GFEM, as on the fine level with one rank and one local subdomain.
 * Collective on the communicator of M
 */
bool some_subdomain_covers_all(const Mat<double>& M, std::span<const LocalSubdomain> subdomains)
{
  MPI_Comm comm = M.communication()->communication_pattern().communicator();
  const int rank = M.communication()->rank();
  Index n = std::ranges::count_if(M.communication()->roots(), [&](const auto& node) { return node.rank == rank; });
  MPI_Allreduce(MPI_IN_PLACE, &n, 1, Dune::MPITraits<Index>::getType(), MPI_SUM, comm);
  int covers = std::ranges::any_of(subdomains, [&](const auto& sd) { return sd.region.size() == n; }) ? 1 : 0;
  MPI_Allreduce(MPI_IN_PLACE, &covers, 1, MPI_INT, MPI_LOR, comm);
  return covers != 0;
}

/* The layout of the next level (see next_level_layout()):
 * - one local subdomain per aggregate this rank hosts (blocks: aggregate -> its blocks), whose own indices are the
 *   vectors of the blocks of the aggregate,
 * - every local subdomain consists of whole blocks, with the same layer for all vectors of a block,
 * - with one aggregate on this rank, the overlapping index set and the local subdomain are those of computed, the
 *   Schwarz method that builds them itself with one local subdomain (see partition_matrix_with_overlap()).
 * Not collective
 */
TestSuite test_layout(const SubdomainLayout& layout, const SchwarzPrec<double>& computed, const BlockNumbering& numbering, const std::map<Index, std::vector<Index>>& blocks, const std::string& name)
{
  TestSuite t(std::format("layout, {}", name));
  const auto& ovlp = *layout.overlap;
  const auto& roots = ovlp.comm->roots();
  const int rank = ovlp.comm->rank();
  t.require(layout.subdomains.size() == blocks.size(), std::format("rank {}: {} local subdomains for {} aggregates", rank, layout.subdomains.size(), blocks.size()));

  auto aggregate = blocks.begin();
  for (std::size_t j = 0; j < layout.subdomains.size(); ++j, ++aggregate) {
    const auto& sd = layout.subdomains[j];
    std::vector<Index> own;
    std::map<Index, std::pair<Index, std::set<int>>> in_subdomain; // block -> the number of its vectors and their layers
    for (Index k = 0; k < sd.region.size(); ++k) {
      const auto gid = roots[sd.region.subdomain_index(k)].gid;
      if (sd.own[k]) own.push_back(gid);
      auto& [count, layers] = in_subdomain[numbering.block_of_vector(gid)];
      ++count;
      layers.insert(sd.layer[k]);
    }
    std::ranges::sort(own);
    std::vector<Index> expected;
    for (auto b : aggregate->second)
      for (Index v = 0; v < numbering.n_vectors(b); ++v) expected.push_back(numbering.first_vector(b) + v);
    t.check(own == expected, std::format("rank {}: the own indices of local subdomain {} are not the vectors of the blocks of aggregate {}", rank, j, aggregate->first));
    const auto broken = std::ranges::count_if(in_subdomain, [&](const auto& entry) { return entry.second.first != numbering.n_vectors(entry.first) || entry.second.second.size() != 1; });
    t.check(broken == 0, std::format("rank {}: {} blocks are only partly in local subdomain {} or in several of its layers", rank, broken, j));
  }

  if (blocks.size() == 1) {
    const auto& expected_ovlp = *computed.get_overlap();
    const auto& expected_sd = computed.get_subdomains()[0];
    const auto same_node = [](const auto& a, const auto& b) {
      return a.rank == b.rank && a.gid == b.gid;
    };
    const bool same_overlap = ovlp.layer == expected_ovlp.layer && std::ranges::equal(roots, expected_ovlp.comm->roots(), same_node);
    const auto& sd = layout.subdomains[0];
    const bool same_subdomain = std::ranges::equal(sd.region.indices(), expected_sd.region.indices()) && sd.layer == expected_sd.layer && sd.own == expected_sd.own;
    t.check(same_overlap && same_subdomain, std::format("rank {}: with one aggregate, the layout differs from the one SchwarzPrec builds (overlap {}, local subdomain {})", rank,
                                                        same_overlap ? "same" : "different", same_subdomain ? "same" : "different"));
  }
  return t;
}

/* The Neumann matrix of every local subdomain of prec (see NeumannAssembler), a Schwarz method for the matrix M of the
 * next level, is the sum of the coarse elements of all hosts with all their vectors in it. Collective on the
 * communicator of M
 */
TestSuite test_neumann(const std::shared_ptr<const Mat<double>>& M, const SchwarzPrec<double>& prec, const std::string& name)
{
  TestSuite t(std::format("Neumann matrix, {}", name));
  MPI_Comm comm = M->communication()->communication_pattern().communicator();
  const int rank = M->communication()->rank();

  // The coarse elements of all hosts: their sizes, their vectors (global numbers) and their values
  const auto& roots = M->communication()->roots();
  const auto& elements = *M->element_blocks();
  std::vector<Index> sizes;
  std::vector<Index> gids;
  std::vector<double> values;
  for (std::size_t e = 0; e < elements.size(); ++e) {
    sizes.push_back(std::ssize(elements.dofs(e)));
    for (auto d : elements.dofs(e)) gids.push_back(roots[d].gid);
    values.insert(values.end(), elements.values(e).begin(), elements.values(e).end());
  }
  const auto all_sizes = all_gather(sizes, comm);
  const auto all_gids = all_gather(gids, comm);
  const auto all_values = all_gather(values, comm);

  const auto ovlp = prec.get_overlap();
  const auto& ovlp_roots = ovlp->comm->roots();
  const NeumannAssembler<double> neumann(M, ovlp);
  for (std::size_t j = 0; j < prec.get_subdomains().size(); ++j) {
    // The sum of the elements with all vectors in the local subdomain, numbered by it
    const auto& region = prec.get_subdomains()[j].region;
    const auto n = region.size();
    std::map<Index, Index> local_of; // global number -> index in the local subdomain
    for (Index k = 0; k < n; ++k) local_of[ovlp_roots[region.subdomain_index(k)].gid] = k;
    std::vector<double> expected(n * n, 0);
    std::size_t g = 0;
    std::size_t v = 0;
    std::vector<Index> local;
    for (auto m : all_sizes) {
      local.clear();
      for (Index k = 0; k < m; ++k)
        if (const auto it = local_of.find(all_gids[g + k]); it != local_of.end()) local.push_back(it->second);
      if (std::ssize(local) == m)
        for (Index q = 0; q < m; ++q)
          for (Index p = 0; p < m; ++p) expected[local[p] * n + local[q]] += all_values[v + q * m + p]; // column-major
      g += m;
      v += m * m;
    }

    const auto csr = neumann.matrix(Dune::ParameterTree{}, region)->host_csr();
    std::vector<double> actual(n * n, 0);
    for (Index r = 0; r < n; ++r)
      for (auto k = csr.row_ptr[r]; k < csr.row_ptr[r + 1]; ++k) actual[r * n + csr.cols[k]] += csr.values[k];
    double difference = 0;
    double size = 0;
    for (std::size_t k = 0; k < actual.size(); ++k) {
      difference = std::max(difference, std::abs(actual[k] - expected[k]));
      size = std::max(size, std::abs(expected[k]));
    }
    t.check(difference <= 1e-12 * std::max(size, 1.0),
            std::format("rank {}: the Neumann matrix of local subdomain {} differs from the sum of the coarse elements in it by up to {}, its entries are up to {}", rank, j, difference, size));
  }
  return t;
}

/* The coarse space of case c on the next level, with prec the Schwarz method for its matrix M, and the level after it,
 * with aggregates of aggregate_size blocks: the matrix of the level after it applies P_1^T M P_1. Collective on the
 * communicator of M
 */
TestSuite test_level_after(const std::shared_ptr<const Mat<double>>& M, SchwarzPrec<double>& prec, const CoarseSpaceCase& c, Index aggregate_size, const std::string& name)
{
  TestSuite t(std::format("level after the next one, {} on the next level, aggregate size {}, {}", c.name, aggregate_size, name));
  const auto fine = fine_level(prec);
  const auto cs = coarse_space(c, fine, M);
  const auto dense = dense_coarse_matrix(fine, *cs);
  const auto M2 = next_level(*M, *cs, aggregate_size).M;
  if (M2) {
    const auto error = apply_error(*M2, dense);
    t.check(error <= 1e-12, std::format("rank {}: the matrix of the level after the next one differs from P_1^T M P_1 by {} relative to the result", M->communication()->rank(), error));
  }
  return t;
}

/* GMRES with the two-level Schwarz method of case c (restricted, deflated) with the given layout converges for the
 * matrix M of the next level. Collective on the communicator of M
 */
TestSuite test_two_level(const std::shared_ptr<const Mat<double>>& M, const SubdomainLayout& layout, const std::string& pou, const CoarseSpaceCase& c, const std::string& name)
{
  TestSuite t(std::format("two-level Schwarz, {} on the next level, {}", c.name, name));
  Dune::ParameterTree prec_config;
  prec_config["pou.type"] = pou;
  prec_config["fine.variant"] = "restricted";
  prec_config["coarse_mode"] = "deflated";
  prec_config["coarse_space_type"] = c.type;
  prec_config["coarse_space.eigensolver.nev"] = "3";
  for (const auto& [key, value] : c.config) prec_config["coarse_space." + key] = value;
  Dune::ParameterTree solver_config;
  solver_config["type"] = "gmres";
  solver_config["reduction"] = "1e-8";
  solver_config["maxit"] = "200";
  const auto solver = create_solver<double>(solver_config, M, std::make_shared<TwoLevelSchwarzPrec<double>>(prec_config, M, layout));

  auto b = M->create_range_vector();
  auto x = M->create_domain_vector();
  {
    auto view = b.host_view(ddm::write);
    for (Index i = 0; i < b.size(); ++i) view[i] = 1;
  }
  x.zero();
  solver->solve(b, x);
  const auto& result = solver->last_result();
  t.check(result.converged, std::format("rank {}: GMRES did not converge, reduction {} after {} iterations", M->communication()->rank(), result.reduction, result.iterations));
  return t;
}
/* The tests of the next level next of a coarse space with the given numbering, with aggregates of aggregate_size blocks
 * on the next level too, for the overlaps 1 and 2 and both partitions of unity on the next level. Collective on the
 * hosts
 */
void test_next_level(TestSuite& t, const NextLevel& next, const BlockNumbering& numbering, Index aggregate_size, const std::string& name)
{
  for (int overlap : {1, 2})
    for (const std::string pou : {"distance", "boolean"}) {
      const auto level = std::format("{}, next level: overlap {}, {} partition of unity", name, overlap, pou);
      const auto layout = next_level_layout(*next.M, overlap, numbering, next.hosted, next.blocks);
      t.subTest(test_layout(layout, *schwarz(next.M, overlap, 1, pou), numbering, next.blocks, level));

      Dune::ParameterTree config;
      config["pou.type"] = pou;
      SchwarzPrec<double> prec(config, next.M, layout, true);
      const bool no_boundary = some_subdomain_covers_all(*next.M, prec.get_subdomains());
      t.subTest(test_neumann(next.M, prec, level));
      for (const auto& case_name : next_level_cases) {
        const auto& c = case_named(case_name);
        if (c.harmonic() && no_boundary) continue;
        t.subTest(test_level_after(next.M, prec, c, aggregate_size, level));
        t.subTest(test_two_level(next.M, layout, pou, c, level));
      }
    }
}
} // namespace

int main(int argc, char** argv)
{
  Dune::MPIHelper::instance(argc, argv);
  TestSuite t;

  // One local subdomain per rank on the fine level: every host hosts one aggregate
  const auto L = laplacian(32);
  for (int overlap : {1, 2}) {
    const auto prec = schwarz(L.A, overlap, 1);
    const auto fine = fine_level(*prec);
    for (const auto& name : next_level_cases) {
      const auto& c = case_named(name);
      // One rank with one local subdomain has no overlap, so there is no boundary for the harmonic functions
      if (c.harmonic() && mpi_size() == 1) continue;
      const auto cs = coarse_space(c, fine, L.A, 8);
      for (Index aggregate_size : {1, 2, 16}) {
        const auto next = next_level(*L.A, *cs, aggregate_size);
        if (next.M)
          test_next_level(t, next, cs->numbering(), aggregate_size,
                          std::format("{} with overlap {}, one local subdomain and aggregate size {}", c.name, overlap, aggregate_size)); // collective on the hosts
      }
    }
  }

  // Several local subdomains per rank: a host can host several aggregates
  const auto L2 = laplacian(64);
  const int local_subdomains = 16;
  const auto prec = schwarz(L2.A, 2, local_subdomains);
  const auto fine = fine_level(*prec);
  const auto cs = coarse_space(case_named("geneo"), fine, L2.A, 8);
  for (Index aggregate_size : {1, 4}) {
    const auto next = next_level(*L2.A, *cs, aggregate_size);
    if (next.M) test_next_level(t, next, cs->numbering(), aggregate_size, std::format("geneo with overlap 2, {} local subdomains and aggregate size {}", local_subdomains, aggregate_size));
  }
  return t.exit();
}
