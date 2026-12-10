// Tests of the Schwarz method on the next level of the multilevel methods, with one aggregate per host (one local
// subdomain per rank on the fine level): the Neumann matrices of its subdomains, its coarse spaces and the level after
// it, and a two-level Schwarz preconditioner for its matrix. Run on 1, 2 and 4 ranks.

#include "ddm/aggregation.hh"
#include "ddm/coarse_elements.hh"
#include "ddm/coarse_level.hh"
#include "ddm/coarse_space.hh"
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
#include <string>
#include <utility>
#include <vector>

using namespace ddm;
using namespace ddm::testing;
using Dune::TestSuite;

namespace {
/* The matrix of the next level of the coarse space cs of A, with aggregates of aggregate_size blocks (see
 * next_level_matrix()): on the hosts, nullptr on the other ranks. Collective on the communicator of cs
 */
std::shared_ptr<Mat<double>> next_level(const Mat<double>& A, const CoarseSpace<double>& cs, Index aggregate_size)
{
  const auto rows = detail::nonzero_rows(cs, detail::neighbour_basis(cs));
  const auto keys = element_keys(A, rows);
  const auto parts = coarse_elements(A, cs, rows, keys);
  const auto aggregates = aggregate_blocks(cs, block_graph(cs, keys), aggregate_size);
  const auto hosts = aggregate_hosts(cs, aggregates);
  const auto hosted = coarse_elements_on_hosts(cs, keys, parts, aggregates, hosts);
  const auto next = split_hosts(cs.overlap()->comm->communication_pattern().communicator(), hosts);
  return next_level_matrix(Dune::ParameterTree{}, cs.numbering(), hosted, hosted_blocks(cs, aggregates, hosts), hosts, next.get());
}

/* True if the overlapping subdomain ovlp of one of the ranks covers all indices of the matrix M of the next level. It
 * then has no boundary for the harmonic functions of MS-GFEM, as on the fine level with one rank and one local
 * subdomain. Collective on the communicator of M
 */
bool some_subdomain_covers_all(const Mat<double>& M, const Overlap& ovlp)
{
  MPI_Comm comm = M.communication()->communication_pattern().communicator();
  const int rank = M.communication()->rank();
  Index n = std::ranges::count_if(M.communication()->roots(), [&](const auto& node) { return node.rank == rank; });
  MPI_Allreduce(MPI_IN_PLACE, &n, 1, Dune::MPITraits<Index>::getType(), MPI_SUM, comm);
  int covers = std::ssize(ovlp.layer) == n ? 1 : 0;
  MPI_Allreduce(MPI_IN_PLACE, &covers, 1, MPI_INT, MPI_LOR, comm);
  return covers != 0;
}

/* The Neumann matrix of our overlapping subdomain on the next level (see NeumannAssembler) is the sum of the coarse
 * elements of all hosts with all their vectors in it. prec is a Schwarz method for the matrix M of the next level.
 * Collective on the communicator of M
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

  // Their sum over the elements with all vectors in our overlapping subdomain, numbered by it
  const auto ovlp = prec.get_overlap();
  const auto& ovlp_roots = ovlp->comm->roots();
  const auto n = std::ssize(ovlp_roots);
  std::map<Index, Index> local_of; // global number -> index in the overlapping subdomain
  for (Index i = 0; i < n; ++i) local_of[ovlp_roots[i].gid] = i;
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

  const NeumannAssembler<double> neumann(M, ovlp);
  const auto csr = neumann.matrix(Dune::ParameterTree{}, Region::whole_subdomain(*ovlp))->host_csr();
  double difference = 0;
  double size = 0;
  std::vector<double> actual(n * n, 0);
  for (Index r = 0; r < n; ++r)
    for (auto k = csr.row_ptr[r]; k < csr.row_ptr[r + 1]; ++k) actual[r * n + csr.cols[k]] += csr.values[k];
  for (std::size_t k = 0; k < actual.size(); ++k) {
    difference = std::max(difference, std::abs(actual[k] - expected[k]));
    size = std::max(size, std::abs(expected[k]));
  }
  t.check(difference <= 1e-12 * std::max(size, 1.0),
          std::format("rank {}: the Neumann matrix differs from the sum of the coarse elements in the subdomain by up to {}, its entries are up to {}", rank, difference, size));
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
  const auto M2 = next_level(*M, *cs, aggregate_size);
  if (M2) {
    const auto error = apply_error(*M2, dense);
    t.check(error <= 1e-12, std::format("rank {}: the matrix of the level after the next one differs from P_1^T M P_1 by {} relative to the result", M->communication()->rank(), error));
  }
  return t;
}

/* GMRES with the two-level Schwarz method of case c (restricted, deflated) converges for the matrix M of the next
 * level. Collective on the communicator of M
 */
TestSuite test_two_level(const std::shared_ptr<const Mat<double>>& M, int overlap, const std::string& pou, const CoarseSpaceCase& c, const std::string& name)
{
  TestSuite t(std::format("two-level Schwarz, {} on the next level, {}", c.name, name));
  Dune::ParameterTree prec_config;
  prec_config["type"] = "tlschwarz";
  prec_config["overlap"] = std::to_string(overlap);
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
  const auto solver = create_solver<double>(solver_config, M, create_prec<double>(prec_config, M));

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
} // namespace

int main(int argc, char** argv)
{
  Dune::MPIHelper::instance(argc, argv);
  TestSuite t;

  const auto L = laplacian(32);
  const auto case_named = [](const std::string& name) {
    return *std::ranges::find(coarse_space_cases, name, &CoarseSpaceCase::name);
  };
  const std::vector<std::string> cases{"geneo", "msgfem two_sided"};
  for (int overlap : {1, 2}) {
    const auto prec = schwarz(L.A, overlap, 1);
    const auto fine = fine_level(*prec);
    for (const auto& name : cases) {
      const auto c = case_named(name);
      // One rank with one local subdomain has no overlap, so there is no boundary for the harmonic functions
      if (c.harmonic() && mpi_size() == 1) continue;
      const auto cs = coarse_space(c, fine, L.A, 8);
      for (Index aggregate_size : {1, 2, 16}) {
        const std::shared_ptr<const Mat<double>> M = next_level(*L.A, *cs, aggregate_size);
        if (!M) continue; // everything below is collective on the hosts
        for (int next_overlap : {1, 2})
          for (const std::string pou : {"distance", "boolean"}) {
            const auto level =
                std::format("{} with overlap {} and aggregate size {} on the fine level, next level: overlap {}, {} partition of unity", c.name, overlap, aggregate_size, next_overlap, pou);
            const auto next_prec = schwarz(M, next_overlap, 1, pou);
            const bool no_boundary = some_subdomain_covers_all(*M, *next_prec->get_overlap());
            t.subTest(test_neumann(M, *next_prec, level));
            for (const auto& next_name : cases) {
              const auto next_c = case_named(next_name);
              if (next_c.harmonic() && no_boundary) continue;
              t.subTest(test_level_after(M, *next_prec, next_c, aggregate_size, level));
              t.subTest(test_two_level(M, next_overlap, pou, next_c, level));
            }
          }
      }
    }
  }
  return t.exit();
}
