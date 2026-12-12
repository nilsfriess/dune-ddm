// Tests of the multilevel Schwarz method: the coarse correction with its coarse problem solved on the next level (see
// NextLevelSolve), the config of the levels, and the multilevel preconditioner (see MultilevelSchwarzPrec): equal to
// the two-level one with two levels, and GMRES converges with it. Run on 1, 2 and 4 ranks.

#include "ddm/coarse_level.hh"
#include "ddm/coarse_space.hh"
#include "ddm/impl/prec/galerkin.hh"
#include "ddm/impl/prec/multilevel.hh"
#include "ddm/impl/prec/two_level_schwarz.hh"
#include "ddm/index.hh"
#include "ddm/mat/mat.hh"
#include "ddm/prec/prec.hh"
#include "ddm/solver/solver.hh"
#include "ddm/vec/vec.hh"
#include "laplacian.hh"

#include <algorithm>
#include <cmath>
#include <dune/common/parallel/mpihelper.hh>
#include <dune/common/parametertree.hh>
#include <dune/common/test/testsuite.hh>
#include <dune/istl/solvercategory.hh>
#include <format>
#include <memory>
#include <mpi.h>
#include <string>
#include <utility>
#include <vector>

using namespace ddm;
using namespace ddm::testing;
using Dune::TestSuite;

namespace {
const CoarseSpaceCase& case_named(const std::string& name)
{
  return *std::ranges::find(coarse_space_cases, name, &CoarseSpaceCase::name);
}

// The consistent vector r_gid = sin(0.3 gid + 0.2) of A
Vec<double> smooth_vector(const Mat<double>& A)
{
  const auto& roots = A.communication()->roots();
  auto r = A.create_range_vector();
  auto view = r.host_view(ddm::write);
  for (Index i = 0; i < r.size(); ++i) view[i] = std::sin(0.3 * static_cast<double>(roots[i].gid) + 0.2);
  return r;
}

/* Solves with the matrix A: GMRES with the one-level Schwarz method to a reduction of 1e-13. Remembers whether every
 * solve converged
 */
class ExactSolve final : public Prec<double> {
public:
  // Collective on the communicator of A
  explicit ExactSolve(std::shared_ptr<const Mat<double>> A)
      : Prec<double>(A)
  {
    Dune::ParameterTree prec_config;
    prec_config["type"] = "schwarz";
    prec_config["variant"] = "restricted";
    Dune::ParameterTree solver_config;
    solver_config["type"] = "gmres";
    solver_config["reduction"] = "1e-13";
    solver_config["restart"] = "100";
    solver_config["maxit"] = "1000";
    solver_ = create_solver<double>(solver_config, A, create_prec<double>(prec_config, A));
  }

  Dune::SolverCategory::Category category() const override
  {
    return this->mat()->category();
  }

  bool converged() const
  {
    return converged_;
  }

private:
  void do_apply(Vec<double>& z, const Vec<double>& r) override
  {
    z.zero();
    solver_->solve(r, z);
    converged_ = converged_ && solver_->last_result().converged;
  }

  void do_update() override {}
  void do_info() const override {}

  std::shared_ptr<Solver<double>> solver_;
  bool converged_ = true;
};

/* The coarse correction of case c on the Laplacian L with local_subdomains local subdomains per rank and the coarse
 * problem solved exactly on the next level, with aggregates of aggregate_size blocks, is the one with the direct solve
 * on rank 0. Collective
 */
TestSuite test_next_level_solve(const Laplacian& L, int local_subdomains, const CoarseSpaceCase& c, Index aggregate_size)
{
  TestSuite t(std::format("coarse correction through the next level, {}, {} local subdomains, aggregate size {}", c.name, local_subdomains, aggregate_size));
  const auto prec = schwarz(L.A, 2, local_subdomains);
  const auto fine = fine_level(*prec);
  const std::shared_ptr<const CoarseSpace<double>> cs = coarse_space(c, fine, L.A, 4);
  CoarseCorrection<double> direct(Dune::ParameterTree{}, L.A, block_matrices(fine, *cs), cs);

  const auto next = next_level(*L.A, *cs, aggregate_size);
  std::shared_ptr<ExactSolve> exact;
  if (next.M) exact = std::make_shared<ExactSolve>(next.M);
  CoarseCorrection<double> through_next(Dune::ParameterTree{}, L.A, cs, std::make_unique<NextLevelSolve<double>>(*cs, next.M, exact));

  const auto r = smooth_vector(*L.A);
  auto z_direct = L.A->create_domain_vector();
  auto z_next = L.A->create_domain_vector();
  direct.apply(z_direct, r);
  through_next.apply(z_next, r);

  double difference = 0;
  double size = 0;
  {
    const auto a = std::as_const(z_direct).host_view(ddm::read);
    const auto b = std::as_const(z_next).host_view(ddm::read);
    for (Index i = 0; i < z_direct.size(); ++i) {
      difference = std::max(difference, std::abs(a[i] - b[i]));
      size = std::max(size, std::abs(a[i]));
    }
  }
  MPI_Allreduce(MPI_IN_PLACE, &difference, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  MPI_Allreduce(MPI_IN_PLACE, &size, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  t.check(size > 0, "the coarse correction is zero");
  t.check(difference <= 1e-9 * size, std::format("rank {}: the coarse correction through the next level differs from the direct one by {}, its entries are up to {}", mpi_rank(), difference, size));
  if (exact) t.check(exact->converged(), std::format("rank {}: GMRES on the next level did not converge", mpi_rank()));
  return t;
}

/* The config of every level (see MultilevelSchwarzPrec::level_config()): the defaults, overridden by the config of all
 * levels, overridden by the one of the level. Not collective
 */
TestSuite test_level_config()
{
  TestSuite t("level config");
  using Multilevel = MultilevelSchwarzPrec<double>;
  Dune::ParameterTree config;
  config["type"] = "multilevel";
  config["levels"] = "4";
  config["max_coarse_size"] = "100";
  config["coarse_space_type"] = "geneo";
  config["coarse_space.eigensolver.nev"] = "5";
  config["level1.coarse_space.eigensolver.nev"] = "7";
  config["level2.overlap"] = "3";
  config["level2.coarse_mode"] = "additive";

  const auto level0 = Multilevel::level_config(config, 0);
  t.check(!level0.hasKey("type") && !level0.hasKey("levels") && !level0.hasKey("max_coarse_size") && !level0.hasSub("level1") && !level0.hasSub("level2"),
          "level 0: type, levels, max_coarse_size or the subtrees of the levels were copied");
  t.check(level0.get("coarse_mode", "") == "deflated" && level0.get("fine.variant", "") == "restricted", "level 0: the defaults of all levels are missing");
  t.check(!level0.hasKey("overlap") && !level0.hasKey("pou.type") && !level0.hasKey("aggregate_size"), "level 0 has the defaults of the coarse levels");
  t.check(level0.get("coarse_space_type", "") == "geneo" && level0.get("coarse_space.eigensolver.nev", "") == "5", "level 0: the config of all levels is missing");

  const auto level1 = Multilevel::level_config(config, 1);
  t.check(level1.get("coarse_space.eigensolver.nev", "") == "7", "level 1: the config of level 1 does not override the one of all levels");
  t.check(level1.get("overlap", "") == "2" && level1.get("pou.type", "") == "boolean" && level1.get("aggregate_size", "") == "16", "level 1: the defaults of the coarse levels are missing");
  t.check(level1.get("coarse_mode", "") == "deflated", "level 1: the config of level 2 was used");

  const auto level2 = Multilevel::level_config(config, 2);
  t.check(level2.get("overlap", "") == "3" && level2.get("coarse_mode", "") == "additive", "level 2: the config of level 2 does not override the defaults");
  t.check(level2.get("coarse_space.eigensolver.nev", "") == "5", "level 2: the config of level 1 was used");

  // The config of all levels overrides the defaults, also with fine.overlap and fine.pou.type, which the overlap and
  // the partition of unity of the two-level method would override
  Dune::ParameterTree all;
  all["fine.overlap"] = "1";
  all["fine.pou.type"] = "distance";
  all["coarse_mode"] = "additive";
  all["fine.variant"] = "additive";
  all["aggregate_size"] = "8";
  const auto coarse = Multilevel::level_config(all, 1);
  t.check(!coarse.hasKey("overlap") && !coarse.hasKey("pou.type"), "the defaults overlap and pou.type override fine.overlap and fine.pou.type");
  t.check(coarse.get("coarse_mode", "") == "additive" && coarse.get("fine.variant", "") == "additive" && coarse.get("aggregate_size", "") == "8",
          "the defaults override the config of all levels");
  return t;
}

// The multilevel preconditioner of config (without its type) for A, created through the registry. Collective
std::shared_ptr<MultilevelSchwarzPrec<double>> multilevel(const Dune::ParameterTree& config, std::shared_ptr<const Mat<double>> A)
{
  auto with_type = config;
  with_type["type"] = "multilevel";
  return std::dynamic_pointer_cast<MultilevelSchwarzPrec<double>>(create_prec<double>(with_type, std::move(A)));
}

/* The multilevel method with config, which builds only two levels, is the two-level method with the same config and
 * the defaults of the multilevel method on level 0 (deflated, restricted). Collective
 */
TestSuite test_equals_two_level(const Laplacian& L, const Dune::ParameterTree& config, const std::string& name)
{
  TestSuite t(std::format("equal to the two-level method, {}", name));
  const auto ml = multilevel(config, L.A);
  t.require(ml != nullptr, "the registry does not create a MultilevelSchwarzPrec for the type multilevel");
  t.check(ml->levels() == 2, std::format("{} levels instead of 2", ml->levels()));

  auto two_level_config = config;
  two_level_config["coarse_mode"] = "deflated";
  two_level_config["fine.variant"] = "restricted";
  TwoLevelSchwarzPrec<double> two_level(two_level_config, L.A);

  const auto r = smooth_vector(*L.A);
  auto z_ml = L.A->create_domain_vector();
  auto z_two_level = L.A->create_domain_vector();
  ml->apply(z_ml, r);
  two_level.apply(z_two_level, r);
  double difference = 0;
  double size = 0;
  {
    const auto a = std::as_const(z_two_level).host_view(ddm::read);
    const auto b = std::as_const(z_ml).host_view(ddm::read);
    for (Index i = 0; i < r.size(); ++i) {
      difference = std::max(difference, std::abs(a[i] - b[i]));
      size = std::max(size, std::abs(a[i]));
    }
  }
  t.check(difference <= 1e-12 * size, std::format("rank {}: the multilevel method differs from the two-level method by {}, its entries are up to {}", mpi_rank(), difference, size));
  return t;
}

/* GMRES with the multilevel method with config converges for A in at most max_iterations iterations, and the method
 * builds `levels` levels. Collective
 */
TestSuite test_converges(const Laplacian& L, const Dune::ParameterTree& config, int levels, int max_iterations, const std::string& name)
{
  TestSuite t(std::format("GMRES converges, {}", name));
  const auto ml = multilevel(config, L.A);
  t.require(ml != nullptr, "the registry does not create a MultilevelSchwarzPrec for the type multilevel");
  t.check(ml->levels() == levels, std::format("{} levels instead of {}", ml->levels(), levels));

  Dune::ParameterTree solver_config;
  solver_config["type"] = "gmres";
  solver_config["reduction"] = "1e-8";
  solver_config["maxit"] = "200";
  const auto solver = create_solver<double>(solver_config, L.A, ml);
  const auto b = smooth_vector(*L.A);
  auto x = L.A->create_domain_vector();
  x.zero();
  solver->solve(b, x);
  const auto& result = solver->last_result();
  t.check(result.converged && result.iterations <= max_iterations,
          std::format("GMRES: converged {}, reduction {} after {} iterations, at most {} expected", result.converged, result.reduction, result.iterations, max_iterations));
  return t;
}
} // namespace

int main(int argc, char** argv)
{
  Dune::MPIHelper::instance(argc, argv);
  TestSuite t;
  t.subTest(test_level_config());

  const auto L = laplacian(64);
  for (const std::string name : {"geneo", "msgfem two_sided"})
    for (Index aggregate_size : {1, 4}) t.subTest(test_next_level_solve(L, 4, case_named(name), aggregate_size));

  Dune::ParameterTree config;
  config["overlap"] = "2";
  config["fine.local_subdomains"] = "4";
  config["coarse_space_type"] = "geneo";
  config["coarse_space.eigensolver.nev"] = "4";
  // Without levels, level 1 with at most 16 x 4 unknowns is smaller than the default max_coarse_size
  t.subTest(test_equals_two_level(L, config, "levels not set, level 1 below the default max_coarse_size"));
  config["levels"] = "2";
  t.subTest(test_equals_two_level(L, config, "levels 2"));
  config["levels"] = "3";
  config["aggregate_size"] = "1000";
  t.subTest(test_equals_two_level(L, config, "a single aggregate on level 1"));

  // 64 subdomains on all numbers of ranks, aggregates of 4 subdomains: 16 subdomains on level 1, 4 on level 2. With
  // overlap 2, one of the subdomains of level 2 would cover all of it, so there are only 3 levels. The two-level method
  // needs 15 or 16 iterations
  const auto L2 = laplacian(128);
  for (const std::string name : {"geneo", "msgfem two_sided"}) {
    const auto& c = case_named(name);
    Dune::ParameterTree base;
    base["fine.local_subdomains"] = std::to_string(64 / mpi_size());
    base["coarse_space_type"] = c.type;
    base["coarse_space.eigensolver.nev"] = "4";
    for (const auto& [key, value] : c.config) base["coarse_space." + key] = value;
    base["aggregate_size"] = "4";
    for (int levels : {2, 3, 4}) {
      auto ml = base;
      ml["levels"] = std::to_string(levels);
      t.subTest(test_converges(L2, ml, std::min(levels, 3), 20, std::format("{}, levels {}", c.name, levels)));
    }
    base["level2.overlap"] = "1";
    auto ml = base;
    ml["levels"] = "4";
    t.subTest(test_converges(L2, ml, 4, 20, std::format("{}, levels 4, overlap 1 on level 2", c.name)));

    // Without levels, the first level with at most max_coarse_size unknowns is solved directly: level 1 has 64 x 4 = 256
    // unknowns, level 2 16 x 4 = 64, level 3 4 x 4 = 16. With overlap 1 on level 2, there are 4 levels without it
    for (const auto& [max_coarse_size, levels] : {std::pair{256, 2}, {255, 3}, {64, 3}, {63, 4}}) {
      ml = base;
      ml["max_coarse_size"] = std::to_string(max_coarse_size);
      t.subTest(test_converges(L2, ml, levels, 20, std::format("{}, levels not set, max_coarse_size {}, overlap 1 on level 2", c.name, max_coarse_size)));
    }
    // levels still limits the number of levels
    ml = base;
    ml["levels"] = "3";
    ml["max_coarse_size"] = "63";
    t.subTest(test_converges(L2, ml, 3, 20, std::format("{}, levels 3, max_coarse_size 63, overlap 1 on level 2", c.name)));
  }

  // An indefinite problem, -Laplace - 50 (Dirichlet on the left edge, between the 5th and 6th eigenvalue 42 and 62 of
  // -Laplace), with the energy matrix -Laplace + 50 as its symmetric part: the two-sided MS-GFEM eigenproblems need it
  // on every level. 17, 17 and 20 iterations; without the symmetric part on the coarse levels, the eigensolver of
  // level 2 fails
  Laplacian H = L2;
  H.A = shifted_laplacian(L2, -50);
  H.A->attach_symmetric_matrix(shifted_laplacian(L2, 50));
  Dune::ParameterTree helmholtz;
  helmholtz["fine.local_subdomains"] = std::to_string(64 / mpi_size());
  helmholtz["coarse_space_type"] = "msgfem";
  helmholtz["coarse_space.method"] = "two_sided";
  helmholtz["coarse_space.eigensolver.nev"] = "4";
  helmholtz["aggregate_size"] = "4";
  helmholtz["level2.overlap"] = "1";
  for (int levels : {2, 3, 4}) {
    helmholtz["levels"] = std::to_string(levels);
    t.subTest(test_converges(H, helmholtz, levels, 25, std::format("-Laplace - 50 with its energy matrix, msgfem two_sided, levels {}", levels)));
  }
  return t.exit();
}
