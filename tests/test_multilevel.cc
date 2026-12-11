// Tests of the multilevel Schwarz method: the coarse correction with its coarse problem solved on the next level (see
// NextLevelSolve). Run on 1, 2 and 4 ranks.

#include "ddm/coarse_level.hh"
#include "ddm/coarse_space.hh"
#include "ddm/impl/prec/galerkin.hh"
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

  // r_gid = sin(0.3 gid + 0.2) is consistent
  const auto& roots = L.A->communication()->roots();
  auto r = L.A->create_range_vector();
  {
    auto view = r.host_view(ddm::write);
    for (Index i = 0; i < r.size(); ++i) view[i] = std::sin(0.3 * static_cast<double>(roots[i].gid) + 0.2);
  }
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
} // namespace

int main(int argc, char** argv)
{
  Dune::MPIHelper::instance(argc, argv);
  TestSuite t;

  const auto L = laplacian(64);
  for (const std::string name : {"geneo", "msgfem two_sided"})
    for (Index aggregate_size : {1, 4}) t.subTest(test_next_level_solve(L, 4, case_named(name), aggregate_size));
  return t.exit();
}
