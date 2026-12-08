// Tests of BlockTriangularPrec on the matrix of two_fields.hh. Run on 1, 2 and 4 ranks: the solvers of the diagonal
// blocks are exact (LU) on one rank and GMRES with a small tolerance on all numbers of ranks.

#include "ddm/index.hh"
#include "ddm/mat/block.hh"
#include "ddm/mat/mat.hh"
#include "ddm/prec/prec.hh"
#include "ddm/vec/vec.hh"
#include "two_fields.hh"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <dune/common/parallel/mpihelper.hh>
#include <dune/common/parametertree.hh>
#include <dune/common/test/testsuite.hh>
#include <format>
#include <memory>
#include <mpi.h>
#include <string>
#include <vector>

namespace {
using namespace ddm;
using ddm::test::mpi_rank;
using ddm::test::TwoFields;
using Dune::TestSuite;

// The largest |x[indices[k]] - y[k]| over all ranks. Collective
double max_difference(const Vec<double>& x, const std::vector<Index>& indices, const Vec<double>& y)
{
  const auto x_view = x.host_view(ddm::read);
  const auto y_view = y.host_view(ddm::read);
  double result = 0;
  for (std::size_t k = 0; k < indices.size(); ++k) result = std::max(result, std::abs(x_view[indices[k]] - y_view[k]));
  MPI_Allreduce(MPI_IN_PLACE, &result, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  return result;
}

/* Checks z = P^{-1} r for one variant through the equations z has to satisfy, with A_ff the diagonal blocks and
 * (A z)_f the rows of field f of A z:
 * - lower:    A_00 z_0 = r_0, (A z)_1 = r_1
 * - upper:    (A z)_0 = r_0,  A_11 z_1 = r_1
 * - diagonal: A_00 z_0 = r_0, A_11 z_1 = r_1
 */
TestSuite test_variant(const TwoFields& P, const std::string& variant, const std::string& solvers, double tolerance)
{
  TestSuite t(std::format("variant {}, {} solvers", variant, solvers));
  Dune::ParameterTree config;
  config["type"] = "block_triangular";
  config["variant"] = variant;
  for (const std::string f : {"field0_", "field1_"}) {
    if (solvers == "exact") continue; // the default
    config[f + "solver.type"] = "gmres";
    config[f + "solver.reduction"] = "1e-13";
    config[f + "solver.restart"] = "200";
    config[f + "prec.type"] = "none";
  }
  const auto prec = create_prec<double>(config, P.A);

  auto [z, r] = P.A->create_vectors();
  {
    auto r_view = r.host_view(ddm::write);
    for (Index i = 0; i < P.A->rows(); ++i) r_view[i] = std::sin(1.3 + static_cast<double>(P.A->communication()->roots()[i].gid));
  }
  prec->apply(z, r);

  auto Az = P.A->create_range_vector();
  P.A->apply(z, Az);

  std::array<double, 2> errors{};
  for (int f : {0, 1}) {
    const auto indices = field_indices(*P.A, f);
    const bool full_rows = (variant == "lower" && f == 1) || (variant == "upper" && f == 0);
    if (full_rows) {
      // (A z)_f - r_f
      auto r_f = Vec<double>(r);
      r_f -= Az;
      auto zero = create_vec<double>(Dune::ParameterTree{}, static_cast<Index>(indices.size()));
      zero = 0.0;
      errors[f] = max_difference(r_f, indices, zero);
    }
    else {
      // A_ff z_f - r_f
      const auto A_ff = extract_block(*P.A, indices);
      auto [z_f, A_z_f] = A_ff->create_vectors();
      gather(z, indices, z_f);
      A_ff->apply(z_f, A_z_f);
      errors[f] = max_difference(r, indices, A_z_f);
    }
    t.check(errors[f] < tolerance, std::format("rank {}: the equation of field {} has a residual of {}", mpi_rank(), f, errors[f]));
  }
  return t;
}
} // namespace

int main(int argc, char** argv)
{
  Dune::MPIHelper::instance(argc, argv);
  int size = 1;
  MPI_Comm_size(MPI_COMM_WORLD, &size);

  TestSuite t;
  const auto P = ddm::test::two_fields(8);
  for (const std::string variant : {"lower", "upper", "diagonal"}) {
    if (size == 1) t.subTest(test_variant(P, variant, "exact", 1e-12));
    t.subTest(test_variant(P, variant, "gmres", 1e-9));
  }
  return t.exit();
}
