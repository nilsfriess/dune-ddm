#include "examples/run.hh"

#include <memory>
#include <mpi.h>
#include <stdexcept>

namespace {
// Model UGGrid's collective destruction without requiring a mesh or PDELab.
struct Grid {
  ~Grid() { MPI_Barrier(MPI_COMM_WORLD); }
};

void run(const Dune::ParameterTree& config, const Dune::MPIHelper& helper, std::unique_ptr<Grid>& grid)
{
  grid = std::make_unique<Grid>();
  if (config.get("fail", false)) {
    ddm::examples::TimedPhase phase("setup");
    if (helper.rank() == 1) throw std::runtime_error("deliberate setup failure");
    // Rank 0 cannot take part in a phase barrier or grid destruction. The runner must abort the job.
    MPI_Recv(nullptr, 0, MPI_BYTE, 1, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
  }

  const auto& logger = Logger::get();
  if (config.hasKey("config")) {
    DDM_CHECK(config.get<int>("grid.refine") == 2, "Lost option from first file");
    DDM_CHECK(config.get<int>("solver.maxit") == 20, "Incorrect file precedence");
    DDM_CHECK(config.get<int>("solver.restart") == 5, "Incorrect command-line precedence");
    DDM_CHECK(logger.diagnostics() && logger.phase_barriers(), "Timing options were not applied");
  }
  else {
    DDM_CHECK(config.get("grid.refine", 0) == 0, "Unexpected grid refinement");
    DDM_CHECK(!logger.diagnostics() && !logger.phase_barriers(), "Timing options should default to false");
  }
}
} // namespace

int main(int argc, char** argv)
{
  return ddm::examples::run_example<Grid>(argc, argv, run);
}
