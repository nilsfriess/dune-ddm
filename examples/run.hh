#pragma once

// Shared entry point and configuration for the examples. Examples can also time individual phases with TimedPhase
// and write the configuration, solver result and timings to JSON with write_results().

#include <cmath>
#include <ddm/check.hh>
#include <ddm/logger.hh>
#include <ddm/mat/mat.hh>
#include <ddm/prec/prec.hh>
#include <ddm/solver/solver.hh>
#include <dune/common/parallel/mpihelper.hh>
#include <dune/common/parametertree.hh>
#include <dune/common/parametertreeparser.hh>
#include <exception>
#include <filesystem>
#include <format>
#include <iostream>
#include <memory>
#include <mpi.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#ifdef DUNE_DDM_HAVE_PETSC
#include <ddm/petsc.hh>
#endif

namespace ddm::examples {
/** Reads the configuration of a run: first the ini files in the option `-config` (separated by spaces), in this order, so
 *  that a later file overrides an earlier one, then all options `-key value` on the command line, which override the
 *  files. For example
 *
 *    mpirun -np 4 ./ex2 -config "problem.ini geneo.ini" -grid.refine 2
 *
 *  Also applies the option default_direct_solver, the package of the exact solves whose type is not configured, e.g.
 *  pardiso (see set_default_direct_solver()), and the timing options:
 *  - timing.diagnostics: detailed setup statistics and RSS snapshots, also the true residual in ex2, ex6 and ex9
 *                        (default false)
 *  - timing.barriers: barriers between the phases of a run and of the setup of the preconditioner (see
 *                     Logger::set_phase_barriers()), so that every phase is timed from a common start (default false)
 */
inline Dune::ParameterTree read_config(int argc, char** argv)
{
  Dune::ParameterTree command_line;
  Dune::ParameterTreeParser::readOptions(argc, argv, command_line);

  Dune::ParameterTree config;
  if (command_line.hasKey("config")) {
    std::istringstream files(command_line["config"]);
    std::string file;
    DDM_CHECK(static_cast<bool>(files >> file), "-config requires at least one INI file");
    do {
      DDM_CHECK(!std::filesystem::is_directory(file), "Expected an INI file, got directory '{}'", file);
      Dune::ParameterTreeParser::readINITree(file, config, true);
    } while (files >> file);
  }
  Dune::ParameterTreeParser::readOptions(argc, argv, config);

  Logger::get().set_diagnostics(config.get("timing.diagnostics", false));
  if (config.hasKey("default_direct_solver")) set_default_direct_solver(config["default_direct_solver"]);
  Logger::get().set_phase_barriers(config.get("timing.barriers", false));
  return config;
}

// Check the correction system A d = r outside the timed solve. GMRES stops on the preconditioned residual.
// Count each shared dof once, as in the distributed scalar product of the solver.
template <class T>
void check_residual(const Mat<T>& A, const Vec<T>& r, const Vec<T>& d)
{
  if (!Logger::get().diagnostics()) return;
  const auto norm = [&](const Vec<T>& x) { return A.communication() ? A.communication()->norm(x) : x.two_norm(); };
  Vec<T> residual = r;
  A.applyscaleadd(T{-1}, d, residual);
  const auto rhs_norm = norm(r);
  const auto error = norm(residual);
  const auto relative = rhs_norm > 0 ? error / rhs_norm : error;
  DDM_CHECK(std::isfinite(relative), "Nonfinite residual of the correction system");
  const auto name = rhs_norm > 0 ? "true relative residual" : "true absolute residual";
  Logger::get().set_stat(std::string("Run/") + name, relative);
  logger::info("{}: {:.6e}", name, relative);
}

namespace detail {
// Whether a solver passed to check_converged() did not converge
inline bool not_converged = false;
} // namespace detail

/** Checks that the last solve of `solver` converged. If not, this prints a warning on rank 0, and run_example() returns 1
 *  after the example has finished, so that the results and the logger report are still written.
 */
template <class T>
void check_converged(const Solver<T>& solver)
{
  const auto& r = solver.last_result();
  if (r.converged) return;
  detail::not_converged = true;
  logger::warn("The solver did not converge: reduction {:.3e} after {} iterations", r.reduction, r.iterations);
}

/** Times a phase of a run as the event "Run"/name, from a phase barrier before it to a phase barrier after it (see
 *  Logger::phase_barrier()). With barriers, the time is the same on all ranks: the wall-clock time of the phase, until
 *  the slowest rank has finished it. Collective, except when the phase ends by an exception: then the closing barrier is
 *  skipped, since the other ranks may wait in a different collective (a rank that throws in the setup while the others
 *  wait in a barrier of the preconditioner deadlocks otherwise and the error message is never printed).
 */
class TimedPhase {
public:
  TimedPhase(const std::string& name, MPI_Comm comm = MPI_COMM_WORLD)
      : event_(Logger::get().registerOrGetEvent("Run", name))
      , comm_(comm)
      , uncaught_(std::uncaught_exceptions())
  {
    Logger::get().phase_barrier(comm_);
    Logger::get().startEvent(event_);
  }

  ~TimedPhase()
  {
    if (std::uncaught_exceptions() == uncaught_) Logger::get().phase_barrier(comm_);
    Logger::get().endEvent(event_);
  }

  TimedPhase(const TimedPhase&) = delete;
  TimedPhase& operator=(const TimedPhase&) = delete;

private:
  Logger::Event* event_;
  MPI_Comm comm_;
  int uncaught_;
};

// Report locally. The other ranks may be waiting in a different collective, including MPI_Finalize().
inline int abort_on_error(const std::exception& e, std::string_view program = "example")
{
  int initialized = 0;
  MPI_Initialized(&initialized);
  int finalized = 0;
  if (initialized) MPI_Finalized(&finalized);
  if (initialized && !finalized) {
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    std::cerr << program << ": rank " << rank << ": " << e.what() << std::endl;
    MPI_Abort(MPI_COMM_WORLD, 1);
  }
  else std::cerr << program << ": " << e.what() << std::endl;
  return 1;
}

/** Run an example with the same configuration, reporting and error handling on every rank.
 *  Returns 1 if a solver did not converge, see check_converged(). The example creates the grid directly in the supplied
 *  unique_ptr. UGGrid destruction is collective, so the grid must stay alive until the catch block can report a failure
 *  on just one rank and abort MPI.
 *
 *  If dune-ddm was built with PETSc, PETSc is initialized before the example runs and finalized after it. PETSc reads
 *  its global options from the subtree `petsc` of the config (see set_petsc_options()), e.g. `-petsc.log_view ""`.
 */
template <class Grid, class Run>
int run_example(int argc, char** argv, Run&& run)
{
  const std::string_view program = argv[0];
  std::unique_ptr<Grid> grid;
  try {
    const auto& helper = Dune::MPIHelper::instance(argc, argv);
    const auto config = read_config(argc, argv);
#ifdef DUNE_DDM_HAVE_PETSC
    set_petsc_options(config.sub("petsc")); // first, since PetscInitialize() reads options like -log_view
    DDM_PETSC_CALL(PetscInitialize(nullptr, nullptr, nullptr, nullptr));
#endif
    run(config, helper, grid);
    grid.reset();
#ifdef DUNE_DDM_HAVE_PETSC
    DDM_PETSC_CALL(PetscFinalize());
#endif
    Logger::get().report(MPI_COMM_WORLD);
    return detail::not_converged ? 1 : 0;
  }
  catch (const std::exception& e) {
    return abort_on_error(e, program);
  }
  catch (...) {
    return abort_on_error(std::runtime_error("Unknown exception"), program);
  }
}

namespace detail {
inline void flatten(const Dune::ParameterTree& tree, const std::string& prefix, std::vector<std::pair<std::string, std::string>>& out)
{
  for (const auto& key : tree.getValueKeys()) out.emplace_back(prefix + key, tree[key]);
  for (const auto& sub : tree.getSubKeys()) flatten(tree.sub(sub), prefix + sub + ".", out);
}
} // namespace detail

/** Writes the run to the JSON file in the option output.json, nothing if it is not set. The file contains the timings and
 *  stats of all ranks (see Logger::write_json()), and as "meta"
 *  - "config":  all options, as strings (keys with dots, e.g. "prec.coarse_space.method"),
 *  - "results": the statistics of the last solve of the solver (iterations, converged, reduction, rate and solve
 *               time), and the given extra results, each a name and a JSON value (e.g. {"dofs", "123456"}).
 *  Collective.
 */
template <class T>
void write_results(const Dune::ParameterTree& config, const Solver<T>& solver, const std::vector<std::pair<std::string, std::string>>& extra = {}, MPI_Comm comm = MPI_COMM_WORLD)
{
  if (!config.hasKey("output.json")) return;

  std::vector<std::pair<std::string, std::string>> options;
  detail::flatten(config, "", options);
  std::string meta = "{\n    \"config\": {";
  for (std::size_t i = 0; i < options.size(); ++i)
    meta += std::format("{}\n      {}: {}", i == 0 ? "" : ",", Logger::json_string(options[i].first), Logger::json_string(options[i].second));
  meta += "\n    },\n    \"results\": {";

  const auto& r = solver.last_result();
  meta += std::format("\n      \"iterations\": {},\n      \"converged\": {},\n      \"reduction\": {:.6e},\n      \"rate\": {:.6e},\n      \"solve time\": {:.6e}", r.iterations,
                      r.converged ? "true" : "false", r.reduction, r.rate, r.elapsed);
  for (const auto& [name, value] : extra) meta += std::format(",\n      {}: {}", Logger::json_string(name), value);
  meta += "\n    }\n  }";

  Logger::get().write_json(comm, config["output.json"], meta);
}
} // namespace ddm::examples
