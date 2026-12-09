// Tests of the Logger. Run on 1, 2 and 4 ranks.

#include "ddm/logger.hh"

#include <dune/common/parallel/mpihelper.hh>
#include <dune/common/test/testsuite.hh>
#include <format>
#include <mpi.h>
#include <sstream>
#include <string>

namespace {
using Dune::TestSuite;

int mpi_rank()
{
  int rank = 0;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  return rank;
}

int mpi_size()
{
  int size = 1;
  MPI_Comm_size(MPI_COMM_WORLD, &size);
  return size;
}

void call(Logger::Event* event)
{
  Logger::ScopedLog sl{event};
}

/* The report works if the ranks have different events (e.g. the objects of a coarse level only exist on some of them):
 * every rank has an event that all ranks have, an event in a family of its own, and the last rank also has an extra
 * event in the common family. The report lists all of them. Collective
 */
TestSuite test_report_with_different_events()
{
  TestSuite t("report with different events per rank");
  auto& logger = Logger::get();
  const int rank = mpi_rank();
  const int size = mpi_size();

  call(logger.registerOrGetEvent("Report test", "common"));
  call(logger.registerOrGetEvent(std::format("Only rank {}", rank), "own"));
  if (rank == size - 1) {
    call(logger.registerOrGetEvent("Report test", "last rank"));
    call(logger.registerOrGetEvent("Report test", "last rank"));
  }

  std::ostringstream out;
  logger.report(MPI_COMM_WORLD, out);
  if (rank != 0) return t;

  const auto report = out.str();
  const auto line = [&](const std::string& start) {
    const auto pos = report.find(start);
    return pos == std::string::npos ? std::string{} : report.substr(pos, report.find('\n', pos) - pos);
  };
  t.check(!line("  common").empty(), "the event that all ranks have is missing");
  for (int r = 0; r < size; ++r) t.check(!line(std::format("Only rank {}", r)).empty(), std::format("the family of rank {} is missing", r));

  // The number of calls is the largest one on a rank, so it is 2 although rank 0 never called the event (unless it is
  // the last rank)
  const auto last = line("  last rank");
  t.check(!last.empty(), "the extra event of the last rank is missing");
  t.check(last.ends_with("| " + std::string(11, ' ') + "2"), std::format("the extra event of the last rank should have been called twice: '{}'", last));
  return t;
}
} // namespace

int main(int argc, char** argv)
{
  Dune::MPIHelper::instance(argc, argv);
  TestSuite t;
  t.subTest(test_report_with_different_events());
  return t.exit();
}
