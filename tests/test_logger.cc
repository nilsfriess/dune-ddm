// Tests of the Logger. Run on 1, 2 and 4 ranks.

#include "ddm/logger.hh"

#include <dune/common/parallel/mpihelper.hh>
#include <dune/common/test/testsuite.hh>
#include <format>
#include <iostream>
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

/* logger::ScopedContext: events registered in a context get their own family, the innermost context counts, an empty
 * one removes the context, and log lines get the context as prefix. Collective
 */
TestSuite test_context()
{
  TestSuite t("context");
  auto& logger = Logger::get();

  auto* outside = logger.registerOrGetEvent("Context test", "event");
  Logger::Event* level1 = nullptr;
  Logger::Event* level2 = nullptr;
  Logger::Event* none = nullptr;
  {
    logger::ScopedContext l1("L1");
    level1 = logger.registerOrGetEvent("Context test", "event");
    {
      logger::ScopedContext l2("L2");
      level2 = logger.registerOrGetEvent("Context test", "event");
    }
    t.check(logger.registerOrGetEvent("Context test", "event") == level1, "back in L1, the event of L1 is not found again");
    {
      logger::ScopedContext empty("");
      none = logger.registerOrGetEvent("Context test", "event");
    }
  }
  t.check(outside != level1 && outside != level2 && level1 != level2, "the contexts do not get events of their own");
  t.check(none == outside, "an empty context does not remove the context");
  for (auto* event : {outside, level1, level2}) call(event);

  std::ostringstream out;
  logger.report(MPI_COMM_WORLD, out);
  if (mpi_rank() == 0) {
    const auto report = out.str();
    for (const auto* family : {"Context test", "L1 Context test", "L2 Context test"})
      t.check(report.find(std::format("\n{} ", family)) != std::string::npos, std::format("the family '{}' is missing in the report", family));
  }

  // logger::info() prints on rank 0 only
  std::ostringstream captured;
  auto* old = std::cout.rdbuf(captured.rdbuf());
  {
    logger::ScopedContext l1("L1");
    logger::info("in level 1");
  }
  logger::info("outside");
  std::cout.rdbuf(old);
  if (mpi_rank() == 0) {
    const auto lines = captured.str();
    t.check(lines.find("] [L1] in level 1") != std::string::npos, std::format("the line in the context has no prefix: '{}'", lines));
    t.check(lines.find("] outside") != std::string::npos, std::format("the line outside the context has a prefix: '{}'", lines));
  }
  return t;
}
} // namespace

int main(int argc, char** argv)
{
  Dune::MPIHelper::instance(argc, argv);
  TestSuite t;
  t.subTest(test_report_with_different_events());
  t.subTest(test_context());
  return t.exit();
}
