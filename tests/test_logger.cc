// Test of Logger::report() and Logger::write_json() with events that only some ranks have, and that the ranks register in different orders

#include "ddm/logger.hh"

#include <chrono>
#include <dune/common/parallel/mpihelper.hh>
#include <dune/common/test/testsuite.hh>
#include <filesystem>
#include <format>
#include <fstream>
#include <mpi.h>
#include <optional>
#include <sstream>
#include <string>
#include <thread>

namespace {
void call(const std::string& family, const std::string& event, int times)
{
  for (int i = 0; i < times; ++i) {
    Logger::ScopedLog sl{Logger::get().registerOrGetEvent(family, event)};
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
}

struct Row {
  double mean, min, max;
  int calls;
};

// The row of an event in the report. The event names in this test are unique and contain no spaces
std::optional<Row> find_row(const std::string& report, const std::string& event)
{
  std::istringstream lines(report);
  std::string line;
  while (std::getline(lines, line)) {
    std::istringstream in(line);
    std::string name;
    char bar{};
    Row row{};
    if (in >> name && name == event && in >> bar >> row.mean >> bar >> row.min >> bar >> row.max >> bar >> row.calls) return row;
  }
  return std::nullopt;
}
} // namespace

int main(int argc, char** argv)
{
  const auto& helper = Dune::MPIHelper::instance(argc, argv);
  const int rank = helper.rank();
  const int size = helper.size();
  const int last = size - 1;
  Dune::TestSuite t;

  // Two events on all ranks, registered in the opposite order on odd ranks
  if (rank % 2 == 0) {
    call("Common", "first", 1);
    call("Common", "second", 2);
  }
  else {
    call("Common", "second", 2);
    call("Common", "first", 1);
  }
  if (rank == 0) call("Root", "root", 3);           // a family that only rank 0 has
  if (rank == last) call("Common", "last", 4);      // an event that only the last rank has
  call("Common", "different", rank + 1);            // a different number of calls on every rank
  Logger::get().registerOrGetEvent("Common", "never");
  Logger::get().registerOrGetEvent("Unused", "unused");

  std::ostringstream out;
  Logger::get().report(MPI_COMM_WORLD, out);
  const auto report = out.str();
  const auto json_file = std::format("test_logger-{}.json", size);
  Logger::get().set_stat("rank", rank);
  Logger::get().write_json(MPI_COMM_WORLD, json_file);
  if (rank != 0) {
    t.check(report.empty(), "only rank 0 prints");
    return t.exit();
  }

  const auto check = [&](const std::string& event, int calls, int ranks) {
    const auto row = find_row(report, event);
    t.check(row.has_value(), event + ": is in the report");
    if (!row) return;
    t.check(row->calls == calls, event + ": number of calls");
    // Every call takes at least 2 ms. The tolerance is for the rounding of the printed numbers
    t.check(row->max >= 0.00199 * calls, event + ": maximum time");
    t.check(ranks == size ? row->min > 0 : row->min == 0, event + ": minimum time");
    t.check(row->mean <= row->max * 1.001 * ranks / size, event + ": mean time over all ranks");
  };
  check("first", 1, size);
  check("second", 2, size);
  check("root", 3, 1);
  check("last", 4, 1);
  check("different", size, size);
  for (const std::string name : {"never", "Unused", "unused"}) t.check(report.find(name) == std::string::npos, name + ": was not called, so it is not in the report");

  // The calls in the JSON file are listed per rank
  std::stringstream json;
  json << std::ifstream(json_file).rdbuf();
  std::filesystem::remove(json_file);
  std::string root_calls = "3";
  std::string different_calls = "1";
  std::string ranks = "0";
  for (int p = 1; p < size; ++p) {
    root_calls += ", 0";
    different_calls += std::format(", {}", p + 1);
    ranks += std::format(", {}", p);
  }
  const auto has_calls = [&](const std::string& event, const std::string& calls) {
    std::string line;
    json.clear();
    json.seekg(0);
    while (std::getline(json, line))
      if (line.find('"' + event + '"') != std::string::npos) return line.find("\"calls\": [" + calls + "]") != std::string::npos;
    return false;
  };
  t.check(has_calls("Root/root", root_calls), "JSON: calls of an event of rank 0");
  t.check(has_calls("Common/different", different_calls), "JSON: a different number of calls on every rank");
  t.check(json.str().find("\"rank\": [" + ranks + "]") != std::string::npos, "JSON: stat of every rank");
  return t.exit();
}
