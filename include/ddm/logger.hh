#pragma once

/** @file logger.hh
    @brief Performance logging utilities for MPI parallel programs.

    This file provides a singleton Logger class for timing events across MPI processes
    and a simple logging library for message logging in MPI environments.
*/

/**
 * @defgroup Logging Performance Logging
 * @brief Utilities for performance monitoring and logging in MPI parallel programs.
 *
 * This module provides:
 * - A singleton Logger class for timing events and generating performance reports
 * - MPI-aware logging setup utilities
 * - Scoped timing helpers for automatic event timing
 *
 * @{
 */

#include <algorithm>
#include <chrono>
#include <complex>
#include <cstdlib>
#include <deque>
#include <dune/common/parallel/mpitraits.hh>
#include <format>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mpi.h>
#include <mutex>
#include <optional>
#include <ostream>
#include <print>
#include <ratio>
#include <sstream>
#include <string>
#include <string_view>
#include <sys/resource.h>
#include <type_traits>
#include <utility>
#include <vector>

// A formatter for std::complex<T>
template <typename T>
struct std::formatter<std::complex<T>, char> {
  constexpr auto parse(std::format_parse_context& ctx) { return ctx.begin(); }

  auto format(const std::complex<T>& c, std::format_context& ctx) const { return std::format_to(ctx.out(), "({0},{1})", c.real(), c.imag()); }
};

/**
 * @brief Simple logging namespace to replace spdlog dependency
 *
 * Provides basic logging functionality with MPI rank awareness.
 * Supports format strings and different log levels.
 */
namespace logger {

// print is for output the user explicitly asked for (e.g. with a config flag like print_eigenvalues): it is above all
// other levels, so it is printed at every level except off.
enum class Level { trace = 0, debug = 1, info = 2, warn = 3, error = 4, print = 5, off = 6 };

namespace detail {
// Global logging state
inline Level current_level = Level::info;
inline int mpi_rank = 0;
inline bool initialized = false;
inline int indentation = 0;
inline std::vector<std::string> contexts; ///< see ScopedContext, the innermost one last
inline std::mutex log_mutex;

inline void read_level_from_env()
{
  const char* env_level = std::getenv("LOG_LEVEL");
  if (env_level) {
    std::string level_str(env_level);
    if (level_str == "trace") current_level = Level::trace;
    else if (level_str == "debug") current_level = Level::debug;
    else if (level_str == "info") current_level = Level::info;
    else if (level_str == "warn") current_level = Level::warn;
    else if (level_str == "error") current_level = Level::error;
    else if (level_str == "print") current_level = Level::print;
    else if (level_str == "off") current_level = Level::off;
  }
}

inline void ensure_initialized()
{
  if (!initialized) {
    MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
    read_level_from_env();
    initialized = true;
  }
}

inline const char* level_name(Level level)
{
  switch (level) {
    case Level::trace: return "trace";
    case Level::debug: return "debug";
    case Level::info: return "info";
    case Level::warn: return "warn";
    case Level::error: return "error";
    case Level::print: return "print";
    case Level::off: return "off";
  }
  return "unknown";
}

//! Whether a message of this level is printed by this rank
inline bool enabled(Level level, bool all_ranks)
{
  ensure_initialized();
  return level >= current_level && (all_ranks || mpi_rank == 0);
}

inline void emit(Level level, std::string_view message)
{
  std::lock_guard<std::mutex> lock(log_mutex);
  std::string indent_string(indentation, ' ');
  const std::string context_string = contexts.empty() || contexts.back().empty() ? std::string{} : "[" + contexts.back() + "] ";
  std::cout << "[" << level_name(level) << ":" << mpi_rank << "] " << context_string << indent_string << message << std::endl;
}

template <typename... Args>
void log_impl(Level level, bool all_ranks, std::format_string<Args...> fmt, Args&&... args)
{
  // Check first, so that filtered-out messages are never formatted
  if (not enabled(level, all_ranks)) return;
  emit(level, std::format(fmt, std::forward<Args>(args)...));
}
} // namespace detail

/** \brief Formats a range as "[ a, b, c ]".
 *
 * std::format only knows how to format ranges from C++23 on, so until then containers
 * have to go through this helper: logger::info("counts: {}", logger::join(counts)).
 */
template <class Range>
std::string join(const Range& range, std::string_view separator = ", ")
{
  std::string result = "[ ";
  for (auto it = std::begin(range); it != std::end(range); ++it) {
    if (it != std::begin(range)) result += separator;
    result += std::format("{}", *it);
  }
  result += " ]";
  return result;
}

// Set log level
inline void set_level(Level level) { detail::current_level = level; }

// Get current log level
inline Level get_level()
{
  detail::ensure_initialized();
  return detail::current_level;
}

// Initialize with MPI rank (optional, auto-initialized on first use)
inline void init(int rank)
{
  detail::mpi_rank = rank;
  detail::read_level_from_env();
  detail::initialized = true;
}

// Increase the indentation of the logger (by two spaces)
inline void increase_indent()
{
  std::lock_guard<std::mutex> lock(detail::log_mutex);
  detail::indentation += 2;
}

// Increase the indentation of the logger (by two spaces)
inline void decrease_indent()
{
  std::lock_guard<std::mutex> lock(detail::log_mutex);
  detail::indentation -= 2;
  detail::indentation = std::max(detail::indentation, 0);
}

/** A context for everything that is logged while it lives, e.g. "L1" for level 1 of a multilevel method: log lines get
 *  the prefix "[L1] ", and the families of the events and the names of the stats that are registered meanwhile get the
 *  prefix "L1 " (see Logger::registerOrGetEvent() and Logger::set_stat()), so that the same events of different levels
 *  are timed separately. Contexts nest and the innermost one counts; an empty one removes the context.
 */
class ScopedContext {
public:
  explicit ScopedContext(std::string context)
  {
    std::lock_guard<std::mutex> lock(detail::log_mutex);
    detail::contexts.push_back(std::move(context));
  }

  ~ScopedContext()
  {
    std::lock_guard<std::mutex> lock(detail::log_mutex);
    detail::contexts.pop_back();
  }

  ScopedContext(const ScopedContext&) = delete;
  ScopedContext(ScopedContext&&) = delete;
  ScopedContext& operator=(const ScopedContext&) = delete;
  ScopedContext& operator=(ScopedContext&&) = delete;
};

//! The innermost context (see ScopedContext), empty if there is none
inline std::string context()
{
  std::lock_guard<std::mutex> lock(detail::log_mutex);
  return detail::contexts.empty() ? std::string{} : detail::contexts.back();
}

// Logging functions for rank 0 only.
//
// The message is a std::format format string: it is checked against the argument types at
// compile time, and the arguments need a std::formatter (which is not the same thing as an
// operator<<; see join() above for containers).
template <typename... Args>
void trace(std::format_string<Args...> message, Args&&... args)
{
  detail::log_impl(Level::trace, false, message, std::forward<Args>(args)...);
}

template <typename... Args>
void debug(std::format_string<Args...> message, Args&&... args)
{
  detail::log_impl(Level::debug, false, message, std::forward<Args>(args)...);
}

template <typename... Args>
void info(std::format_string<Args...> message, Args&&... args)
{
  detail::log_impl(Level::info, false, message, std::forward<Args>(args)...);
}

template <typename... Args>
void warn(std::format_string<Args...> message, Args&&... args)
{
  detail::log_impl(Level::warn, false, message, std::forward<Args>(args)...);
}

template <typename... Args>
void error(std::format_string<Args...> message, Args&&... args)
{
  detail::log_impl(Level::error, false, message, std::forward<Args>(args)...);
}

template <typename... Args>
void print(std::format_string<Args...> message, Args&&... args)
{
  detail::log_impl(Level::print, false, message, std::forward<Args>(args)...);
}

// Logging functions for all ranks
template <typename... Args>
void trace_all(std::format_string<Args...> message, Args&&... args)
{
  detail::log_impl(Level::trace, true, message, std::forward<Args>(args)...);
}

template <typename... Args>
void debug_all(std::format_string<Args...> message, Args&&... args)
{
  detail::log_impl(Level::debug, true, message, std::forward<Args>(args)...);
}

template <typename... Args>
void info_all(std::format_string<Args...> message, Args&&... args)
{
  detail::log_impl(Level::info, true, message, std::forward<Args>(args)...);
}

template <typename... Args>
void warn_all(std::format_string<Args...> message, Args&&... args)
{
  detail::log_impl(Level::warn, true, message, std::forward<Args>(args)...);
}

template <typename... Args>
void error_all(std::format_string<Args...> message, Args&&... args)
{
  detail::log_impl(Level::error, true, message, std::forward<Args>(args)...);
}

template <typename... Args>
void print_all(std::format_string<Args...> message, Args&&... args)
{
  detail::log_impl(Level::print, true, message, std::forward<Args>(args)...);
}

} // namespace logger

#include <cstdlib>
#include <mutex>
#include <regex>
#include <sstream>

/**
 * @brief A simple logger to log timings for different events in an MPI parallel program.
 *
 * The logger itself is implemented as a singleton. Consider a simple class:
 * \code{.cpp}
 * class SomeOperation {
 * private:
 *   Logger::Event *apply_event{};
 *
 * public:
 *   SomeOperation() : apply_event{Logger::get().registerEvent("SomeOperation", "apply")} {}
 *
 *   void apply() {
 *     Logger::get().startEvent(apply_event);
 *     ... // some computations that we want to log
 *     Logger::get().endEvent(apply_event);
 *   }
 * };
 * \endcode
 * Here we register an `apply` event for some operation that we want to log.
 * In the main program we could then use this class and output a log report:
 * \code{.cpp}
 * int main(int argc, char *argv) {
 *   MPI_Init(&argc, &argv);
 *
 *   SomeOperation op;
 *   for (int i=0; i<3; ++i) op.apply();
 *
 *   Logger::get().report(MPI_COMM_WORLD);
 *   MPI_Finalize();
 * }
 * \endcode
 * This would create output of the following form:
 * \code
 *  ==========================================================================================
 *  #                                      Logger report                                     #
 *  ==========================================================================================
 *  Event                 |   Mean time [s] |    Min time [s] |    Max time [s] | Times called
 *  ------------------------------------------------------------------------------------------
 *  SomeOperation         |
 *    apply               |         3.00035 |         3.00029 |         3.00038 |            3
 *  ------------------------------------------------------------------------------------------
 * \endcode
 * The timings are the total times that the event took and the average/min/max are computed
 * over all MPI in the communicator that is passed to the `report` method.
 */
class Logger {
public:
  using Duration = std::chrono::duration<std::size_t, std::nano>;

  /**
   * Get the Logger singleton which can be used to register logging events and create reports.
   */
  static Logger& get()
  {
    static Logger instance;
    return instance;
  }

  Logger() = default;
  Logger(const Logger&) = delete;
  Logger(Logger&&) = delete;
  Logger& operator=(const Logger&) = delete;
  Logger& operator=(Logger&&) = delete;
  ~Logger() = default;

  struct Event {
    std::string name;

    std::size_t times_called = 0;
    std::chrono::steady_clock::time_point last_start;
    Duration total_time{0};
    int depth = 0; ///< number of starts without a matching end; only the outermost start and end are timed
  };

  struct Family {
    std::string name;
    std::deque<Event> events; // deque: registering an event must not invalidate pointers to the existing ones
  };

  /**
   * A convenience class to log an event that should end when the lifetime of the ScopedLog object ends.
   *
   * Using this class, the example code given in the Logger class could equivalently be written as follows:
   * \code{.cpp}
   * class SomeOperation {
   * private:
   *   Logger::Event *apply_event{};
   *
   * public:
   *   SomeOperation() : apply_event{Logger::get().registerEvent("SomeOperation", "apply")} {}
   *
   *   void apply() {
   *     ScopedLog sl(apply_event);
   *     ... // some computations that we want to log
   *   }
   * };
   * \endcode
   */
  struct ScopedLog {
    explicit ScopedLog(Event* event)
        : event(event)
    {
      Logger::get().startEvent(event);
    }
    ~ScopedLog() { Logger::get().endEvent(event); }

    ScopedLog(const ScopedLog&) = delete;
    ScopedLog(ScopedLog&&) = delete;
    ScopedLog& operator=(const ScopedLog&) = delete;
    ScopedLog& operator=(ScopedLog&&) = delete;

  private:
    Event* event;
  };

  /**
   * Register a new family for the logger. Its name gets the prefix of the current context (see logger::ScopedContext).
   */
  Family* registerFamily(const std::string& name)
  {
    auto& new_family = families.emplace_back();
    new_family.name = in_context(name);
    return &new_family;
  }

  /**
   * Register a new family or return a pointer to one with the given name if it already exists. The name gets the prefix
   * of the current context (see logger::ScopedContext).
   */
  Family* registerOrGetFamily(const std::string& name)
  {
    const auto full_name = in_context(name);
    for (auto& family : families)
      if (family.name == full_name) return &family;
    auto& new_family = families.emplace_back();
    new_family.name = full_name;
    return &new_family;
  }

  /**
   * Register a new event for a given family that has been created with registerFamily() or registerOrGetFamily().
   */
  Event* registerEvent(Family* family, const std::string& event)
  {
    auto& new_event = family->events.emplace_back();
    new_event.name = event;
    return &new_event;
  }

  /**
   * Register a new event for the family with the given \p family_name.
   *
   * If the family does not yet exist, it is registered as a new family. In other words
   * this function is just a wrapper around
   * \code{.cpp}
   *   registerEvent(registerOrGetFamily(family_name), event_name);
   * \endcode
   */
  Event* registerEvent(const std::string& family_name, const std::string& event_name) { return registerEvent(registerOrGetFamily(family_name), event_name); }

  /**
   * Register a new event or get it if it already exists.
   *
   * If the family does not yet exist, it is registered as a new family. Same for the event.
   * Note that this performs a linear search over the families and a linear search over the events in the family.
   */
  Event* registerOrGetEvent(const std::string& family_name, const std::string& event_name)
  {
    auto* family = registerOrGetFamily(family_name);
    Event* found_event = nullptr;
    for (auto& event : family->events) {
      if (event.name == event_name) {
        found_event = &event;
        break;
      }
    }

    if (found_event != nullptr) return found_event;
    else return registerEvent(family, event_name);
  }

  // Events can be nested (e.g. a solver used inside a preconditioner of the same solver type): a start while the event
  // is running only increases the nesting depth, and only the outermost start and end are timed and counted.
  void startEvent(Event* event)
  {
    if (event->depth++ > 0) return;
    event->last_start = std::chrono::steady_clock::now();
  }

  void endEvent(Event* event)
  {
    if (event->depth == 0) {
      logger::error("Event '{}' was not started yet", event->name);
      MPI_Abort(MPI_COMM_WORLD, 4);
    }
    if (--event->depth > 0) return;
    event->total_time += std::chrono::steady_clock::now() - event->last_start;
    event->times_called++;
  }

  /** Barriers between the phases of a computation (e.g. the setup steps of a preconditioner), off by default.
   *
   *  With barriers, a phase starts on all ranks at the same time, so the maximum over the ranks of an event that covers
   *  a whole phase is its wall-clock time, and the phases add up to the total time. Without them, a rank that finishes a
   *  phase early starts the next one, and the waiting shows up in whichever collective operation comes next. Code that
   *  wants such a barrier calls phase_barrier(), which does nothing unless barriers are enabled.
   */
  void set_phase_barriers(bool enabled) { phase_barriers_ = enabled; }
  bool phase_barriers() const { return phase_barriers_; }

  //! MPI_Barrier(comm) if phase barriers are enabled (see set_phase_barriers()), otherwise nothing. Collective
  void phase_barrier(MPI_Comm comm) const
  {
    if (phase_barriers_) MPI_Barrier(comm);
  }

  /** Records a value of this rank under a name, e.g. the size of the subdomain or of the local coarse basis. Calling it
   *  again with the same name overwrites the value. The values of all ranks are written by write_json(). The name gets
   *  the prefix of the current context (see logger::ScopedContext).
   */
  void set_stat(const std::string& name, double value)
  {
    const auto full_name = in_context(name);
    for (auto& [n, v] : stats_)
      if (n == full_name) {
        v = value;
        return;
      }
    stats_.emplace_back(full_name, value);
  }

  /** Writes the total time and number of calls of every event and the values of set_stat() of every rank to a JSON file
   *  (on rank 0 of comm), together with the peak memory (maximum resident set size) of every rank:
   *
   *    { "ranks": P, "meta": meta,
   *      "events": { "Family/event": { "time": [ t_0, ..., t_{P-1} ], "calls": [ ... ] }, ... },
   *      "stats": { "name": [ v_0, ..., v_{P-1} ], ... } }
   *
   *  Times are in seconds. An event or stat that a rank does not have is 0 (events) or null (stats) for that rank. Unlike
   *  report(), this does not require that all ranks registered the same events in the same order. meta must be a valid
   *  JSON value (e.g. an object with the configuration of the run), it is only used on rank 0. Collective.
   */
  void write_json(MPI_Comm comm, const std::string& filename, const std::string& meta = "{}") const
  {
    int rank = 0;
    int size = 0;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);

    // Every rank describes its events and stats in one string, one per line: "e\t<name>\t<ns>\t<calls>" or
    // "s\t<name>\t<value>". Names contain no tabs or newlines.
    std::ostringstream local;
    local.precision(17);
    for (const auto& family : families)
      for (const auto& event : family.events)
        if (event.times_called > 0) local << "e\t" << family.name << '/' << event.name << '\t' << event.total_time.count() << '\t' << event.times_called << '\n';
    for (const auto& [name, value] : stats_) local << "s\t" << name << '\t' << value << '\n';
    local << "s\tmemory/max rss [MB]\t" << max_rss_mb() << '\n';
    const auto local_str = local.str();

    const int local_len = static_cast<int>(local_str.size());
    std::vector<int> lens(rank == 0 ? size : 0);
    MPI_Gather(&local_len, 1, MPI_INT, lens.data(), 1, MPI_INT, 0, comm);
    std::vector<int> displs(rank == 0 ? size : 0);
    std::string all;
    if (rank == 0) {
      for (int p = 1; p < size; ++p) displs[p] = displs[p - 1] + lens[p - 1];
      all.resize(static_cast<std::size_t>(displs.back() + lens.back()));
    }
    MPI_Gatherv(local_str.data(), local_len, MPI_CHAR, all.data(), lens.data(), displs.data(), MPI_CHAR, 0, comm);
    if (rank != 0) return;

    // Parse the lines of every rank, keeping the names in the order in which they first appear
    struct EventData {
      std::vector<double> time;
      std::vector<std::size_t> calls;
    };
    std::vector<std::pair<std::string, EventData>> events;
    std::vector<std::pair<std::string, std::vector<std::optional<double>>>> stats;
    const auto find = [](auto& list, const std::string& name) -> auto& {
      for (auto& [n, d] : list)
        if (n == name) return d;
      return list.emplace_back(name, typename std::remove_reference_t<decltype(list)>::value_type::second_type{}).second;
    };
    for (int p = 0; p < size; ++p) {
      std::istringstream in(all.substr(static_cast<std::size_t>(displs[p]), static_cast<std::size_t>(lens[p])));
      std::string line;
      while (std::getline(in, line)) {
        std::vector<std::string> fields;
        std::size_t start = 0;
        for (auto tab = line.find('\t'); tab != std::string::npos; tab = line.find('\t', start)) {
          fields.push_back(line.substr(start, tab - start));
          start = tab + 1;
        }
        fields.push_back(line.substr(start));
        if (fields[0] == "e") {
          auto& d = find(events, fields[1]);
          d.time.resize(static_cast<std::size_t>(size), 0.0);
          d.calls.resize(static_cast<std::size_t>(size), 0);
          d.time[p] = static_cast<double>(std::stoull(fields[2])) * 1e-9;
          d.calls[p] = std::stoull(fields[3]);
        }
        else {
          auto& d = find(stats, fields[1]);
          d.resize(static_cast<std::size_t>(size));
          d[p] = std::stod(fields[2]);
        }
      }
    }

    std::ofstream out(filename);
    if (!out) {
      logger::error("Logger: could not open {} for writing", filename);
      return;
    }
    out.precision(9);
    const auto write_list = [&](const auto& values, auto&& write_value) {
      out << '[';
      for (std::size_t i = 0; i < values.size(); ++i) {
        if (i > 0) out << ", ";
        write_value(values[i]);
      }
      out << ']';
    };
    out << "{\n  \"ranks\": " << size << ",\n  \"meta\": " << meta << ",\n  \"events\": {";
    for (std::size_t i = 0; i < events.size(); ++i) {
      const auto& [name, d] = events[i];
      out << (i == 0 ? "\n" : ",\n") << "    " << json_string(name) << ": {\"time\": ";
      write_list(d.time, [&](double t) { out << t; });
      out << ", \"calls\": ";
      write_list(d.calls, [&](std::size_t c) { out << c; });
      out << '}';
    }
    out << "\n  },\n  \"stats\": {";
    for (std::size_t i = 0; i < stats.size(); ++i) {
      const auto& [name, values] = stats[i];
      out << (i == 0 ? "\n" : ",\n") << "    " << json_string(name) << ": ";
      write_list(values, [&](const std::optional<double>& v) {
        if (v) out << *v;
        else out << "null";
      });
    }
    out << "\n  }\n}\n";
  }

  //! s as a JSON string literal, with quotes, backslashes and control characters escaped
  static std::string json_string(std::string_view s)
  {
    std::string result = "\"";
    for (const char c : s) {
      if (c == '"' || c == '\\') {
        result += '\\';
        result += c;
      }
      else if (static_cast<unsigned char>(c) < 0x20) result += std::format("\\u{:04x}", static_cast<int>(c));
      else result += c;
    }
    return result + '"';
  }

  //! The peak memory (maximum resident set size) of this process so far, in MB
  static double max_rss_mb()
  {
    rusage usage{};
    getrusage(RUSAGE_SELF, &usage);
    return static_cast<double>(usage.ru_maxrss) / 1024.0; // ru_maxrss is in kB on Linux
  }

  /**
   * Create the logging report
   * @param comm An MPI communicator
   * @param &out An output stream (by default is std::cout, could also be a filestream)
   *
   * Only output on rank 0 of the communicator is created. It shows the mean, minimum and maximum
   * time of every event over all ranks in \p comm, and the largest number of calls on one rank. The
   * ranks can have different events (e.g. the objects of a coarse level may only exist on some of
   * them): a rank without an event counts as one that never called it. Collective.
   */
  void report(MPI_Comm comm, std::ostream& out = std::cout) const
  {
    using namespace std::literals;

    int rank = 0;
    MPI_Comm_rank(comm, &rank);
    int size = 0;
    MPI_Comm_size(comm, &size);

    if (rank == 0) {
      out << "\n==========================================================================================\n";
      out << "#                                 Logger report (";
      out << size << " Ranks) " << std::setw(34 - num_digits(size)) << "#\n";
      out << "==========================================================================================\n\n";
    }

    if (rank == 0) {
      out << "------------------------------------------------------------------------------------------\n";
      out << "User Event            |   Mean time [s] |    Min time [s] |    Max time [s] | Times called\n";
      out << "------------------------------------------------------------------------------------------\n";
    }

    const Event never_called{};
    for (const auto& [family_name, event_names] : all_event_names(comm)) {
      // This rank's events of the family, never_called for the ones it does not have
      std::vector<const Event*> events;
      events.reserve(event_names.size());
      const Family* family = nullptr;
      for (const auto& f : families)
        if (f.name == family_name) family = &f;
      for (const auto& name : event_names) {
        const Event* event = &never_called;
        if (family != nullptr)
          for (const auto& e : family->events)
            if (e.name == name) event = &e;
        events.push_back(event);
      }

      // Events that were not called on any rank are not printed (all events of the library are registered, whether
      // the corresponding objects exist or not), and neither are families without any called events. The maximum
      // over all ranks makes this decision the same on all ranks, so they all take part in the same reductions below.
      std::vector<std::size_t> called;
      called.reserve(events.size());
      for (const auto* event : events) called.push_back(event->times_called);
      MPI_Allreduce(MPI_IN_PLACE, called.data(), static_cast<int>(called.size()), MPI_UNSIGNED_LONG, MPI_MAX, comm);
      if (std::ranges::none_of(called, [](auto c) { return c > 0; })) continue;

      if (rank == 0) out << std::left << std::setw(22) << family_name << '|' << '\n';
      for (std::size_t i = 0; i < events.size(); ++i) {
        if (called[i] == 0) continue;
        const auto [mean, min, max] = meanMinMaxTime(comm, *events[i]);
        if (rank == 0) {
          out << "  " << std::left << std::setw(20) << event_names[i];
          out << "| " << std::right << std::setw(15) << mean / 1.0s << ' ';
          out << "| " << std::right << std::setw(15) << min / 1.0s << ' ';
          out << "| " << std::right << std::setw(15) << max / 1.0s << ' ';
          out << "| " << std::right << std::setw(12) << called[i];

          out << '\n';
        }
      }
    }
    if (rank == 0) out << "------------------------------------------------------------------------------------------\n";
  }

private:
  //! name with the prefix of the current context (see logger::ScopedContext)
  static std::string in_context(const std::string& name)
  {
    const auto context = logger::context();
    return context.empty() ? name : context + ' ' + name;
  }

  /** The names of the events of all ranks in comm, grouped by family: the families in the order in which they first
   *  appear on ranks 0, 1, ..., and the events of a family in the same way. The same on all ranks. Collective
   */
  std::vector<std::pair<std::string, std::vector<std::string>>> all_event_names(MPI_Comm comm) const
  {
    int rank = 0;
    int size = 0;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);

    // One line "<family>\t<event>" per event. Names contain no tabs or newlines
    std::string local;
    for (const auto& family : families)
      for (const auto& event : family.events) local += family.name + '\t' + event.name + '\n';

    const int local_len = static_cast<int>(local.size());
    std::vector<int> lens(rank == 0 ? size : 0);
    MPI_Gather(&local_len, 1, MPI_INT, lens.data(), 1, MPI_INT, 0, comm);
    std::vector<int> displs(rank == 0 ? size : 0);
    std::string all;
    if (rank == 0) {
      for (int p = 1; p < size; ++p) displs[p] = displs[p - 1] + lens[p - 1];
      all.resize(static_cast<std::size_t>(displs.back() + lens.back()));
    }
    MPI_Gatherv(local.data(), local_len, MPI_CHAR, all.data(), lens.data(), displs.data(), MPI_CHAR, 0, comm);

    // Rank 0 merges the lines of all ranks (they are concatenated in rank order) and sends the merged lines back
    std::vector<std::pair<std::string, std::vector<std::string>>> names;
    const auto add = [&](const std::string& line) {
      const auto tab = line.find('\t');
      const auto family = line.substr(0, tab);
      const auto event = line.substr(tab + 1);
      auto it = std::ranges::find_if(names, [&](const auto& f) { return f.first == family; });
      if (it == names.end()) it = names.insert(names.end(), {family, {}});
      if (std::ranges::find(it->second, event) == it->second.end()) it->second.push_back(event);
    };
    std::string merged;
    if (rank == 0) {
      std::istringstream in(all);
      for (std::string line; std::getline(in, line);) add(line);
      for (const auto& [family, events] : names)
        for (const auto& event : events) merged += family + '\t' + event + '\n';
      names.clear();
    }
    int merged_len = static_cast<int>(merged.size());
    MPI_Bcast(&merged_len, 1, MPI_INT, 0, comm);
    merged.resize(static_cast<std::size_t>(merged_len));
    MPI_Bcast(merged.data(), merged_len, MPI_CHAR, 0, comm);

    std::istringstream in(merged);
    for (std::string line; std::getline(in, line);) add(line);
    return names;
  }

  std::tuple<Duration, Duration, Duration> meanMinMaxTime(MPI_Comm comm, const Event& event) const
  {
    auto val = event.total_time.count();
    std::size_t mean{};
    std::size_t min{};
    std::size_t max{};

    // Use the standard MPI types for size_t
    static_assert(sizeof(std::size_t) == sizeof(unsigned long), "size_t must be unsigned long");
    MPI_Allreduce(&val, &mean, 1, MPI_UNSIGNED_LONG, MPI_SUM, comm);
    MPI_Allreduce(&val, &min, 1, MPI_UNSIGNED_LONG, MPI_MIN, comm);
    MPI_Allreduce(&val, &max, 1, MPI_UNSIGNED_LONG, MPI_MAX, comm);

    int size = 0;
    MPI_Comm_size(comm, &size);
    mean /= size;

    return {Duration(mean), Duration(min), Duration(max)};
  }

  // @brief Returns the number of digits of an integer-type number.
  template <class T>
  int num_digits(T number) const
  {
    int digits = 0;
    if (number < 0) digits = 1;
    while (number) {
      number /= 10;
      digits++;
    }
    return digits;
  }

  // Storage for families with stable pointers (deque never invalidates pointers to existing elements)
  std::deque<Family> families;

  bool phase_barriers_ = false;                          ///< see set_phase_barriers()
  std::vector<std::pair<std::string, double>> stats_;    ///< see set_stat(), in the order of the first call
};

/**
 * @brief Setup loggers for MPI parallel programs.
 *
 * This function configures logging in an MPI environment by initializing the logger namespace
 * with the current MPI rank and processing command-line arguments for log level configuration.
 *
 * @param rank The MPI rank of the current process
 * @param argc Reference to argument count (may be modified by argument parsing)
 * @param argv Reference to argument array (may be modified by argument parsing)
 *
 * @note This function should be called early in main() after MPI_Init() but before
 *       any logging operations.
 *
 * ### Usage Example:
 * @code{.cpp}
 * int main(int argc, char** argv) {
 *   MPI_Init(&argc, &argv);
 *
 *   int rank;
 *   MPI_Comm_rank(MPI_COMM_WORLD, &rank);
 *
 *   setup_loggers(rank, argc, argv);
 *
 *   // Now you can use logging
 *   logger::info("This only appears on rank 0");
 *   logger::info_all("This appears on all ranks with rank number");
 *
 *   MPI_Finalize();
 * }
 * @endcode
 *
 * ### Command Line Log Level Control:
 * You can control log levels via command line arguments:
 * @code{.bash}
 * # Set log level via environment variable
 * LOG_LEVEL=debug ./myprogram
 *
 * # Or via command line argument
 * ./myprogram --log-level=debug
 * @endcode
 */
inline void setup_loggers(int rank, int& argc, char**& argv)
{
  // Initialize the logger with the MPI rank
  logger::init(rank);

  // Process command line arguments for log level
  for (int i = 1; i < argc; ++i) {
    std::string arg(argv[i]);
    if (arg.find("--log-level=") == 0) {
      std::string level_str = arg.substr(12);
      if (level_str == "trace") logger::set_level(logger::Level::trace);
      else if (level_str == "debug") logger::set_level(logger::Level::debug);
      else if (level_str == "info") logger::set_level(logger::Level::info);
      else if (level_str == "warn") logger::set_level(logger::Level::warn);
      else if (level_str == "error") logger::set_level(logger::Level::error);
      else if (level_str == "off") logger::set_level(logger::Level::off);

      // Remove this argument from argv
      for (int j = i; j < argc - 1; ++j) argv[j] = argv[j + 1];
      argc--;
      i--; // Check this position again
    }
  }
}

/** @} */ // End of Logging group
