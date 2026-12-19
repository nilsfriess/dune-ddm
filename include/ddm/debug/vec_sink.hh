#pragma once

#include "ddm/vec/vec.hh"

#include <functional>
#include <string_view>

namespace ddm::debug {
/// The function and the debug rank of the installed sink, see VecSink
template <class T>
struct VecSinkImpl {
  int debug_rank = 0;
  std::function<void(std::string_view name, const Vec<T>& v)> f = nullptr;
};

/// The installed sink. It is a static variable in a function template, so it is the same object in all translation
/// units.
template <class T>
VecSinkImpl<T>& vec_sink_impl()
{
  static VecSinkImpl<T> sink;
  return sink;
}

/// The rank whose subdomain vectors are passed to the sink, or -1 if no sink is installed
/// @ingroup utilities
template <class T>
int vec_sink_debug_rank()
{
  auto& sink = vec_sink_impl<T>();
  if (sink.f) return sink.debug_rank;
  else return -1;
}

/// Passes `v` to the sink under the name `name`. Does nothing if no sink is installed.
/// @ingroup utilities
template <class T>
void add_vec_to_sink(std::string_view name, const Vec<T>& v)
{
  auto& sink = vec_sink_impl<T>();
  if (sink.f) sink.f(name, v);
}

/// Whether a sink is installed
/// @ingroup utilities
template <class T>
bool has_vec_sink()
{
  return static_cast<bool>(vec_sink_impl<T>().f);
}

/** Lets library code pass vectors to main() for debugging, e.g. to visualise them.
 *
 *  This makes vectors visible that are set up inside a preconditioner and as such are not accessible from main().
 *  Since solvers and preconditioners are configured at runtime, getters for these vectors would be inconvenient or
 *  impossible to write. Without a sink, the calls in the library cost essentially nothing.
 *
 *  main() creates a VecSink, which installs its function as the sink until the VecSink is destroyed. Library code calls
 *  add_vec_to_sink(), which does nothing without a sink. has_vec_sink() checks whether a sink is installed, so that the
 *  library can skip preparations that are only needed to visualise a vector.
 *
 *  Usually, the vectors passed to the sink have the same layout as the solution vector, so main() can write them the
 *  same way. A vector on the overlapping subdomains is typically copied, zeroed on all ranks but the debug rank (see
 *  vec_sink_debug_rank()), summed over the ranks with the communication of the overlapping index set, and then its
 *  first n_original entries are copied to a vector on the non-overlapping index set. See schwarz.hh for an example.
 *  This preparation is usually collective, so the sink must exist either on all ranks or on none.
 *
 *  Example in main:
 *  \code{.cpp}
 *    std::deque<std::vector<double>> data; // the VTKWriter keeps references, a deque does not move its elements
 *    Dune::VTKWriter writer(gv);
 *    ddm::debug::VecSink<double> sink(0, [&](std::string_view name, const ddm::Vec<double>& v) {
 *      const auto view = v.host_view(ddm::read);
 *      writer.addVertexData(data.emplace_back(view.begin(), view.end()), std::string(name));
 *    });
 *    auto P = ddm::create_prec<double>(config, A); // passes its vectors to the sink during setup
 *    writer.write("debug");
 *  \endcode
 *
 *  Example in library code:
 *  \code{.cpp}
 *    if (debug::has_vec_sink<T>()) debug::add_vec_to_sink("pou", pou);
 *  \endcode
 *
 *  @ingroup utilities
 */
template <class T>
class VecSink {
public:
  /// Installs `f` as the sink. `debug_rank` is the rank whose subdomain vectors are passed to it.
  explicit VecSink(int debug_rank, std::function<void(std::string_view name, const Vec<T>& v)>&& f)
  {
    vec_sink_impl<T>().f = std::move(f);
    vec_sink_impl<T>().debug_rank = debug_rank;
  }
  /// Uninstalls the sink
  ~VecSink() { vec_sink_impl<T>().f = nullptr; }
  VecSink(const VecSink&) = delete;
  VecSink& operator=(const VecSink&) = delete;
};
} // namespace ddm::debug
