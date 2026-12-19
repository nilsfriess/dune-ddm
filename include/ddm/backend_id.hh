#pragma once

#include <cstdint>
#include <string_view>

namespace ddm {
/** Identifies the data layout and memory space of an object.
 *
 *  Objects can only be combined (e.g. in LocalMat::mv()) if their backends match, which lets an implementation
 *  `static_cast` its arguments to its own concrete types.
 *
 *  @ingroup linalg
 */
enum class BackendId : std::uint8_t {
  istl ///< DUNE-ISTL containers in host memory
};

/// The name of `backend`, as used in error messages
/// @ingroup linalg
constexpr std::string_view to_string(BackendId backend)
{
  switch (backend) {
    case BackendId::istl: return "istl";
  }
  return "unknown";
}
} // namespace ddm
