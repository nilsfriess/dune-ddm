#pragma once

#include <cstdint>

namespace ddm {
/** The owner and the global id of a local index, see Communication.
 *
 *  Every rank describes each of its local indices by one CommunicationNodes. Indices on different ranks with the same
 *  `gid` are copies of the same global index, and all ranks must agree on its owner.
 *
 *  @ingroup parallel
 */
struct CommunicationNodes {
  int rank;         ///< the MPI rank of the owner of the index
  std::int64_t gid; ///< the globally unique id of the index
};
} // namespace ddm
