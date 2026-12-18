#pragma once
#include <cstdint>

namespace ddm {
/// The integer type of all indices and sizes: 32 bits, or 64 bits if `DDM_INDEX_64` is defined.
/// @ingroup linalg
#ifdef DDM_INDEX_64
using Index = std::int64_t;
#else
using Index = std::int32_t;
#endif
} // namespace ddm
