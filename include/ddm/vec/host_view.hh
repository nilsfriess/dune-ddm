#pragma once

namespace ddm {
/// @addtogroup linalg
/// @{

/** How a host view (see MultiVec::host_view() and Vec::host_view()) accesses the data.
 *
 *  For backends that keep their data in device memory, this decides what has to be copied.
 */
enum class Access {
  read,      ///< copies the data to the host
  write,     ///< copies the data back to the device on release
  read_write ///< does both
};

/// Tag type of #read
struct read_t {};
/// Tag type of #write
struct write_t {};
/// Tag type of #read_write
struct read_write_t {};

/// Selects a read-only host view at compile time, so that the view is const
inline constexpr read_t read{};
/// Selects a write-only host view: the previous contents are not loaded, so every entry must be overwritten
inline constexpr write_t write{};
/// Selects a host view for reading and writing
inline constexpr read_write_t read_write{};

/// @}
} // namespace ddm
