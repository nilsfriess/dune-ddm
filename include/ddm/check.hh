#pragma once

#include <cstdlib>
#include <dune/common/exceptions.hh>
#include <format>
#include <iostream>
#include <utility>

namespace ddm::detail {
[[noreturn]] inline void todo_impl(const char* file, int line, const char* message)
{
  std::cerr << file << ":" << line << ": TODO: " << message << std::endl;
  std::abort();
}

template <class... Args>
inline void assert_impl(const char* file, int line, bool condition, std::format_string<Args...> fmt, Args&&... args)
{
  if (!condition) [[unlikely]] {
    std::cerr << file << ":" << line << ": CHECK failed: " << std::format(fmt, std::forward<Args>(args)...) << std::endl;
    std::abort();
  }
}

template <class... Args>
inline void check_impl(const char* file, int line, bool condition, std::format_string<Args...> fmt, Args&&... args)
{
  if (!condition) [[unlikely]]
    DUNE_THROW(Dune::InvalidStateException, "\n") << file << ":" << line << ": CHECK failed: " << std::format(fmt, std::forward<Args>(args)...);
}

template <class... Ts>
constexpr void ignore_unused(Ts&&...) noexcept
{
}
} // namespace ddm::detail

#define TODO(message, ...)                                                                                                                                                                             \
  do {                                                                                                                                                                                                 \
    ::ddm::detail::todo_impl(__FILE__, __LINE__, message);                                                                                                                                             \
    ::ddm::detail::ignore_unused(__VA_ARGS__);                                                                                                                                                         \
  } while (0)

/** Checks an assertion that reveals a bug in the library if it fails. Prints the message, formatted with std::format(),
 *  and calls std::abort() if `cond` is false.
 *
 *  @ingroup utilities
 */
#define DDM_ASSERT(cond, ...) ::ddm::detail::assert_impl(__FILE__, __LINE__, (cond), __VA_ARGS__)

/** Checks for an error that the caller can make. Throws a Dune::InvalidStateException with the message, formatted with
 *  std::format(), if `cond` is false.
 *
 *  @ingroup utilities
 */
#define DDM_CHECK(cond, ...) ::ddm::detail::check_impl(__FILE__, __LINE__, (cond), __VA_ARGS__)
