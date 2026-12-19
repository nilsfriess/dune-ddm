#pragma once

// Helpers for using PETSc with dune-ddm. Only available if dune-ddm was built with PETSc (DUNE_DDM_HAVE_PETSC).

#include "ddm/check.hh"

#include <dune/common/parametertree.hh>
#include <format>
#include <string_view>

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wcast-qual"
#include <petscsys.h>
#pragma GCC diagnostic pop

namespace ddm {
namespace detail {
/// Throws if `ierr`, the result of the PETSc call `call`, is an error. PETSc has printed its traceback by then.
inline void petsc_check(PetscErrorCode ierr, std::string_view call)
{
  DDM_CHECK(ierr == PETSC_SUCCESS, "petsc: {} failed with error code {}", call, static_cast<int>(ierr));
}
} // namespace detail

/// Calls a PETSc function and throws if it returns an error
/// @ingroup utilities
#define DDM_PETSC_CALL(...) ::ddm::detail::petsc_check(__VA_ARGS__, #__VA_ARGS__)

/** Adds every key `key` of `options` as the option `-<prefix><key>` to PETSc's global options database.
 *
 *  The keys are written without the leading `-`, e.g. `pc_type = lu`. An empty value gives an option without a value,
 *  e.g. `log_view =` in an ini file or `-petsc.log_view ""` on the command line of an example. Can be called before
 *  PetscInitialize(), which then uses the options.
 *
 *  @ingroup utilities
 */
inline void set_petsc_options(const Dune::ParameterTree& options, std::string_view prefix = "")
{
  DDM_CHECK(options.getSubKeys().empty(), "petsc: the PETSc options must not contain subtrees");
  for (const auto& key : options.getValueKeys()) {
    const auto& value = options[key];
    DDM_PETSC_CALL(PetscOptionsSetValue(nullptr, std::format("-{}{}", prefix, key).c_str(), value.empty() ? nullptr : value.c_str()));
  }
}
} // namespace ddm
