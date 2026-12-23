#pragma once

// Helpers for using PETSc with dune-ddm. Only available if dune-ddm was built with PETSc (DUNE_DDM_HAVE_PETSC).

#include "ddm/check.hh"
#include "ddm/logger.hh"

#include <dune/common/parametertree.hh>
#include <format>
#include <string_view>
#include <utility>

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

/** Owns a PETSc object and destroys it with `destroy`, e.g. `PetscHandle<::Mat, MatDestroy>`. It converts to the object,
 *  so it can be passed to PETSc functions, and ptr() is for the functions that create or replace it.
 *
 *  An object that is still alive after PetscFinalize() is leaked, destroying it would crash.
 *
 *  @ingroup utilities
 */
template <class Object, PetscErrorCode (*destroy)(Object*)>
class PetscHandle {
public:
  PetscHandle() = default;
  PetscHandle(PetscHandle&& other) noexcept
      : object_(std::exchange(other.object_, nullptr))
  {
  }
  PetscHandle& operator=(PetscHandle&& other) noexcept
  {
    std::swap(object_, other.object_);
    return *this;
  }
  PetscHandle(const PetscHandle&) = delete;
  PetscHandle& operator=(const PetscHandle&) = delete;

  ~PetscHandle()
  {
    PetscBool finalized = PETSC_TRUE;
    if (!object_ || PetscFinalized(&finalized) != PETSC_SUCCESS || finalized) return;
    // A destructor must not throw, so errors are only logged
    if (const auto ierr = destroy(&object_); ierr != PETSC_SUCCESS) logger::error_all("petsc: destroying an object failed with error code {}", static_cast<int>(ierr));
  }

  /// The object, `nullptr` if there is none
  operator Object() const
  {
    return object_;
  }

  /// Destroys the object, if there is one
  void reset()
  {
    DDM_PETSC_CALL(destroy(&object_));
  }

  /// The address of the object, for the PETSc functions that create it
  Object* ptr()
  {
    return &object_;
  }

private:
  Object object_ = nullptr;
};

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
