#include "ddm/eigensolver/eigensolver.hh"
#include "ddm/impl/eigensolver/lanczos.hh"
#include "ddm/impl/eigensolver/spectra.hh"
#include "ddm/impl/mat/istlmat.hh"
#include "ddm/impl/multivec/istlmultivec.hh"
#include "ddm/impl/prec/cholmod.hh"
#include "ddm/impl/prec/ilu_istl.hh"
#include "ddm/impl/prec/jacobiprec.hh"
#include "ddm/impl/prec/noneprec.hh"
#include "ddm/impl/prec/pardiso.hh"
#ifdef DUNE_DDM_HAVE_PETSC
#include "ddm/impl/prec/coarse_solver_petsc.hh"
#include "ddm/impl/prec/petsc.hh"
#endif
#include "ddm/impl/prec/schwarz.hh"
#include "ddm/impl/prec/strumpack.hh"
#include "ddm/impl/prec/two_level_schwarz.hh"
#include "ddm/impl/prec/umfpack.hh"
#include "ddm/impl/solver/direct.hh"
#include "ddm/impl/solver/gmres.hh"
#include "ddm/logger.hh"
#include "ddm/registry.hh"

#include <complex>
#include <dune/common/parametertree.hh>
#include <memory>
#include <mutex>
#include <string>
#include <type_traits>
#include <utility>

namespace ddm {
namespace {
std::string& default_package()
{
  static std::string package;
  return package;
}

template <class T>
void register_all()
{
  // Register vectors
  register_vec<T>("istl", [](const Dune::ParameterTree&, Index n) { return std::make_unique<IstlMultiVec<T>>(n, 1); });

  // Register matrices
  register_local_mat<T>("istl", [](const Dune::ParameterTree& config, const Pattern& pattern) { return std::make_shared<IstlMat<T>>(config, pattern); });

  // Register preconditioners
  register_prec<T>("none", [](const Dune::ParameterTree& config, std::shared_ptr<const Mat<T>> A) { return std::make_shared<NonePrec<T>>(config, std::move(A)); });
  register_prec<T>("jacobi", [](const Dune::ParameterTree& config, std::shared_ptr<const Mat<T>> A) { return std::make_shared<JacobiPrec<T>>(config, std::move(A)); });
  register_prec<T>("ilu", BackendId::istl, [](const Dune::ParameterTree& config, std::shared_ptr<const Mat<T>> A) { return std::make_shared<IstlILUPrec<T>>(config, std::move(A)); });
  register_prec<T>("umfpack", BackendId::istl, [](const Dune::ParameterTree& config, std::shared_ptr<const Mat<T>> A) { return std::make_shared<UMFPACKPrec<T>>(config, std::move(A)); });
  register_prec<T>("cholmod", BackendId::istl, [](const Dune::ParameterTree& config, std::shared_ptr<const Mat<T>> A) { return std::make_shared<CholmodPrec<T>>(config, std::move(A)); });
#ifdef DUNE_DDM_HAVE_STRUMPACK
  register_prec<T>("strumpack", BackendId::istl, [](const Dune::ParameterTree& config, std::shared_ptr<const Mat<T>> A) { return std::make_shared<StrumpackPrec<T>>(config, std::move(A)); });
#endif
#ifdef DUNE_DDM_HAVE_PETSC
  // PETSc is built for one scalar type
  if constexpr (std::is_same_v<T, PetscScalar>)
    register_prec<T>("petsc", [](const Dune::ParameterTree& config, std::shared_ptr<const Mat<T>> A) { return std::make_shared<PetscPrec<T>>(config, std::move(A)); });
#endif
#ifdef DUNE_DDM_HAVE_MKL_PARDISO
  register_prec<T>("pardiso", BackendId::istl, [](const Dune::ParameterTree& config, std::shared_ptr<const Mat<T>> A) { return std::make_shared<PardisoLU<T>>(config, std::move(A)); });
  register_prec<T>("pardiso_cholesky", BackendId::istl, [](const Dune::ParameterTree& config, std::shared_ptr<const Mat<T>> A) { return std::make_shared<PardisoCholesky<T>>(config, std::move(A)); });
#endif
  // The default LU and Cholesky factorizations of each backend, for exact solves of subproblems (see
  // create_subproblem_solver() and set_default_direct_solver())
  register_prec<T>("lu", BackendId::istl, [](const Dune::ParameterTree& config, std::shared_ptr<const Mat<T>> A) -> std::shared_ptr<Prec<T>> {
    [[maybe_unused]] const auto& package = default_direct_solver();
#ifdef DUNE_DDM_HAVE_MKL_PARDISO
    if (package == "pardiso") return std::make_shared<PardisoLU<T>>(config, std::move(A));
#endif
#ifdef DUNE_DDM_HAVE_STRUMPACK
    // UMFPACK has no float
    if (package == "strumpack" || (std::is_same_v<T, float> && package != "umfpack")) return std::make_shared<StrumpackPrec<T>>(config, std::move(A));
#endif
    return std::make_shared<UMFPACKPrec<T>>(config, std::move(A));
  });
  register_prec<T>("cholesky", BackendId::istl, [](const Dune::ParameterTree& config, std::shared_ptr<const Mat<T>> A) -> std::shared_ptr<Prec<T>> {
#ifdef DUNE_DDM_HAVE_MKL_PARDISO
    if (default_direct_solver() == "pardiso") return std::make_shared<PardisoCholesky<T>>(config, std::move(A));
#endif
    return std::make_shared<CholmodPrec<T>>(config, std::move(A));
  });
  register_prec<T>("schwarz", [](const Dune::ParameterTree& config, std::shared_ptr<const Mat<T>> A) { return std::make_shared<SchwarzPrec<T>>(config, std::move(A)); });
  register_prec<T>("tlschwarz", [](const Dune::ParameterTree& config, std::shared_ptr<const Mat<T>> A) { return std::make_shared<TwoLevelSchwarzPrec<T>>(config, std::move(A)); });

  // Register coarse solvers
  register_coarse_solver<T>("rank0",
                            [](const Dune::ParameterTree& config, MPI_Comm comm, const CoarseRows<T>& rows, const Mat<T>& A) { return std::make_unique<Rank0CoarseSolver<T>>(config, comm, rows, A); });
#ifdef DUNE_DDM_HAVE_PETSC
  if constexpr (std::is_same_v<T, PetscScalar>)
    register_coarse_solver<T>("petsc", [](const Dune::ParameterTree& config, MPI_Comm comm, const CoarseRows<T>& rows, const Mat<T>& A) {
      return std::make_unique<PetscCoarseSolver<T>>(config, comm, rows, A.hermitian());
    });
#endif

  // Register solvers
  register_solver<T>(
      "gmres", [](const Dune::ParameterTree& config, std::shared_ptr<const Mat<T>> A, std::shared_ptr<Prec<T>> P) { return std::make_shared<GMResSolver<T>>(config, std::move(A), std::move(P)); });
  register_solver<T>("fgmres", [](const Dune::ParameterTree& config, std::shared_ptr<const Mat<T>> A, std::shared_ptr<Prec<T>> P) {
    return std::make_shared<GMResSolver<T>>(config, std::move(A), std::move(P), /*flexible=*/true);
  });
  register_solver<T>(
      "direct", [](const Dune::ParameterTree& config, std::shared_ptr<const Mat<T>> A, std::shared_ptr<Prec<T>> P) { return std::make_shared<DirectSolver<T>>(config, std::move(A), std::move(P)); });

  // Register eigensolvers
  register_eigensolver<T>("lanczos", [](const Dune::ParameterTree& config, std::shared_ptr<const LocalMat<T>> A, std::shared_ptr<const LocalMat<T>> B) {
    return std::make_shared<LanczosEigensolver<T>>(config, std::move(A), std::move(B));
  });
#ifdef DUNE_DDM_HAVE_SPECTRA
  register_eigensolver<T>("spectra", [](const Dune::ParameterTree& config, std::shared_ptr<const LocalMat<T>> A, std::shared_ptr<const LocalMat<T>> B) {
    return std::make_shared<SpectraEigensolver<T>>(config, std::move(A), std::move(B));
  });
#endif
}

// The logger report needs the same events on all ranks, in the same order. Objects that only exist on some ranks (e.g.
// the coarse matrix and its solver on rank 0) would register their events only there, so all events of the library
// are registered here, on every rank. The objects then only look them up.
void register_events()
{
  auto& logger = Logger::get();
  for (const auto* event : {"apply"}) logger.registerOrGetEvent("Mat", event);
  for (const auto* event : {"solve"}) logger.registerOrGetEvent("GMRES", event);
  for (const auto* event : {"factorize", "solve"}) logger.registerOrGetEvent("UMFPACK", event);
  for (const auto* event : {"factorize", "solve", "solve_multi"}) logger.registerOrGetEvent("CHOLMOD", event);
#ifdef DUNE_DDM_HAVE_STRUMPACK
  for (const auto* event : {"factorize", "solve", "solve_multi"}) logger.registerOrGetEvent("STRUMPACK", event);
#endif
#ifdef DUNE_DDM_HAVE_MKL_PARDISO
  for (const auto* event : {"factorize", "solve", "solve_multi"}) logger.registerOrGetEvent("PARDISO", event);
#endif
#ifdef DUNE_DDM_HAVE_PETSC
  for (const auto* event : {"setup", "apply", "vectors", "convert"}) logger.registerOrGetEvent("PETSc", event);
#endif
  for (const auto* event : {"apply"}) logger.registerOrGetEvent("ILU", event);
  for (const auto* event : {"coarse space", "apply"}) logger.registerOrGetEvent("Two-level Schwarz", event);
  for (const auto* event : {"setup", "apply", "coarse solve", "rows", "gather", "assemble", "factorize"}) logger.registerOrGetEvent("Coarse correction", event);
  for (const auto* event : {"exchange", "matrix"}) logger.registerOrGetEvent("Neumann", event);
  for (const auto* event : {"solve"}) logger.registerOrGetEvent("Eigensolver", event);
  for (const auto* event : {"operator", "orthonormalize", "restart"}) logger.registerOrGetEvent("Lanczos", event);
  for (const auto* event : {"project", "project transposed"}) logger.registerOrGetEvent("Harmonic space", event);
  for (const auto* event : {"spmm", "dot"}) logger.registerOrGetEvent("Harmonic basis", event);
}
} // namespace

void set_default_direct_solver(std::string package)
{
  bool available = package.empty() || package == "umfpack" || package == "cholmod";
#ifdef DUNE_DDM_HAVE_STRUMPACK
  available = available || package == "strumpack";
#endif
#ifdef DUNE_DDM_HAVE_MKL_PARDISO
  available = available || package == "pardiso";
#endif
  DDM_CHECK(available, "set_default_direct_solver: `{}` is not one of umfpack, cholmod, strumpack and pardiso, or dune-ddm was built without it", package);
  default_package() = std::move(package);
}

const std::string& default_direct_solver()
{
  return default_package();
}

void initialize()
{
  static std::once_flag flag;
  std::call_once(flag, [] {
    register_events();
    register_all<float>();
    register_all<double>();
    register_all<std::complex<double>>();
  });
}
} // namespace ddm
