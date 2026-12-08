// Stokes flow in 2D with a high-contrast viscosity mu:
//
//   -div(2 mu eps(u)) + grad p = f,   div u = 0   on (0, 1)^2,   u = 0 on the boundary,
//
// with the symmetric gradient eps(u) = (grad u + grad u^T) / 2. The velocity uses Q2 elements, the pressure is constant
// on every element (P0), on a structured grid of squares. This pair is inf-sup stable.
//
// Velocity and pressure form one function space, with all velocity dofs before the pressure dofs, and one matrix
//
//   K = [ A  B^T ]   A from (2 mu eps(u), eps(v)),
//       [ B  0   ]   B from -(q, div u).
//
// With problem.gamma = gamma > 0 (default 0), the velocity block is augmented (augmented Lagrangian method):
//
//   A_gamma = A + gamma B^T W^{-1} B,   W from (p / mu, q).
//
// For P0, W is diagonal with W_K = |K| / mu_K on the element K, so the new term gamma (mu P div u, P div v), with the
// L2 projection P onto P0, is an integral over one element too. Since B u = 0, it does not change the solution, but it
// makes the Schur complement B A_gamma^{-1} B^T spectrally close to W / (1 + gamma).
//
// Every term is an integral over one element, so, unlike the DG examples ex2 and ex3, the function space does not need
// UGGrid's ghost elements: as in ex0, every rank only has its own elements. K has the constant pressure in its kernel:
// the pressure is only determined up to a constant. After the solve, it is shifted to mean zero.
//
// The problem (option problem.type) is one of
// - inclusions (default): four square inclusions with viscosity problem.contrast (default 1e3) and density 1 in a
//   background with viscosity 1 and density 0. Gravity pulls them down: f = (0, -density). The inclusions have
//   half-width 0.12 and their centres at (0.3, 0.3), (0.3, 0.7), (0.7, 0.3) and (0.7, 0.7). Viscosity and density are
//   constant on every element, with their values at its centre.
// - manufactured: mu = 1 and the exact solution u = curl psi = (d psi / dy, -d psi / dx) with
//   psi = sin^2(pi x) sin^2(pi y), and p = cos(pi x) + cos(pi y). The L2 errors of velocity and pressure are printed.
//
// The system can be solved
// - with a direct solver on one rank. UMFPACK cannot factorise the singular matrix K, so problem.pin_pressure fixes one
//   pressure dof to zero:
//
//     ./ex7 -problem.pin_pressure true -prec.type lu -solver.type direct
//
// - with GMRES and the block preconditioner (prec.type block_triangular, see BlockTriangularPrec). It is built from the
//   preconditioning matrix
//
//     P_gamma = [ A_gamma  B^T              ]
//               [ B        -W / (1 + gamma) ]
//
//   which is assembled with a second grid operator. The lower variant (the default) applies z_u = S_u r_u and then
//   z_p = -(1 + gamma) W^{-1} (r_p - B z_u). S_u is an exact solve with A_gamma (one rank only) or one application of a
//   preconditioner for it, e.g. two-level Schwarz with MS-GFEM. W is diagonal, so Jacobi is exact for the pressure
//   block. K does not need to be pinned: its right-hand side lies in its range, and GMRES converges to one of the
//   solutions.
//
//     ./ex7 -problem.gamma 10 -prec.type block_triangular -prec.field1_prec.type jacobi -solver.verbosity 1
//
// - with problem.elliptic true, only the velocity block is solved, A_gamma u = f, with the pressure zero. This is the
//   problem a block preconditioner has to solve for the velocity (and, for large gamma, the penalty method for Stokes).
//   A_gamma is a linear elasticity operator: on a subdomain without Dirichlet dofs, its Neumann matrix has the three
//   rigid body motions in its kernel, so the MS-GFEM eigenproblem has three zero eigenvalues there:
//
//     mpirun -np 4 ./ex7 -problem.elliptic true -problem.gamma 10 -prec.type tlschwarz -prec.coarse_space_type msgfem
//         -prec.fine.variant restricted -prec.coarse_mode deflated -prec.fine.local_subdomains 4
//         -prec.coarse_space.eigensolver.print_eigenvalues true -solver.verbosity 1
//
// - with two-level Schwarz and MS-GFEM on the whole system. Built from K_gamma itself, this does not work: the Neumann
//   matrices of K_gamma are indefinite, so they define no energy for the MS-GFEM eigenproblem (the eigensolvers break
//   down), and even with the energy below, the method stalls for large gamma. With problem.prec_matrix true, the
//   preconditioner is built from P_gamma instead (FGMRES still solves K_gamma), which works even with the Neumann
//   matrices of P_gamma. With problem.energy true, the block-diagonal energy diag(A_gamma, W / (1 + gamma)) is attached
//   to the matrix of the preconditioner (see Mat::attach_symmetric_matrix()): the coarse space then consists of discrete
//   harmonic functions of that matrix, measured in this energy, which needs fewer iterations for large gamma:
//
//     mpirun -np 4 ./ex7 -problem.gamma 10 -problem.prec_matrix true -problem.energy true -prec.type tlschwarz
//         -prec.coarse_space_type msgfem -prec.fine.variant restricted -prec.coarse_mode deflated
//         -prec.fine.local_subdomains 4 -prec.coarse_space.eigensolver.type lanczos
//         -prec.coarse_space.eigensolver.threshold 4 -solver.type fgmres -solver.verbosity 1
//
// The options are read from the ini files in -config and the command line, see read_config() in run.hh.
// examples/ini/ex7.ini solves the inclusions problem in parallel with the block preconditioner and MS-GFEM for the
// velocity block:
//
//   mpirun -np 8 ./ex7 -config examples/ini/ex7.ini
//
// With output.json, the configuration, the iteration count and the timings of all ranks are written to that file. The
// solution, the viscosity and the rank of each element are written to ex7.vtu (unless output.vtk is false).

#include "examples/assembly.hh"
#include "examples/pdelab_communication.hh"
#include "examples/run.hh"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <ddm/check.hh>
#include <ddm/index.hh>
#include <ddm/logger.hh>
#include <ddm/mat/block.hh>
#include <ddm/prec/prec.hh>
#include <ddm/solver/solver.hh>
#include <ddm/vec/vec.hh>
#include <dune/common/fvector.hh>
#include <dune/common/hybridutilities.hh>
#include <dune/common/parallel/mpihelper.hh>
#include <dune/common/parametertree.hh>
#include <dune/common/rangeutilities.hh>
#include <dune/geometry/referenceelements.hh>
#include <dune/grid/common/partitionset.hh>
#include <dune/grid/io/file/vtk/vtkwriter.hh>
#include <dune/grid/uggrid.hh>
#include <dune/grid/utility/parmetisgridpartitioner.hh>
#include <dune/grid/utility/structuredgridfactory.hh>
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#include <dune/pdelab.hh>
#pragma GCC diagnostic pop
#include <exception>
#include <format>
#include <memory>
#include <numbers>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace {
constexpr int dim = 2;
using Point = Dune::FieldVector<double, dim>;

// Viscosity, force and (for the manufactured problem) exact solution, see the comment at the top of the file
class Problem {
public:
  explicit Problem(const Dune::ParameterTree& config)
      : type_(config.get("type", std::string("inclusions")))
      , contrast_(config.get("contrast", 1e3))
  {
    DDM_CHECK(type_ == "inclusions" || type_ == "manufactured", "ex7: unknown problem.type '{}', expected 'inclusions' or 'manufactured'", type_);
  }

  bool manufactured() const { return type_ == "manufactured"; }

  // The viscosity, constant on the element e
  template <class E>
  double mu(const E& e) const
  {
    return manufactured() ? 1.0 : 1.0 + (contrast_ - 1.0) * inclusion(e.geometry().center());
  }

  // The force at the point local of the element e
  template <class E>
  Point f(const E& e, const Point& local) const
  {
    if (!manufactured()) return {0.0, -inclusion(e.geometry().center())};

    // f = -div(2 eps(u)) + grad p = -Laplace(u) + grad p, since div u = 0. With s(t) = sin^2(pi t) and its derivatives
    // s1, s2, s3, u = (s(x) s1(y), -s1(x) s(y)).
    const auto x = e.geometry().global(local);
    const auto [s_x, s1_x, s2_x, s3_x] = s_and_derivatives(x[0]);
    const auto [s_y, s1_y, s2_y, s3_y] = s_and_derivatives(x[1]);
    const double laplace_u0 = s2_x * s1_y + s_x * s3_y;
    const double laplace_u1 = -(s3_x * s_y + s1_x * s2_y);
    const double pi = std::numbers::pi;
    return {-laplace_u0 - pi * std::sin(pi * x[0]), -laplace_u1 - pi * std::sin(pi * x[1])};
  }

  // The exact solution of the manufactured problem
  static Point u_exact(const Point& x)
  {
    const auto [s_x, s1_x, s2_x, s3_x] = s_and_derivatives(x[0]);
    const auto [s_y, s1_y, s2_y, s3_y] = s_and_derivatives(x[1]);
    return {s_x * s1_y, -s1_x * s_y};
  }

  static double p_exact(const Point& x)
  {
    const double pi = std::numbers::pi;
    return std::cos(pi * x[0]) + std::cos(pi * x[1]);
  }

  // 1 inside of the inclusions, 0 outside
  static double inclusion(const Point& x)
  {
    bool inside = true;
    for (int i = 0; i < dim; ++i) inside = inside && std::min(std::abs(x[i] - 0.3), std::abs(x[i] - 0.7)) < 0.12;
    return inside ? 1.0 : 0.0;
  }

private:
  // s(t) = sin^2(pi t) and its first three derivatives
  static std::array<double, 4> s_and_derivatives(double t)
  {
    const double pi = std::numbers::pi;
    const double sin = std::sin(pi * t);
    return {sin * sin, pi * std::sin(2 * pi * t), 2 * pi * pi * std::cos(2 * pi * t), -4 * pi * pi * pi * std::sin(2 * pi * t)};
  }

  std::string type_;
  double contrast_;
};

// The matrix StokesOperator assembles: the system K_gamma, the preconditioning matrix P_gamma of the block
// preconditioner, or the block-diagonal energy diag(A_gamma, W / (1 + gamma)) (see the comment at the top of the file)
enum class StokesMatrix { system, preconditioner, energy };

/** The local operator of the Stokes equations on one element K, for the function space (velocity, pressure) with Q2
 *  velocity and P0 pressure. Its bilinear form is
 *
 *    (2 mu eps(u), eps(v)) + gamma (mu P div u, P div v) - (p, div v) - (q, div u) [- (p / mu, q) / (1 + gamma)],
 *
 *  with the last term only for the matrix of a block preconditioner, and its right-hand side is (f, v). The energy
 *  instead has no coupling terms -(p, div v) - (q, div u) and the last term with a plus sign. mu is constant on K. The
 *  pressure basis function of K is 1 on K, so the row of B for K is -d, with d_i = int_K div phi_i for the velocity basis
 *  functions phi_i.
 */
class StokesOperator : public Dune::PDELab::FullVolumePattern, public Dune::PDELab::LocalOperatorDefaultFlags {
public:
  enum { doPatternVolume = true };
  enum { doAlphaVolume = true };
  enum { doLambdaVolume = true };

  // gamma: the augmentation parameter, matrix: which of the three matrices the operator assembles
  StokesOperator(const Problem& problem, double gamma, StokesMatrix matrix)
      : problem_(problem)
      , gamma_(gamma)
      , matrix_(matrix)
  {
  }

  template <class EG, class LFSU, class X, class LFSV, class M>
  void jacobian_volume(const EG& eg, const LFSU& lfsu, const X&, const LFSV& lfsv, M& mat) const
  {
    const auto K = element_matrix(eg, lfsu);
    const std::size_t n = lfsu.size();
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t j = 0; j < n; ++j) mat.accumulate(lfsv, i, lfsu, j, K[i * n + j]);
  }

  // The problem is linear: the residual is K x
  template <class EG, class LFSU, class X, class LFSV, class R>
  void alpha_volume(const EG& eg, const LFSU& lfsu, const X& x, const LFSV& lfsv, R& r) const
  {
    const auto K = element_matrix(eg, lfsu);
    const std::size_t n = lfsu.size();
    for (std::size_t i = 0; i < n; ++i) {
      double sum = 0;
      for (std::size_t j = 0; j < n; ++j) sum += K[i * n + j] * x(lfsu, j);
      r.accumulate(lfsv, i, sum);
    }
  }

  // -(f, v), PDELab's residual is the bilinear form minus the right-hand side
  template <class EG, class LFSV, class R>
  void lambda_volume(const EG& eg, const LFSV& lfsv, R& r) const
  {
    const auto& velocity = lfsv.template child<0>();
    const auto& scalar = velocity.child(0); // the scalar Q2 space of each velocity component
    using Range = typename std::remove_cvref_t<decltype(scalar)>::Traits::FiniteElementType::Traits::LocalBasisType::Traits::RangeType;
    std::vector<Range> phi(scalar.size());

    const auto geo = eg.geometry();
    for (const auto& qp : Dune::PDELab::quadratureRule(geo, quadrature_order + 2)) {
      scalar.finiteElement().localBasis().evaluateFunction(qp.position(), phi);
      const auto f = problem_.f(eg.entity(), qp.position());
      const double w = qp.weight() * geo.integrationElement(qp.position());
      for (int c = 0; c < dim; ++c)
        for (std::size_t k = 0; k < scalar.size(); ++k) r.accumulate(velocity.child(c), k, -f[c] * phi[k][0] * w);
    }
  }

private:
  // Products of the gradients of two Q2 functions are of degree 4 in each direction
  static constexpr int quadrature_order = 4;

  /** The element matrix, row-major, with rows (test functions) and columns (trial functions) in the local numbering of
   *  lfs. The velocity basis function (c, k) is psi_k e_c, with the scalar basis function psi_k and the unit vector
   *  e_c, so that
   *
   *    2 eps(psi_k e_c) : eps(psi_l e_t) = delta_ct grad psi_k . grad psi_l + d psi_k / dx_t d psi_l / dx_c,
   *
   *  and div(psi_k e_c) = d psi_k / dx_c.
   */
  template <class EG, class LFS>
  std::vector<double> element_matrix(const EG& eg, const LFS& lfs) const
  {
    const auto& velocity = lfs.template child<0>();
    const auto& pressure = lfs.template child<1>();
    const auto& scalar = velocity.child(0);
    using Jacobian = typename std::remove_cvref_t<decltype(scalar)>::Traits::FiniteElementType::Traits::LocalBasisType::Traits::JacobianType;

    const std::size_t m = scalar.size();
    const std::size_t n = lfs.size();
    std::vector<double> K(n * n, 0.0);
    std::vector<Jacobian> jacobians(m);
    std::vector<Point> grad(m);
    std::vector<Point> d(m, Point(0.0)); // d[k][c] = int_K div(psi_k e_c)

    const auto geo = eg.geometry();
    const double mu = problem_.mu(eg.entity());
    for (const auto& qp : Dune::PDELab::quadratureRule(geo, quadrature_order)) {
      scalar.finiteElement().localBasis().evaluateJacobian(qp.position(), jacobians);
      const auto jac = geo.jacobianInverseTransposed(qp.position());
      for (std::size_t k = 0; k < m; ++k) {
        grad[k] = 0.0;
        jac.umv(jacobians[k][0], grad[k]);
      }

      const double w = qp.weight() * geo.integrationElement(qp.position());
      for (int c = 0; c < dim; ++c) // component of the trial function
        for (std::size_t k = 0; k < m; ++k) {
          const auto j = velocity.child(c).localIndex(k);
          for (int t = 0; t < dim; ++t) // component of the test function
            for (std::size_t l = 0; l < m; ++l) {
              const auto i = velocity.child(t).localIndex(l);
              K[i * n + j] += mu * ((c == t ? grad[k].dot(grad[l]) : 0.0) + grad[k][t] * grad[l][c]) * w;
            }
        }
      for (std::size_t k = 0; k < m; ++k) d[k].axpy(w, grad[k]);
    }

    // The row of B for K is -d and W_K = |K| / mu, so gamma B^T W^{-1} B is gamma mu / |K| d d^T on K
    const double volume = geo.volume();
    for (int c = 0; c < dim; ++c)
      for (std::size_t k = 0; k < m; ++k) {
        const auto j = velocity.child(c).localIndex(k);
        for (int t = 0; t < dim; ++t)
          for (std::size_t l = 0; l < m; ++l) K[velocity.child(t).localIndex(l) * n + j] += gamma_ * mu / volume * d[k][c] * d[l][t];
      }

    // B and B^T, except in the energy, and the pressure block
    const auto p = pressure.localIndex(0);
    if (matrix_ != StokesMatrix::energy)
      for (int c = 0; c < dim; ++c)
        for (std::size_t k = 0; k < m; ++k) {
          const auto j = velocity.child(c).localIndex(k);
          K[p * n + j] -= d[k][c];
          K[j * n + p] -= d[k][c];
        }
    if (matrix_ == StokesMatrix::preconditioner) K[p * n + p] = -volume / (mu * (1 + gamma_));
    if (matrix_ == StokesMatrix::energy) K[p * n + p] = volume / (mu * (1 + gamma_));
    return K;
  }

  const Problem& problem_;
  double gamma_;
  StokesMatrix matrix_;
};

/** The field of every dof of the composite function space gfs: the index of the child of gfs that the dof belongs to
 *  (here 0 for the velocity, 1 for the pressure), in the local numbering of the dofs, i.e. by the flat container index.
 */
template <class GFS>
std::vector<int> dof_fields(const GFS& gfs)
{
  using LFS = Dune::PDELab::LocalFunctionSpace<GFS>;
  LFS lfs(gfs);
  Dune::PDELab::LFSIndexCache<LFS> cache(lfs);
  Dune::PDELab::Backend::Vector<GFS, int> field(gfs, -1);
  for (const auto& e : elements(gfs.entitySet())) {
    lfs.bind(e);
    cache.update();
    Dune::Hybrid::forEach(Dune::range(Dune::index_constant<LFS::degree()>{}), [&](auto k) {
      const auto& child = lfs.child(k);
      for (std::size_t i = 0; i < child.size(); ++i) field[cache.containerIndex(child.localIndex(i))] = static_cast<int>(k);
    });
  }
  return {field.begin(), field.end()};
}

void run(const Dune::ParameterTree& config, const Dune::MPIHelper& helper)
{
  using RF = double;

  // Step 1: Make a grid of 32 x 32 squares on the unit square (option grid.cells) and divide it between the ranks, as in
  // ex0.
  const auto cells = config.get("grid.cells", std::array<unsigned int, dim>{32, 32});
  auto grid = Dune::StructuredGridFactory<Dune::UGGrid<dim>>::createCubeGrid({0., 0.}, {1., 1.}, cells);
  const auto gv = grid->leafGridView();
  using GV = std::remove_cvref_t<decltype(gv)>;
  auto part = Dune::ParMetisGridPartitioner<GV>::partition(gv, helper);
  grid->loadBalance(part, 0);

  // Step 2: The function space: Q2 for both velocity components, P0 for the pressure. Without blocking, the dofs of
  // (velocity, pressure) are numbered one after the other (lexicographic ordering), as assembly.hh requires. The
  // entity set contains only the elements of this rank.
  using ES = Dune::PDELab::OverlappingEntitySet<GV>;
  using VFEM = Dune::PDELab::QkLocalFiniteElementMap<ES, double, RF, 2>;
  using PFEM = Dune::PDELab::P0LocalFiniteElementMap<double, RF, dim>;
  using VBE = Dune::PDELab::ISTL::VectorBackend<>;
  using VGFS = Dune::PDELab::VectorGridFunctionSpace<ES, VFEM, dim, VBE, VBE, Dune::PDELab::ConformingDirichletConstraints>;
  using PGFS = Dune::PDELab::GridFunctionSpace<ES, PFEM, Dune::PDELab::NoConstraints, VBE>;
  using GFS = Dune::PDELab::CompositeGridFunctionSpace<VBE, Dune::PDELab::LexicographicOrderingTag, VGFS, PGFS>;

  ES es(gv);
  VFEM vfem(es);
  PFEM pfem(Dune::GeometryTypes::cube(dim));
  VGFS vgfs(es, vfem);
  vgfs.name("velocity");
  PGFS pgfs(es, pfem);
  pgfs.name("pressure");
  GFS gfs(vgfs, pgfs);

  // u = 0 on the whole boundary, no constraints for the pressure
  Dune::PDELab::DirichletConstraintsParameters velocity_bc;
  Dune::PDELab::NoDirichletConstraintsParameters pressure_bc;
  Dune::PDELab::CompositeConstraintsParameters<Dune::PDELab::DirichletConstraintsParameters, Dune::PDELab::NoDirichletConstraintsParameters> bc(velocity_bc, pressure_bc);
  using CC = GFS::ConstraintsContainer<RF>::Type;
  CC cc;
  Dune::PDELab::constraints(bc, gfs, cc);

  // Step 3: Assemble K and the residual r as in ex0: A d = r for the correction d, the solution is x0 - d. x0 = 0
  // satisfies the boundary condition.
  const Problem problem(config.sub("problem"));
  using LOP = StokesOperator;
  const double gamma = config.get("problem.gamma", 0.0);
  LOP lop(problem, gamma, StokesMatrix::system);
  using MBE = Dune::PDELab::ISTL::BCRSMatrixBackend<>;
  using GO = Dune::PDELab::GridOperator<GFS, GFS, LOP, MBE, RF, RF, RF, CC, CC>;
  GO go(gfs, cc, gfs, cc, lop, MBE(19));

  using X = GO::Traits::Domain;
  X x0(gfs, 0.0);
  auto comm = make_communication(gfs);
  auto A = ddm::examples::assemble_jacobian(config, go, x0, comm);
  auto r = ddm::examples::assemble_residual(go, x0, *A);
  const auto fields = dof_fields(gfs);
  A->set_fields(fields);

  // The block preconditioner is built from the preconditioning matrix P_gamma (see above), assembled with a second grid
  // operator. All other preconditioners are built from K_gamma, or with problem.prec_matrix from P_gamma too
  std::shared_ptr<ddm::Mat<RF>> M = A;
  if (config.get("prec.type", std::string()) == "block_triangular" || config.get("problem.prec_matrix", false)) {
    LOP lop_prec(problem, gamma, StokesMatrix::preconditioner);
    GO go_prec(gfs, cc, gfs, cc, lop_prec, MBE(19));
    M = ddm::examples::assemble_jacobian(config, go_prec, x0, comm);
    M->set_fields(fields);
  }

  // With problem.energy, the block-diagonal energy diag(A_gamma, W / (1 + gamma)) is attached to the matrix of the
  // preconditioner (see Mat::attach_symmetric_matrix()), for MS-GFEM on the whole system, whose matrices K_gamma and
  // P_gamma are indefinite (see the comment at the top of the file)
  if (config.get("problem.energy", false)) {
    LOP lop_energy(problem, gamma, StokesMatrix::energy);
    GO go_energy(gfs, cc, gfs, cc, lop_energy, MBE(19));
    M->attach_symmetric_matrix(ddm::examples::assemble_jacobian(config, go_energy, x0, comm));
  }

  // The number of velocity and pressure dofs, each counted on its owner
  std::array<long, 2> n_dofs{0, 0};
  for (std::size_t i = 0; i < fields.size(); ++i)
    if (comm->roots()[i].rank == comm->rank()) ++n_dofs[static_cast<std::size_t>(fields[i])];
  gv.comm().sum(n_dofs.data(), 2);
  logger::info("ex7: {} velocity dofs, {} pressure dofs, gamma {}", n_dofs[0], n_dofs[1], gamma);

  // Fix the first pressure dof of rank 0 to zero (in K_gamma only). P0 dofs are not shared, so rank 0 is the only rank
  // holding it.
  if (config.get("problem.pin_pressure", false)) {
    std::vector<ddm::Index> pinned;
    if (comm->rank() == 0) {
      const auto it = std::ranges::find(fields, 1);
      DDM_CHECK(it != fields.end(), "ex7: rank 0 has no pressure dof to pin");
      pinned.push_back(static_cast<ddm::Index>(it - fields.begin()));
    }
    A->zero_rows(pinned);
    auto view = r.host_view(ddm::read_write);
    for (auto i : pinned) view[static_cast<std::size_t>(i)] = 0;
  }

  // Step 4: Solve with the preconditioner and solver of the options prec.* and solver.*: the whole system, or with
  // problem.elliptic only the velocity block A_gamma d_u = r_u, with d = (d_u, 0). Afterwards, compute the relative
  // residual |b - S y| / |b| of the system S y = b that was solved (GMRES only knows the preconditioned residual)
  auto d = A->create_domain_vector();
  d = 0.0;
  std::shared_ptr<ddm::Solver<RF>> solver;
  double relative_residual = 0;
  const auto solve = [&](std::shared_ptr<const ddm::Mat<RF>> S, std::shared_ptr<const ddm::Mat<RF>> S_prec, const ddm::Vec<RF>& b, ddm::Vec<RF>& y) {
    {
      ddm::examples::TimedPhase phase("setup");
      solver = ddm::create_solver<RF>(config.sub("solver"), S, ddm::create_prec<RF>(config.sub("prec"), S_prec));
    }
    {
      ddm::examples::TimedPhase phase("solve");
      solver->solve(b, y);
    }
    auto residual = S->create_range_vector();
    S->apply(y, residual);
    residual -= b;
    relative_residual = S->communication()->norm(residual) / S->communication()->norm(b);
  };
  if (config.get("problem.elliptic", false)) {
    const auto velocity = ddm::field_indices(*A, 0);
    const auto A_u = ddm::extract_block(*A, velocity);
    auto [d_u, r_u] = A_u->create_vectors();
    ddm::gather(r, velocity, r_u);
    d_u = 0.0;
    solve(A_u, A_u, r_u, d_u);
    ddm::scatter(d_u, velocity, d);
  }
  else solve(A, M, r, d);
  logger::info("ex7: {} iterations, relative residual {:.3e}", solver->last_result().iterations, relative_residual);

  X x = x0;
  {
    X d_pdelab(gfs, 0.0);
    ddm::examples::copy(d, d_pdelab);
    x -= d_pdelab;
  }

  // Step 5: Shift the pressure to mean zero, then evaluate the solution on the elements of this rank: the L2 errors of
  // the manufactured problem, the mean vertical velocity of the inclusions, and the values for the VTK file
  using LFS = Dune::PDELab::LocalFunctionSpace<GFS>;
  LFS lfs(gfs);
  Dune::PDELab::LFSIndexCache<LFS> cache(lfs);
  const auto& is = gv.indexSet();
  const auto interior = Dune::Partitions::interior;

  std::array<double, 2> pressure_integral{0, 0}; // int p and the area
  for (const auto& e : elements(gv, interior)) {
    lfs.bind(e);
    cache.update();
    const double volume = e.geometry().volume();
    pressure_integral[0] += volume * x[cache.containerIndex(lfs.child(Dune::Indices::_1).localIndex(0))];
    pressure_integral[1] += volume;
  }
  gv.comm().sum(pressure_integral.data(), 2);
  const double mean = pressure_integral[0] / pressure_integral[1];

  std::array<double, 4> sums{0, 0, 0, 0}; // squared L2 errors of velocity and pressure; int u_y and the area of the inclusions
  std::vector<double> velocity(dim * gv.size(dim), 0.0);
  std::vector<double> pressure(gv.size(0), 0.0);
  std::vector<double> viscosity(gv.size(0), 0.0);
  std::vector<double> phi_values;
  for (const auto& e : elements(gv, interior)) {
    lfs.bind(e);
    cache.update();
    const auto& v = lfs.child(Dune::Indices::_0);
    const auto& scalar = v.child(0);
    auto& p = x[cache.containerIndex(lfs.child(Dune::Indices::_1).localIndex(0))];
    p -= mean;

    const auto geo = e.geometry();
    // The velocity at the point local of e
    const auto u_h = [&](const Point& local) {
      using Range = typename std::remove_cvref_t<decltype(scalar)>::Traits::FiniteElementType::Traits::LocalBasisType::Traits::RangeType;
      std::vector<Range> phi(scalar.size());
      scalar.finiteElement().localBasis().evaluateFunction(local, phi);
      Point u(0.0);
      for (int c = 0; c < dim; ++c)
        for (std::size_t k = 0; k < scalar.size(); ++k) u[c] += x[cache.containerIndex(v.child(c).localIndex(k))] * phi[k][0];
      return u;
    };

    if (problem.manufactured()) {
      for (const auto& qp : Dune::PDELab::quadratureRule(geo, 8)) {
        const auto global = geo.global(qp.position());
        const double w = qp.weight() * geo.integrationElement(qp.position());
        sums[0] += (u_h(qp.position()) - Problem::u_exact(global)).two_norm2() * w;
        sums[1] += std::pow(p - Problem::p_exact(global), 2) * w;
      }
    }
    else if (Problem::inclusion(geo.center()) > 0) {
      for (const auto& qp : Dune::PDELab::quadratureRule(geo, 4)) {
        const double w = qp.weight() * geo.integrationElement(qp.position());
        sums[2] += u_h(qp.position())[1] * w;
        sums[3] += w;
      }
    }

    // Q2 is nodal at the vertices, so the velocity at the corners of e are the values at the vertices
    const auto ref = Dune::referenceElement<double, dim>(e.type());
    for (int corner = 0; corner < ref.size(dim); ++corner) {
      const auto u = u_h(ref.position(corner, dim));
      const auto vertex = is.subIndex(e, corner, dim);
      for (int c = 0; c < dim; ++c) velocity[dim * vertex + c] = u[c];
    }
    pressure[is.index(e)] = p;
    viscosity[is.index(e)] = problem.mu(e);
  }
  gv.comm().sum(sums.data(), 4);
  std::vector<std::pair<std::string, std::string>> results{
      {"velocity dofs", std::to_string(n_dofs[0])}, {"pressure dofs", std::to_string(n_dofs[1])}, {"relative residual", std::format("{:.6e}", relative_residual)}};
  if (problem.manufactured()) {
    logger::info("ex7: L2 errors: velocity {:.6e}, pressure {:.6e}", std::sqrt(sums[0]), std::sqrt(sums[1]));
    results.emplace_back("velocity error", std::format("{:.6e}", std::sqrt(sums[0])));
    results.emplace_back("pressure error", std::format("{:.6e}", std::sqrt(sums[1])));
  }
  else {
    logger::info("ex7: mean vertical velocity of the inclusions {:.6e}", sums[2] / sums[3]);
    results.emplace_back("mean vertical velocity", std::format("{:.6e}", sums[2] / sums[3]));
  }
  ddm::examples::write_results(config, *solver, results);

  if (!config.get("output.vtk", true)) return;
  Dune::VTKWriter writer(gv);
  writer.addVertexData(velocity, "velocity", dim);
  writer.addCellData(pressure, "pressure");
  writer.addCellData(viscosity, "mu");
  std::vector<int> ranks(gv.size(0), gv.comm().rank());
  writer.addCellData(ranks, "Rank");
  writer.write("ex7");
}
} // namespace

int main(int argc, char** argv)
{
  try {
    const auto& helper = Dune::MPIHelper::instance(argc, argv);
    const auto config = ddm::examples::read_config(argc, argv);
    run(config, helper);

    // Show the time that each part of the library used
    Logger::get().report(MPI_COMM_WORLD);
  }
  catch (std::exception& e) {
    return ddm::examples::abort_on_error(e);
  }
}
