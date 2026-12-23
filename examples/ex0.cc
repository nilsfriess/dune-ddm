// Diffusion in 2D with a high-contrast coefficient kappa: -div(kappa grad u) = 1 on (0, 1)^2, u = 0 on the boundary.
// The example uses Q1 elements on a structured grid of squares.
//
// Read this example first. It shows the four steps that all examples do:
//   1. Make the grid. Then divide it between the MPI ranks.
//   2. Assemble the matrix A and the residual r.
//   3. Make the preconditioner and the solver. Then solve A d = r.
//   4. Calculate the solution x0 - d. Then write it to a VTK file.
//
// kappa is 1e6 in 8 thin channels and 1 in all other parts of the domain. The channels go across the boundaries
// between the subdomains. For this type of problem, the coarse space of the preconditioner is important. The option
// -problem.coefficient selects other coefficients instead, see Parameters.
//
// Set the preconditioner and the solver with options on the command line. This command uses the two-level Schwarz
// preconditioner with the GenEO coarse space:
//
//   mpirun -np 4 ./ex0 -prec.type tlschwarz -prec.coarse_space_type geneo -solver.verbosity 1
//
// With "-solver.verbosity 1", the solver shows the number of iterations. Run the example again with
// "-prec.coarse_space_type nicolaides". With this coarse space, the number of iterations is much larger.
//
// To see the first n coarse basis functions of the subdomain of rank k in the VTK file, add
// "-debug_rank k -prec.coarse.save_vectors n".

#include "examples/assembly.hh"
#include "examples/pdelab_communication.hh"
#include "examples/run.hh"

#include <array>
#include <cmath>
#include <ddm/check.hh>
#include <ddm/debug/vec_sink.hh>
#include <ddm/prec/prec.hh>
#include <ddm/solver/solver.hh>
#include <ddm/vec/vec.hh>
#include <dune/common/filledarray.hh>
#include <dune/common/fvector.hh>
#include <dune/common/parallel/mpihelper.hh>
#include <dune/common/parametertree.hh>
#include <dune/grid/io/file/vtk/vtkwriter.hh>
#include <dune/grid/uggrid.hh>
#include <dune/grid/utility/parmetisgridpartitioner.hh>
#include <dune/grid/utility/structuredgridfactory.hh>
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#include <dune/pdelab.hh>
#pragma GCC diagnostic pop
#include <memory>
#include <numbers>
#include <random>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace {
// The target ex0_3d builds the same problem on the unit cube (EX0_DIM = 3), with channels of depth 1/4 in z
#ifndef EX0_DIM
#define EX0_DIM 2
#endif
constexpr int dim = EX0_DIM;
using Grid = Dune::UGGrid<dim>;

// Parameters for the diffusion equation with variable coefficient; Homogeneous Dirichlet conditions everywhere,
// source term f = 1 everywhere. The coefficient is one of (option -problem.coefficient):
// - channels (default): n horizontal strips of height 1/n (option -problem.channels, default 8). Each strip has one
//   channel in the middle. A channel is 1/(4n) high and goes from x = 1/8 to x = 7/8 (in 3D, also from z = 3/8 to
//   z = 5/8). kappa is kappa_max (option -problem.kappa_max, default 1e6) in the channels and 1 in all other parts of the
//   domain.
// - anisotropic: kappa = epsilon I + (1 - epsilon) d d^T with the constant direction d = (cos theta, sin theta, 0), the
//   angle theta in degrees from the option -problem.angle (default 30) and epsilon from -problem.epsilon (default 1e-4).
//   The diffusion is 1 along d and epsilon across it. In 2D, kappa = R(theta) diag(1, epsilon) R(theta)^T.
// - circular: the same with d the tangent of the circles around the centre of the domain (in 3D, around the axis through
//   the centre in z): d = (-(y - 1/2), x - 1/2, 0) / r with r the distance from the centre. The diffusion is 1 along the
//   circles and epsilon across them. Inside the inscribed circle, heat can only leave through the weak direction.
// - inclusions: many small isolated squares (cubes in 3D) with kappa_max in a background with 1. The domain is cut into
//   problem.tiles tiles per direction (default 32). Each tile has an inclusion with the probability
//   problem.probability (default 1), of side problem.width (default 0.5) times that of the tile, at a random position.
//   The distance to the sides of the tile is at least (1 - width) / 4 of its side, so inclusions do not touch if this
//   is at least half an element. The random numbers depend on the tile and on problem.seed (default 1), not on the ranks.
// - random: a lognormal random field, log10(kappa) = problem.sigma g (default 1.5) with a Gaussian field g of variance 1
//   and an exponential covariance with the correlation lengths problem.correlation (default 0.3 0.03, in 3D 0.3 0.3 0.03).
//   So kappa is rough and layered, similar to the SPE10 benchmark. In addition, there are problem.slabs (default 0) thin
//   slabs with kappa_max of thickness problem.slab_thickness (default 1/128) and a length between 0.1 and 0.5, at random
//   positions and with random directions (in 3D, they extend through the domain in z). The field and the slabs depend on
//   problem.seed.
// PDELab evaluates the coefficient at the element centres, so it is constant on every element.
template <class GV, class RF>
class Parameters : public Dune::PDELab::ConvectionDiffusionModelProblem<GV, RF> {
public:
  using Traits = typename Dune::PDELab::ConvectionDiffusionModelProblem<GV, RF>::Traits;

  explicit Parameters(const Dune::ParameterTree& config)
      : coefficient_(config.get("problem.coefficient", std::string("channels")))
      , kappa_max_(config.get("problem.kappa_max", 1e6))
      , channels_(config.get("problem.channels", 8))
      , epsilon_(config.get("problem.epsilon", 1e-4))
      , angle_(config.get("problem.angle", 30.) * std::numbers::pi / 180)
      , tiles_(config.get("problem.tiles", 32))
      , width_(config.get("problem.width", 0.5))
      , probability_(config.get("problem.probability", 1.))
      , seed_(config.get("problem.seed", 1u))
      , sigma_(config.get("problem.sigma", 1.5))
      , slab_thickness_(config.get("problem.slab_thickness", 1. / 128))
  {
    DDM_CHECK(coefficient_ == "channels" || coefficient_ == "anisotropic" || coefficient_ == "circular" || coefficient_ == "inclusions" || coefficient_ == "random",
              "ex0: unknown problem.coefficient '{}', expected channels, anisotropic, circular, inclusions or random", coefficient_);
    if (coefficient_ == "random") make_random_field(config);
  }

  /// Whether the coefficient is a tensor (anisotropic or circular)
  bool anisotropic() const
  {
    return coefficient_ == "anisotropic" || coefficient_ == "circular";
  }

  /// The coefficient of the channels, the inclusions or the random field at `x` (1 for the anisotropic coefficients)
  double kappa(const Dune::FieldVector<double, dim>& x) const
  {
    if (anisotropic()) return 1;
    if (coefficient_ == "random") return random_kappa(x);
    if (coefficient_ == "inclusions") return in_inclusion(x) ? kappa_max_ : 1;
    const double y = channels_ * x[1] - std::floor(channels_ * x[1]); // The position in the strip, from 0 to 1
    bool in_channel = 1. / 8 < x[0] && x[0] < 7. / 8 && 3. / 8 < y && y < 5. / 8;
    if constexpr (dim == 3) in_channel = in_channel && 3. / 8 < x[2] && x[2] < 5. / 8;
    return in_channel ? kappa_max_ : 1;
  }

  /// The direction d of the anisotropic coefficients at `x`, a unit vector (zero for the other coefficients and at the
  /// centre of the circles)
  Dune::FieldVector<double, dim> direction(const Dune::FieldVector<double, dim>& x) const
  {
    Dune::FieldVector<double, dim> d(0.);
    if (coefficient_ == "anisotropic") {
      d[0] = std::cos(angle_);
      d[1] = std::sin(angle_);
    }
    else if (coefficient_ == "circular") {
      const double dx = x[0] - 0.5;
      const double dy = x[1] - 0.5;
      const double r = std::hypot(dx, dy);
      if (r > 0) {
        d[0] = -dy / r;
        d[1] = dx / r;
      }
    }
    return d;
  }

  typename Traits::PermTensorType A(const typename Traits::ElementType& e, const typename Traits::DomainType& x) const
  {
    typename Traits::PermTensorType K(0.0);
    const auto global = e.geometry().global(x);
    if (anisotropic()) {
      const auto d = direction(global);
      for (std::size_t i = 0; i < Traits::dimDomain; ++i)
        for (std::size_t j = 0; j < Traits::dimDomain; ++j) K[i][j] = (i == j ? epsilon_ : 0) + (1 - epsilon_) * d[i] * d[j];
    }
    else {
      const auto k = kappa(global);
      for (std::size_t i = 0; i < Traits::dimDomain; ++i) K[i][i] = k;
    }
    return K;
  }

  typename Traits::RangeFieldType f(const typename Traits::ElementType&, const typename Traits::DomainType&) const
  {
    return 1;
  }

  typename Traits::RangeFieldType g(const typename Traits::ElementType&, const typename Traits::DomainType&) const
  {
    return 0;
  }

private:
  bool in_inclusion(const Dune::FieldVector<double, dim>& x) const
  {
    std::vector<std::uint32_t> key{seed_};
    for (int i = 0; i < dim; ++i) key.push_back(static_cast<std::uint32_t>(tiles_ * x[i]));
    std::seed_seq seq(key.begin(), key.end());
    std::minstd_rand rng(seq);
    std::uniform_real_distribution<double> uniform(0, 1);
    if (uniform(rng) >= probability_) return false;
    const double margin = (1 - width_) / 4;
    for (int i = 0; i < dim; ++i) {
      const double start = margin + (1 - width_ - 2 * margin) * uniform(rng);
      const double y = tiles_ * x[i] - std::floor(tiles_ * x[i]); // The position in the tile, from 0 to 1
      if (y < start || y >= start + width_) return false;
    }
    return true;
  }

  // A cosine of the random field
  struct Mode {
    Dune::FieldVector<double, dim> k;
    double phase;
  };
  // A slab in the plane of x[0] and x[1]
  struct Slab {
    std::array<double, 2> centre;
    std::array<double, 2> direction;
    double length;
  };

  // The random field is a sum of cosines whose wave vectors are distributed like the spectral density of the
  // covariance. For the exponential covariance, this is a multivariate Cauchy distribution.
  void make_random_field(const Dune::ParameterTree& config)
  {
    Dune::FieldVector<double, dim> correlation(0.3);
    correlation[dim - 1] = 0.03;
    correlation = config.get("problem.correlation", correlation);
    std::mt19937 rng(seed_);
    std::normal_distribution<double> normal;
    std::uniform_real_distribution<double> uniform(0, 1);
    modes_.resize(256);
    for (auto& mode : modes_) {
      const double scale = std::abs(normal(rng));
      for (int i = 0; i < dim; ++i) mode.k[i] = normal(rng) / (scale * correlation[i]);
      mode.phase = 2 * std::numbers::pi * uniform(rng);
    }
    slabs_.resize(config.get("problem.slabs", 0u));
    for (auto& slab : slabs_) {
      for (auto& c : slab.centre) c = uniform(rng);
      const double angle = std::numbers::pi * uniform(rng);
      slab.direction = {std::cos(angle), std::sin(angle)};
      slab.length = 0.1 + 0.4 * uniform(rng);
    }
  }

  double random_kappa(const Dune::FieldVector<double, dim>& x) const
  {
    for (const auto& slab : slabs_) {
      const double dx = x[0] - slab.centre[0];
      const double dy = x[1] - slab.centre[1];
      const double along = dx * slab.direction[0] + dy * slab.direction[1];
      const double across = dy * slab.direction[0] - dx * slab.direction[1];
      if (std::abs(along) < slab.length / 2 && std::abs(across) < slab_thickness_ / 2) return kappa_max_;
    }
    double g = 0;
    for (const auto& mode : modes_) g += std::cos(mode.k * x + mode.phase);
    return std::pow(10., sigma_ * g * std::sqrt(2. / static_cast<double>(modes_.size())));
  }

  std::string coefficient_;
  double kappa_max_;
  int channels_;
  double epsilon_;
  double angle_; // in radians
  int tiles_;
  double width_;
  double probability_;
  std::uint32_t seed_;
  double sigma_;
  double slab_thickness_;
  std::vector<Mode> modes_;
  std::vector<Slab> slabs_;
};

void run(const Dune::ParameterTree& config, const Dune::MPIHelper& helper, std::unique_ptr<Grid>& grid)
{
  using RF = double;

  // Step 1: Make a grid of 64 x 64 squares on the unit square. The option -grid.cells changes the number of squares.
  // ParMETIS divides the grid between the MPI ranks. With -grid.refine r (default 0), every rank then refines its
  // squares r times. UGGrid makes its coarse grid on rank 0, so for large grids a coarse grid with refinement is much
  // faster to make. The elements of a rank are the subdomain of that rank. The preconditioner adds the overlap to the
  // subdomains.
  const auto cells = config.get("grid.cells", Dune::filledArray<dim, unsigned int>(64));
  grid = Dune::StructuredGridFactory<Grid>::createCubeGrid(Dune::FieldVector<double, dim>(0.), Dune::FieldVector<double, dim>(1.), cells);
  const auto gv = grid->leafGridView();
  using GV = std::remove_cvref_t<decltype(gv)>;
  auto part = Dune::ParMetisGridPartitioner<GV>::partition(gv, helper);
  grid->loadBalance(part, 0);
  grid->globalRefine(config.get("grid.refine", 0));

  // Step 2: Assemble A and r. PDELab gives the function space of the Q1 elements. The entity set contains only the
  // elements of this rank. It does not contain the ghost elements of UGGrid.
  using ES = Dune::PDELab::OverlappingEntitySet<GV>;
  using FEM = Dune::PDELab::QkLocalFiniteElementMap<ES, double, RF, 1>;
  using GFS = Dune::PDELab::GridFunctionSpace<ES, FEM, Dune::PDELab::ConformingDirichletConstraints, Dune::PDELab::ISTL::VectorBackend<>>;

  ES es(gv);
  FEM fem(es);
  GFS gfs(es, fem);
  gfs.name("u");

  // Find the degrees of freedom (dofs) on the boundary. DirichletConstraintsParameters sets a Dirichlet condition on
  // all parts of the boundary.
  Dune::PDELab::DirichletConstraintsParameters bc;
  using CC = GFS::ConstraintsContainer<RF>::Type;
  CC cc;
  Dune::PDELab::constraints(bc, gfs, cc);

  // The grid operator connects the function space, the constraints and the local operator. The functions in assembly.hh
  // use the grid operator only for its loop over the elements and faces.
  using Params = Parameters<ES, RF>;
  Params params(config);
  using LOP = Dune::PDELab::ConvectionDiffusionFEM<Params, FEM>;
  LOP lop(params);

  // The type of the grid operator contains a matrix backend, so we still have to specify it
  // here, but PDELab never assembles a matrix; we directly assembly into our own matrix type
  // using the functions in assembly.hh.
  using MBE = Dune::PDELab::ISTL::BCRSMatrixBackend<>;
  using GO = Dune::PDELab::GridOperator<GFS, GFS, LOP, MBE, RF, RF, RF, CC, CC>;
  GO go(gfs, cc, gfs, cc, lop, MBE(9));

  // As in PDELab, the solver calculates a correction d. The start value x0 has the boundary values. In this example,
  // these values are zero. A is the matrix and r is the residual R(x0). The solution is x0 - d, and d is zero on the
  // boundary.
  using X = GO::Traits::Domain;
  X x0(gfs, 0.0);

  // make_communication() finds the ranks that have each dof. Each rank adds the element matrices of its elements to its
  // local matrix. The global matrix A is the sum of the local matrices of all ranks. The vector r is consistent: all
  // ranks that have a dof have the same value for this dof. Refer to assembly.hh for more information.
  auto comm = make_communication(gfs);
  auto A = ddm::examples::assemble_jacobian(config, go, x0, comm, /* hermitian = */ true);
  auto r = ddm::examples::assemble_residual(go, x0, *A);

  // Make the VTK writer before the preconditioner, because the preconditioner can pass vectors to the debug sink, for
  // example the coarse basis functions of the subdomain of rank -debug_rank with -prec.coarse.save_vectors n.
  using DGF = Dune::PDELab::DiscreteGridFunction<GFS, X>;
  Dune::VTKWriter writer(gv);
  const auto add_to_writer = [&](std::string_view name, const ddm::Vec<RF>& v) {
    auto u = std::make_shared<X>(gfs, 0.0);
    ddm::examples::copy(v, *u);
    auto dgf = std::make_shared<DGF>(Dune::stackobject_to_shared_ptr(gfs), u);
    writer.addVertexData(std::make_shared<Dune::PDELab::VTKGridFunctionAdapter<DGF>>(dgf, std::string(name)));
  };
  ddm::debug::VecSink<RF> sink(config.get("debug_rank", 0), add_to_writer);

  // Step 3: Make the preconditioner and the solver. create_prec() uses the options that start with "prec.", and
  // create_solver() uses the options that start with "solver.". The solver starts with d = 0.
  auto P = ddm::create_prec<RF>(config.sub("prec"), A);
  auto solver = ddm::create_solver<RF>(config.sub("solver"), A, P);
  auto d = A->create_domain_vector();
  solver->solve(r, d);
  ddm::examples::check_converged(*solver);

  // Step 4: Copy d into a PDELab vector. Then calculate the solution x = x0 - d. Write the solution, kappa (for the
  // anisotropic coefficients their direction instead) and the rank of each element to a VTK file. With one rank, the
  // file is ex0.vtu. With 4 ranks, the file is s0004-ex0.pvtu.
  X d_pdelab(gfs, 0.0);
  ddm::examples::copy(d, d_pdelab);
  X x = x0;
  x -= d_pdelab;
  Dune::PDELab::addSolutionToVTKWriter(writer, gfs, x);
  if (params.anisotropic()) {
    std::vector<double> directions(dim * gv.size(0));
    for (const auto& e : elements(gv)) {
      const auto direction = params.direction(e.geometry().center());
      for (int i = 0; i < dim; ++i) directions[dim * gv.indexSet().index(e) + i] = direction[i];
    }
    writer.addCellData(directions, "direction", dim);
  }
  else {
    std::vector<double> kappas(gv.size(0));
    for (const auto& e : elements(gv)) kappas[gv.indexSet().index(e)] = params.kappa(e.geometry().center());
    writer.addCellData(kappas, "kappa");
  }
  std::vector<int> ranks(gv.size(0), gv.comm().rank());
  writer.addCellData(ranks, "Rank");
  if (config.get("vtk", true)) writer.write("ex0");
}
} // namespace

int main(int argc, char** argv)
{
  return ddm::examples::run_example<Grid>(argc, argv, run);
}

// Runs of ctest -L examples, each with every rank count in DDM_EXAMPLE_RANKS (see examples/CMakeLists.txt):
// RUN: -prec.type schwarz -grid.cells "32 32"
// RUN: -config examples/ini/methods/ras.ini -grid.cells "32 32"
// RUN: -config examples/ini/methods/ras.ini -prec.eliminate_boundary false -grid.cells "32 32"
// RUN: -config examples/ini/methods/ras.ini -prec.overlap 3 -prec.local_subdomains 3 -grid.cells "32 32"
// RUN: -config examples/ini/methods/nicolaides.ini -solver.maxit 35 -grid.cells "32 32"
// RUN: -config examples/ini/methods/geneo.ini -solver.maxit 20 -grid.cells "32 32"
// RUN: -config examples/ini/methods/geneo.ini -mat.symmetric_dirichlet false -grid.cells "32 32"
// RUN: -config examples/ini/methods/geneo.ini -grid.cells "16 16" -grid.refine 1
// RUN: -config examples/ini/methods/geneo.ini -problem.coefficient anisotropic -grid.cells "32 32"
// RUN: -config examples/ini/methods/geneo.ini -problem.coefficient circular -grid.cells "32 32"
// RUN: -config examples/ini/methods/geneo.ini -prec.fine.variant restricted -prec.coarse_mode deflated -grid.cells "32 32"
// RUN: -config examples/ini/methods/geneo.ini -prec.fine.local_subdomains 3 -grid.cells "32 32"
// RUN: -config examples/ini/methods/geneo.ini -prec.coarse_space.eigensolver.type lanczos -prec.coarse_space.eigensolver.prec.type cholmod -prec.coarse_space.eigensolver.prec.ordering amd -grid.cells "32 32"
// RUN: -config examples/ini/methods/geneo.ini -prec.coarse_space.eigensolver.type lanczos -prec.coarse_space.eigensolver.blocksize 1 -grid.cells "32 32"
// RUN: -config examples/ini/methods/geneo.ini -prec.coarse_space.eigensolver.type lanczos -prec.coarse_space.eigensolver.threshold 0.3 -grid.cells "32 32"
// RUN: -config examples/ini/methods/geneo.ini -debug_rank 1 -prec.coarse.save_vectors 3 -grid.cells "32 32"
// RUN: -prec.type tlschwarz -prec.coarse_space_type geneo_ring -grid.cells "32 32"
// RUN: -config examples/ini/methods/msgfem.ini -solver.maxit 8 -grid.cells "32 32"
// RUN: -config examples/ini/methods/msgfem.ini -solver.type richardson -grid.cells "32 32"
// RUN: -config examples/ini/methods/msgfem_projected.ini -solver.maxit 8 -grid.cells "32 32"
// RUN: -config examples/ini/methods/msgfem_projected.ini -prec.coarse_space.method basis -prec.coarse_space.eigensolver.nev 8 -grid.cells "32 32"
// RUN: -config examples/ini/methods/msgfem_saddle_point.ini -prec.overlap 3 -prec.pou.layers 2 -grid.cells "32 32"
// RUN: -config examples/ini/methods/msgfem_ring.ini -solver.maxit 8 -grid.cells "32 32"
// RUN: -config examples/ini/methods/msgfem_ring.ini -prec.fine.local_subdomains 2 -grid.cells "32 32"
// RUN: -config examples/ini/methods/ring_method.ini -grid.cells "32 32"
// RUN: -config examples/ini/methods/ring_method.ini -prec.fine.eliminate_boundary false -grid.cells "32 32"
// RUN: -config examples/ini/methods/ring_method.ini -prec.coarse_space.method two_sided -prec.coarse_space.extension from_boundary -prec.coarse_space.eigensolver.nev 8 -solver.maxit 10 -grid.cells "32 32"
// RUN(mkl): -config examples/ini/methods/geneo.ini -default_direct_solver pardiso -grid.cells "32 32"
// RUN(mkl): -config examples/ini/methods/msgfem_ring.ini -default_direct_solver pardiso -grid.cells "32 32"
// RUN(petsc): -prec.type petsc -prec.mat_type aij -prec.petsc.pc_type hypre -grid.cells "32 32"
// RUN(petsc): -prec.type petsc -prec.petsc.pc_type bddc -prec.petsc.pc_bddc_use_deluxe_scaling true -grid.cells "32 32"
// RUN(petsc): -config examples/ini/methods/geneo.ini -prec.coarse.type petsc -prec.coarse.petsc.pc_type telescope -prec.coarse.petsc.pc_telescope_reduction_factor 2 -prec.coarse.petsc.telescope_pc_type lu -prec.coarse.petsc.telescope_pc_factor_mat_solver_type mumps -grid.cells "32 32"
