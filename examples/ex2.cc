// Convection-diffusion in 2D: -div(kappa grad u) + div(b u) = 0 on the unit square, with u = 1 on the left side, u = 0
// on the bottom side and outflow conditions on the top and right sides. Interior penalty DG (SIPG for the diffusion,
// upwinding for the convection) with Q1 elements on a structured grid of squares.
//
// The coefficients are those of the example in Section 5.1 in arXiv:2509.17531. The velocity is the constant
// b = (2/3, 1) towards the top right, so the left and bottom sides are the inflow boundary and the top and
// right sides the outflow boundary. The diffusion coefficient (problem.coefficient) is
// - checkerboard (default): 8 x 8 squares, alternating between 1 and problem.kappa_dark (default 1e-6), or
// - file: read from problem.kappa_file, an .ini file in the format of velocity_reader.hh that covers the unit square,
//   e.g. the channels in a random background of scripts/dd30/make_kappa_2d.py (default data/kappa_channels_2d.ini).
//
// To vary the difficulty, problem.velocity_scale (default 1) scales b, and with it the Peclet number |b| / kappa of
// every square, and problem.kappa_dark sets the coefficient of the dark squares (with 1, the diffusion is homogeneous
// and the Peclet number of the whole problem is 1.2 * velocity_scale). With velocity_scale = 0, the problem is purely
// elliptic.
//
// As in ex3, PDELab provides the function space, the local operator (ConvectionDiffusionDG) and the grid operator,
// assemble_jacobian() and assemble_residual() in assembly.hh assemble into a ddm::Mat and a ddm::Vec with the grid loop
// of the grid operator. The function space includes UGGrid's ghost elements, so that the faces between two ranks can
// be assembled on one of them. The Dirichlet condition is imposed weakly by the penalty terms on the boundary, there
// are no constrained dofs. The matrix of the diffusion-only problem is assembled with a second grid operator and
// attached to the matrix (see Mat::attach_symmetric_matrix()).
//
// With output.json, the configuration, the iteration count and the timings of all ranks are written to that file.
//
// Example: mpirun -np 4 ./ex2 -grid.cells "128 128" -prec.type tlschwarz -prec.coarse_space_type nicolaides
//          mpirun -np 16 ./ex2 -config examples/ini/methods/geneo.ini

#include "ddm/debug/vec_sink.hh"
#include "examples/assembly.hh"
#include "examples/pdelab_communication.hh"
#include "examples/velocity_reader.hh"
#include "examples/run.hh"

#include <algorithm>
#include <array>
#include <cmath>
#include <ddm/index.hh>
#include <ddm/mat/mat.hh>
#include <ddm/mat/pattern.hh>
#include <ddm/prec/prec.hh>
#include <ddm/solver/solver.hh>
#include <ddm/vec/vec.hh>
#include <dune/common/exceptions.hh>
#include <dune/common/fvector.hh>
#include <dune/common/parallel/mpihelper.hh>
#include <dune/common/parametertree.hh>
#include <dune/common/shared_ptr.hh>
#include <dune/grid/io/file/vtk/subsamplingvtkwriter.hh>
#include <dune/grid/uggrid.hh>
#include <dune/grid/utility/parmetisgridpartitioner.hh>
#include <dune/grid/utility/structuredgridfactory.hh>
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#include <dune/pdelab.hh>
#pragma GCC diagnostic pop
#include <format>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace {
constexpr int dim = 2;
using Grid = Dune::UGGrid<dim>;

// The diffusion coefficient, see the header
struct Coefficient {
  // Checkerboard of squares with side checker_size, the square at (0, 0) has kappa_light, the others alternate with
  // kappa_dark
  static constexpr double kappa_light = 1;
  static constexpr double checker_size = 0.125;

  explicit Coefficient(const Dune::ParameterTree& config)
      : kappa_dark(config.get("problem.kappa_dark", 1e-6))
  {
    const auto type = config.get("problem.coefficient", std::string("checkerboard"));
    DDM_CHECK(type == "checkerboard" || type == "file", "ex2: unknown problem.coefficient `{}`, known: checkerboard, file", type);
    if (type == "file") {
      kappa_file = config.get("problem.kappa_file", std::string(DDM_DATA_DIR "/kappa_channels_2d.ini"));
      field = ddm::examples::read_velocity_field(kappa_file);
      DDM_CHECK(std::abs(field->nx * field->dx - 1) < 1e-12 && std::abs(field->nz * field->dz - 1) < 1e-12, "ex2: {} must cover the unit square, it covers {} x {}", kappa_file,
                field->nx * field->dx, field->nz * field->dz);
    }
  }

  // x is the element centre (see Parameters::A())
  double operator()(const Dune::FieldVector<double, 2>& x) const
  {
    if (field) return (*field)(x);
    const auto i = static_cast<int>(std::floor((x[0] + 1) / checker_size));
    const auto j = static_cast<int>(std::floor((x[1] + 1) / checker_size));
    return (i + j) % 2 == 0 ? kappa_light : kappa_dark;
  }

  double min() const { return field ? *std::ranges::min_element(field->data) : std::min(kappa_light, kappa_dark); }
  double max() const { return field ? *std::ranges::max_element(field->data) : std::max(kappa_light, kappa_dark); }

  double kappa_dark;
  std::string kappa_file;
  std::optional<ddm::examples::VelocityField> field;
};

// Without convection, these are the parameters of the diffusion-only problem, whose matrix is attached to the matrix of
// the full problem. The boundary is Dirichlet on the bottom and left boundary, outflow otherwise.
template <class GV, class RF>
class Parameters : public Dune::PDELab::ConvectionDiffusionModelProblem<GV, RF> {
public:
  using Traits = typename Dune::PDELab::ConvectionDiffusionModelProblem<GV, RF>::Traits;

  Parameters(bool convection, double velocity_scale, const Coefficient& kappa)
      : convection_(convection)
      , velocity_scale_(velocity_scale)
      , kappa_(kappa)
  {
  }

  // ConvectionDiffusionDG evaluates this at the element centre only, so kappa is constant per element
  typename Traits::PermTensorType A(const typename Traits::ElementType& e, const typename Traits::DomainType& x) const
  {
    typename Traits::PermTensorType K(0.0);
    const auto k = kappa_(e.geometry().global(x));
    for (std::size_t i = 0; i < Traits::dimDomain; ++i) K[i][i] = k;
    return K;
  }

  typename Traits::RangeType b(const typename Traits::ElementType&, const typename Traits::DomainType&) const
  {
    if (!convection_) return typename Traits::RangeType(0.0);
    return {velocity_scale_ * 2. / 3, velocity_scale_};
  }

  typename Traits::RangeFieldType f(const typename Traits::ElementType&, const typename Traits::DomainType&) const
  {
    return 0;
  }

  auto bctype(const typename Traits::IntersectionType& is, const typename Traits::IntersectionDomainType& x) const
  {
    auto xg = is.geometry().global(x);
    bool is_dirichlet = xg[0] < 1e-8 or xg[1] < 1e-8;
    return is_dirichlet ? Dune::PDELab::ConvectionDiffusionBoundaryConditions::Dirichlet : Dune::PDELab::ConvectionDiffusionBoundaryConditions::Outflow;
  }

  typename Traits::RangeFieldType g(const typename Traits::ElementType& e, const typename Traits::DomainType& x) const
  {
    const auto xg = e.geometry().global(x);
    if (xg[0] < 1e-9) return 1;
    else return 0;
  }

private:
  bool convection_;
  double velocity_scale_;
  const Coefficient& kappa_;
};

void run(const Dune::ParameterTree& config, const Dune::MPIHelper& helper, std::unique_ptr<Grid>& grid)
{
  constexpr int degree = 1;
  using RF = double;

  const auto cells = config.get("grid.cells", std::array<unsigned int, dim>{128, 128});
  grid = Dune::StructuredGridFactory<Grid>::createCubeGrid({0., 0.}, {1., 1.}, cells);
  const auto gv = grid->leafGridView();
  using GV = std::remove_cvref_t<decltype(gv)>;
  auto part = Dune::ParMetisGridPartitioner<GV>::partition(gv, helper);
  grid->loadBalance(part, 0);
  grid->globalRefine(config.get("grid.refine", 0));

  // All elements, including the ghosts
  using ES = Dune::PDELab::AllEntitySet<GV>;
  using FEM = Dune::PDELab::QkDGLocalFiniteElementMap<double, RF, degree, dim>;
  using GFS = Dune::PDELab::GridFunctionSpace<ES, FEM, Dune::PDELab::NoConstraints, Dune::PDELab::ISTL::VectorBackend<>>;

  ES es(gv);
  FEM fem;
  GFS gfs(es, fem);
  gfs.name("u");

  const auto velocity_scale = config.get("problem.velocity_scale", 1.);
  const Coefficient kappa(config);
  if (gv.comm().rank() == 0)
    std::cout << "Velocity scale " << velocity_scale << ", kappa from " << kappa.min() << " to " << kappa.max() << (kappa.field ? " from " + kappa.kappa_file : std::string(" (checkerboard)"))
              << ", Peclet number |b| / kappa up to " << 1.2 * velocity_scale / kappa.min() << std::endl;

  using Params = Parameters<ES, RF>;
  Params params(true, velocity_scale, kappa);
  Params params_sym(false, velocity_scale, kappa);
  using LOP = Dune::PDELab::ConvectionDiffusionDG<Params, FEM>;
  // Penalty factor of the interior penalty terms. The standard coercivity estimate on this grid needs alpha > 3/4 for Q1
  // and alpha > 1 for Q2 (because of the boundary faces), so PDELab's default of 1 leaves little or no margin.
  constexpr double alpha = 2;
  LOP lop(params, Dune::PDELab::ConvectionDiffusionDGMethod::SIPG, Dune::PDELab::ConvectionDiffusionDGWeights::weightsOn, alpha);
  LOP lop_sym(params_sym, Dune::PDELab::ConvectionDiffusionDGMethod::SIPG, Dune::PDELab::ConvectionDiffusionDGWeights::weightsOn, alpha);

  // Only the grid loops of the grid operators are used, PDELab assembles no matrix (the matrix backend is part of the
  // type). There are no constraints.
  using MBE = Dune::PDELab::ISTL::BCRSMatrixBackend<>;
  using GO = Dune::PDELab::GridOperator<GFS, GFS, LOP, MBE, RF, RF, RF>;
  GO go(gfs, gfs, lop, MBE(5));
  GO go_sym(gfs, gfs, lop_sym, MBE(5));

  // As in PDELab, we solve for a correction: with the Jacobian A and the residual r at x0 = 0, A d = r gives the
  // solution x0 - d. The Dirichlet data is in the residual, through the penalty terms.
  using X = GO::Traits::Domain;
  X x0(gfs, 0.0);
  auto comm = make_communication(gfs);
  auto A = ddm::examples::assemble_jacobian(config, go, x0, comm);
  A->attach_symmetric_matrix(ddm::examples::assemble_jacobian(config, go_sym, x0, comm));
  auto r = ddm::examples::assemble_residual(go, x0, *A);

  // Define the VTKWriter already here, because the preconditioner might write something to the debug sink. The debug
  // vectors and the solution are written as DG functions, subsampled so that the discontinuous polynomials show.
  using DGF = Dune::PDELab::DiscreteGridFunction<GFS, X>;
  Dune::SubsamplingVTKWriter<GV> writer(gv, Dune::refinementIntervals(degree));
  const auto add_to_writer = [&](std::string_view name, const ddm::Vec<RF>& v) {
    auto u = std::make_shared<X>(gfs, 0.0);
    const auto view = v.host_view(ddm::read);
    auto& native = Dune::PDELab::Backend::native(*u);
    for (std::size_t i = 0; i < view.size(); ++i) native[i][0] = view[i];
    auto dgf = std::make_shared<DGF>(Dune::stackobject_to_shared_ptr(gfs), u);
    writer.addVertexData(std::make_shared<Dune::PDELab::VTKGridFunctionAdapter<DGF>>(dgf, std::string(name)));
  };
  ddm::debug::VecSink<RF> sink(config.get("debug_rank", 0), add_to_writer);

  std::shared_ptr<ddm::Prec<RF>> P;
  std::shared_ptr<ddm::Solver<RF>> solver;
  {
    ddm::examples::TimedPhase phase("setup");
    P = ddm::create_prec<RF>(config.sub("prec"), A);
    solver = ddm::create_solver<RF>(config.sub("solver"), A, P);
  }
  auto d = A->create_domain_vector();
  {
    ddm::examples::TimedPhase phase("solve");
    solver->solve(r, d);
    ddm::examples::check_converged(*solver);
  }
  ddm::examples::check_residual(*A, r, d);
  auto x = A->create_domain_vector();
  ddm::examples::copy(x0, x);
  x -= d;

  const auto dofs = A->communication()->count_owners();
  if (gv.comm().rank() == 0) std::cout << "Dofs: " << dofs << ", ranks: " << gv.comm().size() << std::endl;
  ddm::examples::write_results(config, *solver, {{"dofs", std::to_string(dofs)}, {"peclet max", std::format("{:.6e}", 1.2 * velocity_scale / kappa.min())}});

  // VTK output of the solution and the diffusion coefficient
  if (!config.get("output.vtk", true)) return;
  add_to_writer(gfs.name(), x);
  // addCellData() with all arguments, the short form is ambiguous for SubsamplingVTKWriter
  std::vector<double> kappas(gv.size(0));
  for (const auto& e : elements(gv)) kappas[gv.indexSet().index(e)] = kappa(e.geometry().center());
  writer.addCellData(kappas, "kappa", 1, Dune::VTK::Precision::float32);
  std::vector<int> ranks(gv.size(0), gv.comm().rank());
  writer.addCellData(ranks, "Rank", 1, Dune::VTK::Precision::int32);
  writer.write("ex2");
}
} // namespace

int main(int argc, char** argv)
{
  return ddm::examples::run_example<Grid>(argc, argv, run);
}

// Runs of ctest -L examples, each with every rank count in DDM_EXAMPLE_RANKS (see examples/CMakeLists.txt):
// RUN: -config examples/ini/methods/ras.ini -grid.cells "32 32"
// RUN: -config examples/ini/methods/geneo.ini -output.json results.json -timing.diagnostics true -timing.barriers true -grid.cells "32 32"
// RUN: -config examples/ini/methods/msgfem.ini -grid.cells "32 32"
// RUN: -config examples/ini/methods/msgfem.ini -prec.fine.local_subdomains 2 -grid.cells "32 32"
// RUN: -config examples/ini/methods/msgfem.ini -prec.coarse_space.eigensolver.type lanczos -prec.coarse_space.eigensolver.threshold 0.01 -grid.cells "32 32"
// RUN: -config examples/ini/methods/msgfem_projected.ini -problem.velocity_scale 0 -grid.cells "32 32"
// RUN: -config examples/ini/methods/msgfem_saddle_point.ini -grid.cells "32 32"
// RUN: -config examples/ini/methods/msgfem_ring.ini -grid.cells "32 32"
// RUN: -config examples/ini/methods/ring_method.ini -grid.cells "32 32"
