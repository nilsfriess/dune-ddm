// Heat transport around cooling fins in a closed box of air, in 2D and 3D: -div(kappa grad u) + b . grad u = 0. Linear
// conforming finite elements on triangles or tetrahedra, stabilised with streamline diffusion (SUPG).
//
// The fins have the shape of candy canes and stand on the bottom side of the box, see data/fins.geo. They conduct well,
// kappa = 1, the air around them does not, kappa = problem.kappa_background (default 1e-4). So the fins are channels
// with a high contrast that cross many subdomains. u = 1 on the bottom side, u = 0 on the top side, and there is no flux
// through all other sides.
//
// The air circulates in the box, there is no inflow and no outflow. This is what makes the problem hard for one-level
// methods: if the flow only passes through the domain (as in ex2 and ex6), strong convection makes the problem easier,
// but on closed streamlines every subdomain influences all others. The air follows the contour lines of a stream
// function psi,
//
//   b = (d psi / dy, -d psi / dx)     (3D: b = grad psi x e_z, the air circulates in the planes z = const),
//
// so div b = 0, and no air flows through the fins and the sides of the box if psi = 0 there. We take the solution of
// -Laplace(psi) = 1 in the air (a flow with constant vorticity, the limit of steady eddies at high Reynolds numbers,
// Batchelor 1956, doi:10.1017/S0022112056000123), scaled such that the root mean square of |b| in the air is
// problem.velocity_scale (default 1). With velocity_scale = 0, the problem is the diffusion problem.
//
// psi is discretised with the same finite elements as u. Then b is constant on every element and div b = 0 holds
// exactly, so that the convection matrix is skew-symmetric.
//
// Streamline diffusion adds the term tau_K (b . grad u) (b . grad v) on every element K, i.e. diffusion in the direction
// of b only, see Brooks and Hughes (1982), doi:10.1016/0045-7825(82)90071-8. There are no second derivatives and no
// sources, so this is the whole SUPG term and the method is consistent. We use the standard choice (e.g. Elman,
// Silvester, Wathen: Finite Elements and Fast Iterative Solvers)
//
//   tau_K = h_K / (2 |b|) (1 - 1 / P_K) if P_K > 1, otherwise 0,     P_K = |b| h_K / (2 kappa),
//
// where h_K is the length of K in the direction of b and P_K the mesh Peclet number.
//
// The symmetric part of the matrix is therefore the diffusion plus the streamline diffusion. Its matrix is attached to
// the matrix (see Mat::attach_symmetric_matrix()), it is the energy of MS-GFEM and GenEO. With
// problem.energy = diffusion (default symmetric_part), it is the diffusion only, as in ex2 and ex6.
//
// ex9 solves the problem in 2D, ex9_3d in 3D (the same source, DDM_EX9_DIM = 3). Rank 0 reads the mesh grid.mesh
// (default data/fins_2d.msh or data/fins_3d.msh), ParMETIS distributes it, and then every rank refines its part
// grid.refine times. The fins are the elements in the physical group 2 of the mesh, so that other meshes of a box with
// height 1 work without changes here. The 3D mesh is not in the repository, data/fins.geo has the command to make it, also
// for finer meshes (about 200 elements per rank or more are enough for a good partition).
//
// The flow, the setup and the solve are timed as the events Run/flow, Run/setup and Run/solve.
// Library timings cover the whole run, including the solve for psi.
//
// Example: mpirun -np 4 ./ex9 -config examples/ini/methods/geneo.ini -flow.prec.type schwarz

#include "ddm/debug/vec_sink.hh"
#include "examples/assembly.hh"
#include "examples/pdelab_communication.hh"
#include "examples/run.hh"

#include <algorithm>
#include <cmath>
#include <ddm/mat/mat.hh>
#include <ddm/prec/prec.hh>
#include <ddm/solver/solver.hh>
#include <ddm/vec/vec.hh>
#include <dune/common/fvector.hh>
#include <dune/common/parallel/mpihelper.hh>
#include <dune/common/parametertree.hh>
#include <dune/common/shared_ptr.hh>
#include <dune/grid/common/gridfactory.hh>
#include <dune/grid/io/file/gmshreader.hh>
#include <dune/grid/io/file/vtk/vtkwriter.hh>
#include <dune/grid/uggrid.hh>
#include <dune/grid/utility/parmetisgridpartitioner.hh>
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#include <dune/pdelab.hh>
#pragma GCC diagnostic pop
#include <filesystem>
#include <format>
#include <iostream>
#include <memory>
#include <mpi.h>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_set>
#include <vector>

#ifndef DDM_EX9_DIM
#define DDM_EX9_DIM 2
#endif

namespace {
constexpr int dim = DDM_EX9_DIM;
using Grid = Dune::UGGrid<dim>;

// Reads the mesh on rank 0 and distributes it. fins gets the ids of the elements of the coarse mesh that are fins, on
// all ranks: the global ids of UGGrid stay the same when the elements move to other ranks.
using Fins = std::unordered_set<Grid::GlobalIdSet::IdType>;
void make_grid(const Dune::ParameterTree& config, const Dune::MPIHelper& helper, std::unique_ptr<Grid>& grid, Fins& fins)
{
  constexpr int fin_tag = 2; // the physical group in the mesh

  const auto mesh = config.get("grid.mesh", std::format("{}/fins_{}d.msh", DDM_DATA_DIR, dim));
  if (helper.rank() == 0) DDM_CHECK(std::filesystem::is_regular_file(mesh), "Missing mesh '{}'. Set -grid.mesh to a Gmsh file or generate it with data/fins.geo", mesh);

  Dune::GridFactory<Grid> factory;
  std::vector<int> boundary_tags;
  std::vector<int> tags;
  if (helper.rank() == 0) Dune::GmshReader<Grid>::read(factory, mesh, boundary_tags, tags, /*verbose=*/false, /*insertBoundarySegments=*/false);
  grid = factory.createGrid();

  const auto gv = grid->leafGridView();
  std::vector<Fins::value_type> ids;
  if (helper.rank() == 0)
    for (const auto& e : elements(gv))
      if (tags.at(factory.insertionIndex(e)) == fin_tag) ids.push_back(grid->globalIdSet().id(e));
  auto n = ids.size();
  helper.getCommunication().broadcast(&n, 1, 0);
  ids.resize(n);
  MPI_Bcast(ids.data(), static_cast<int>(n * sizeof(ids[0])), MPI_BYTE, 0, helper.getCommunicator());
  fins.insert(ids.begin(), ids.end());

  grid->loadBalance(Dune::ParMetisGridPartitioner<Grid::LeafGridView>::partition(gv, helper), 0);
  grid->globalRefine(config.get("grid.refine", 1));
}

// The coefficients, all of them are constant on every element. They are stored by the index in the leaf grid view, not in
// PDELab's entity set, which has no ghost elements and therefore other indices.
struct Element {
  bool fin = false;
  double kappa = 1;
  Dune::FieldVector<double, dim> b; // zero
  double tau = 0;                   // of the streamline diffusion, 0 if the mesh resolves the problem on this element
};

// -Laplace(psi) = 1 with psi = 0 on the boundary. run() sets psi = 0 in the fins.
template <class GV, class RF>
class FlowParameters : public Dune::PDELab::ConvectionDiffusionModelProblem<GV, RF> {
public:
  using Traits = typename Dune::PDELab::ConvectionDiffusionModelProblem<GV, RF>::Traits;

  typename Traits::RangeFieldType f(const typename Traits::ElementType&, const typename Traits::DomainType&) const
  {
    return 1;
  }
  typename Traits::RangeFieldType g(const typename Traits::ElementType&, const typename Traits::DomainType&) const
  {
    return 0;
  }
};

// The stabilised convection-diffusion problem, the parts of it are optional. The streamline diffusion is a part of the
// diffusion tensor, kappa I + tau b b^T.
template <class GV, class RF>
class Parameters : public Dune::PDELab::ConvectionDiffusionModelProblem<GV, RF> {
public:
  using Traits = typename Dune::PDELab::ConvectionDiffusionModelProblem<GV, RF>::Traits;

  Parameters(const Grid::LeafGridView& gv, const std::vector<Element>& elements, bool convection, bool streamline_diffusion)
      : gv_(gv)
      , elements_(elements)
      , convection_(convection)
      , streamline_diffusion_(streamline_diffusion)
  {
  }

  typename Traits::PermTensorType A(const typename Traits::ElementType& e, const typename Traits::DomainType&) const
  {
    const auto& [fin, kappa, b, tau] = elements_[gv_.indexSet().index(e)];
    typename Traits::PermTensorType K(0.0);
    for (int i = 0; i < dim; ++i) {
      K[i][i] = kappa;
      if (streamline_diffusion_) K[i].axpy(tau * b[i], b);
    }
    return K;
  }

  typename Traits::RangeType b(const typename Traits::ElementType& e, const typename Traits::DomainType&) const
  {
    return convection_ ? elements_[gv_.indexSet().index(e)].b : typename Traits::RangeType(0.0);
  }

  typename Traits::RangeFieldType f(const typename Traits::ElementType&, const typename Traits::DomainType&) const
  {
    return 0;
  }

  // b . n = 0 on the whole boundary, so no flux means no diffusive flux
  auto bctype(const typename Traits::IntersectionType& is, const typename Traits::IntersectionDomainType& x) const
  {
    const auto y = is.geometry().global(x)[1];
    const bool is_dirichlet = y < 1e-8 || y > 1 - 1e-8;
    return is_dirichlet ? Dune::PDELab::ConvectionDiffusionBoundaryConditions::Dirichlet : Dune::PDELab::ConvectionDiffusionBoundaryConditions::Neumann;
  }

  typename Traits::RangeFieldType g(const typename Traits::ElementType& e, const typename Traits::DomainType& x) const
  {
    return e.geometry().global(x)[1] < 1e-8 ? 1 : 0;
  }

private:
  Grid::LeafGridView gv_;
  const std::vector<Element>& elements_;
  bool convection_;
  bool streamline_diffusion_;
};

// Adds the dofs with marked != 0 on any rank to the constraints. A rank can have a constrained dof without having the
// boundary face or the fin that constrains it, but Mat::zero_rows() needs it on every rank that has the dof.
template <class GFS, class CC>
void constrain(const GFS& gfs, Dune::PDELab::Backend::Vector<GFS, double>& marked, CC& cc)
{
  for (const auto& [dof, row] : cc) marked[dof] = 1;
  Dune::PDELab::AddDataHandle<GFS, Dune::PDELab::Backend::Vector<GFS, double>> add(gfs, marked);
  gfs.gridView().communicate(add, Dune::InteriorBorder_InteriorBorder_Interface, Dune::ForwardCommunication);
  typename CC::key_type dof;
  dof.push_back(0);
  for (std::size_t i = 0; i < marked.N(); ++i) {
    dof[0] = i;
    if (marked[dof] != 0) cc[dof]; // an empty row, the dof is zero in the correction
  }
}

void run(const Dune::ParameterTree& config, const Dune::MPIHelper& helper, std::unique_ptr<Grid>& grid)
{
  using RF = double;
  Fins fins;
  make_grid(config, helper, grid, fins);
  const auto gv = grid->leafGridView();
  const auto& comm_world = gv.comm();

  // All functions use the same space, the linear finite elements on the elements of this rank
  using ES = Dune::PDELab::OverlappingEntitySet<Grid::LeafGridView>;
  using FEM = Dune::PDELab::PkLocalFiniteElementMap<ES, double, RF, 1>;
  using GFS = Dune::PDELab::GridFunctionSpace<ES, FEM, Dune::PDELab::ConformingDirichletConstraints, Dune::PDELab::ISTL::VectorBackend<>>;
  using CC = GFS::ConstraintsContainer<RF>::Type;
  using X = Dune::PDELab::Backend::Vector<GFS, RF>;
  using MBE = Dune::PDELab::ISTL::BCRSMatrixBackend<>; // part of the type of the grid operators, PDELab assembles no matrix

  ES es(gv);
  FEM fem(es);
  GFS gfs(es, fem);
  gfs.name("u");
  auto comm = make_communication(gfs);

  // An element is a fin if its ancestor in the coarse mesh is one
  std::vector<Element> elements(gv.size(0));
  const auto kappa_background = config.get("problem.kappa_background", 1e-4);
  double air = 0; // the volume
  for (const auto& e : Dune::elements(es)) {
    auto ancestor = e;
    while (ancestor.hasFather()) ancestor = ancestor.father();
    auto& element = elements[gv.indexSet().index(e)];
    element.fin = fins.contains(grid->globalIdSet().id(ancestor));
    element.kappa = element.fin ? 1 : kappa_background;
    if (!element.fin) air += e.geometry().volume();
  }
  air = comm_world.sum(air);

  // The flow: solve for psi, then set b and tau on every element
  const auto velocity_scale = config.get("problem.velocity_scale", 1.);
  X psi(gfs, 0.0);
  double peclet = 0; // the largest mesh Peclet number
  if (velocity_scale != 0) {
    ddm::examples::TimedPhase phase("flow");
    using Params = FlowParameters<ES, RF>;
    Params params;

    CC cc;
    Dune::PDELab::constraints(Dune::PDELab::ConvectionDiffusionBoundaryConditionAdapter<Params>(params), gfs, cc);
    X marked(gfs, 0.0);
    Dune::PDELab::LocalFunctionSpace<GFS> lfs(gfs);
    Dune::PDELab::LFSIndexCache<Dune::PDELab::LocalFunctionSpace<GFS>> dofs(lfs);
    for (const auto& e : Dune::elements(es)) {
      if (!elements[gv.indexSet().index(e)].fin) continue;
      lfs.bind(e);
      dofs.update();
      for (std::size_t i = 0; i < dofs.size(); ++i) marked[dofs.containerIndex(i)] = 1;
    }
    constrain(gfs, marked, cc);

    using LOP = Dune::PDELab::ConvectionDiffusionFEM<Params, FEM>;
    LOP lop(params);
    Dune::PDELab::GridOperator<GFS, GFS, LOP, MBE, RF, RF, RF, CC, CC> go(gfs, cc, gfs, cc, lop, MBE(9));
    auto A = ddm::examples::assemble_jacobian(config, go, psi, comm);
    auto r = ddm::examples::assemble_residual(go, psi, *A);
    auto d = A->create_domain_vector();
    auto solver = ddm::create_solver<RF>(config.sub("flow.solver"), A, ddm::create_prec<RF>(config.sub("flow.prec"), A));
    solver->solve(r, d);
    ddm::examples::check_converged(*solver);
    DDM_CHECK(solver->last_result().converged, "ex9: the solver for the flow did not converge, see the options in [flow]");

    // psi = 0 - d, and r^T d = psi^T A psi is the integral of |grad psi|^2 = |b|^2
    RF integral = 0;
    comm->dot(r, d, integral);
    ddm::examples::copy(d, psi);
    psi *= -velocity_scale / std::sqrt(integral / air);

    Dune::PDELab::DiscreteGridFunctionGradient<GFS, X> grad_psi(gfs, psi);
    for (const auto& e : Dune::elements(es)) {
      auto& [fin, kappa, b, tau] = elements[gv.indexSet().index(e)];
      if (fin) continue;
      const auto center = referenceElement(e.geometry()).position(0, 0);
      Dune::FieldVector<RF, dim> grad;
      grad_psi.evaluate(e, center, grad);
      b[0] = grad[1];
      b[1] = -grad[0];

      // sum = sum_i |b . grad phi_i| = 2 |b| / h_K. The gradients of the hat functions are the rows of the inverse Jacobian
      // and minus their sum.
      Dune::FieldVector<RF, dim> c;
      e.geometry().jacobianInverseTransposed(center).mtv(b, c);
      double sum = 0;
      for (auto ci : c) sum += ci;
      sum = std::abs(sum) + c.one_norm();
      if (sum == 0) continue;
      const auto P = b.two_norm2() / (kappa * sum);
      tau = P > 1 ? (1 - 1 / P) / sum : 0;
      peclet = std::max(peclet, P);
    }
    peclet = comm_world.max(peclet);
  }
  if (comm_world.rank() == 0)
    std::cout << std::format("{}D, kappa 1 in the fins and {} in the air, velocity scale {}, mesh Peclet number up to {:.3g}", dim, kappa_background, velocity_scale, peclet) << std::endl;

  // The convection-diffusion problem and the energy
  using Params = Parameters<ES, RF>;
  const auto energy = config.get("problem.energy", std::string("symmetric_part"));
  DDM_CHECK(energy == "symmetric_part" || energy == "diffusion", "ex9: unknown problem.energy `{}`, known: symmetric_part, diffusion", energy);
  Params params(gv, elements, true, true);
  Params params_energy(gv, elements, false, energy == "symmetric_part");
  using LOP = Dune::PDELab::ConvectionDiffusionFEM<Params, FEM>;
  LOP lop(params);
  LOP lop_energy(params_energy);

  CC cc;
  Dune::PDELab::constraints(Dune::PDELab::ConvectionDiffusionBoundaryConditionAdapter<Params>(params), gfs, cc);
  X marked(gfs, 0.0);
  constrain(gfs, marked, cc);

  using GO = Dune::PDELab::GridOperator<GFS, GFS, LOP, MBE, RF, RF, RF, CC, CC>;
  GO go(gfs, cc, gfs, cc, lop, MBE(9));
  GO go_energy(gfs, cc, gfs, cc, lop_energy, MBE(9));

  // As in PDELab, we solve for a correction: x0 has the Dirichlet values, with the Jacobian A and the residual r at x0,
  // A d = r gives the solution x0 - d
  X x0(gfs, 0.0);
  Dune::PDELab::interpolate(Dune::PDELab::ConvectionDiffusionDirichletExtensionAdapter<Params>(es, params), gfs, x0);
  auto A = ddm::examples::assemble_jacobian(config, go, x0, comm);
  A->attach_symmetric_matrix(ddm::examples::assemble_jacobian(config, go_energy, x0, comm));
  auto r = ddm::examples::assemble_residual(go, x0, *A);

  // Make the VTK writer before the preconditioner, because the preconditioner can pass vectors to the debug sink
  using DGF = Dune::PDELab::DiscreteGridFunction<GFS, X>;
  Dune::VTKWriter writer(gv);
  const auto add_to_writer = [&](std::string_view name, const ddm::Vec<RF>& v) {
    auto u = std::make_shared<X>(gfs, 0.0);
    ddm::examples::copy(v, *u);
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

  // The exact solution lies between 0 and 1. Streamline diffusion is not monotone, so the discrete solution can leave this
  // range in layers that the mesh does not resolve.
  double u_min = 0;
  double u_max = 0;
  {
    const auto view = x.host_view(ddm::read);
    const auto [min, max] = std::minmax_element(view.begin(), view.end());
    u_min = comm_world.min(*min);
    u_max = comm_world.max(*max);
  }
  const auto n = comm->count_owners();
  if (comm_world.rank() == 0) std::cout << std::format("Dofs: {}, ranks: {}, u between {:.4f} and {:.4f}", n, comm_world.size(), u_min, u_max) << std::endl;
  ddm::examples::write_results(config, *solver,
                               {{"dofs", std::to_string(n)}, {"mesh peclet max", std::format("{:.6e}", peclet)}, {"u min", std::format("{:.6e}", u_min)}, {"u max", std::format("{:.6e}", u_max)}});

  // VTK output of the solution, the flow and the coefficient
  if (!config.get("output.vtk", true)) return;
  add_to_writer("u", x);
  auto psi_vec = A->create_domain_vector();
  ddm::examples::copy(psi, psi_vec);
  add_to_writer("psi", psi_vec);
  std::vector<double> kappa(elements.size());
  std::vector<double> speed(elements.size());
  for (std::size_t i = 0; i < elements.size(); ++i) {
    kappa[i] = elements[i].kappa;
    speed[i] = elements[i].b.two_norm();
  }
  writer.addCellData(kappa, "kappa");
  writer.addCellData(speed, "speed");
  std::vector<int> ranks(gv.size(0), comm_world.rank());
  writer.addCellData(ranks, "Rank");
  writer.write(config.get("output.vtk_name", std::string(dim == 2 ? "ex9" : "ex9_3d")));
}
} // namespace

int main(int argc, char** argv)
{
  return ddm::examples::run_example<Grid>(argc, argv, run);
}

// Runs of ctest -L examples, each with every rank count in DDM_EXAMPLE_RANKS (see examples/CMakeLists.txt):
// RUN: -config examples/ini/methods/geneo.ini -flow.prec.type schwarz -grid.refine 0
// RUN: -config examples/ini/methods/geneo.ini -problem.velocity_scale 0 -flow.prec.type schwarz -grid.refine 0
// RUN: -config examples/ini/methods/msgfem.ini -flow.prec.type schwarz -grid.refine 0
// RUN: -config examples/ini/methods/msgfem.ini -problem.energy diffusion -flow.prec.type schwarz -grid.refine 0
// RUN: -config examples/ini/methods/msgfem_ring.ini -flow.prec.type schwarz -output.json results.json
