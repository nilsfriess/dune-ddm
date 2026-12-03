#pragma once

#include <cassert>
#include <dune/istl/preconditioners.hh>
#include <dune/istl/solvercategory.hh>

#if HAVE_DUNE_PDELAB
#include "coarsespaces/coarse_spaces.hh"
#include "combined_preconditioner.hh"
#include "dof_merge.hh"
#include "galerkin_preconditioner.hh"
#include "nonoverlapping_operator.hh"
#include "overlap_extension.hh"
#include "pdelab_helper.hh"
#include "schwarz.hh"

#include <dune/common/parametertree.hh>
#include <dune/istl/preconditioner.hh>
#include <dune/pdelab/backend/istl/novlpistlsolverbackend.hh>
#include <dune/pdelab/backend/istl/parallelhelper.hh>
#include <dune/pdelab/backend/solver.hh>
#include <dune/pdelab/gridfunctionspace/genericdatahandle.hh>
#include <dune/pdelab/gridfunctionspace/interpolate.hh>
#include <dune/pdelab/solver/newton.hh>
#include <memory>

#include <iomanip>
#include <sstream>

// Wrapper for usage in PDELab's Newton solver
template <class Mat, class Vec>
class TwoLevelSchwarzSolver : public Dune::PDELab::LinearResultStorage {
  using NativeMat = Dune::PDELab::Backend::Native<Mat>;
  using NativeVec = Dune::PDELab::Backend::Native<Vec>;

  using Communication = Dune::OwnerOverlapCopyCommunication<std::size_t, int>;

  using FineLevel = SchwarzPreconditioner<NativeMat, NativeVec, Communication>;
  using CoarseLevel = GalerkinPreconditioner<NativeVec, Communication>;

public:
  template <class GFS, class CC>
  explicit TwoLevelSchwarzSolver(const GFS& gfs, const CC& cc, const Dune::ParameterTree& ptree, const std::string& subtree_name = "twolevelschwarz", bool matrix_is_additive = true)
      : subtree(ptree.sub(subtree_name))
      , matrix_is_additive(matrix_is_additive)
  {
    using Dune::PDELab::Backend::Native;
    using Dune::PDELab::Backend::native;

    Vec tmp(gfs); // want to get the number of local DoF
    merge = std::make_unique<DofMerge<NativeMat, NativeVec>>(make_communication(gfs), native(tmp).N());
    novlp_comm = merge->communication();                       // merged one, or the full one if not active

    std::vector<Vec> template_vecs(4, gfs);
    Dune::PDELab::interpolate([](auto&&) { return 1; }, gfs, template_vecs[0]);
    Dune::PDELab::interpolate([](auto&& x) { return x[0]; }, gfs, template_vecs[1]);
    Dune::PDELab::interpolate([](auto&& x) { return x[1]; }, gfs, template_vecs[2]);
    Dune::PDELab::interpolate([](auto&& x) { return x[0] * x[1]; }, gfs, template_vecs[3]);
    std::for_each(template_vecs.begin(), template_vecs.end(), [&](auto&& v) { Dune::PDELab::set_constrained_dofs(cc, 0., v); });

    native_template_vecs.resize(template_vecs.size(), NativeVec(merge->size()));
    for (std::size_t t = 0; t < template_vecs.size(); ++t) {
      if (merge->active()) merge->reduce(native(template_vecs[t]), native_template_vecs[t]);
      else native_template_vecs[t] = native(template_vecs[t]);
    }
  }

  void apply(Mat& A, Vec& z, Vec& r, typename Dune::template FieldTraits<typename Vec::ElementType>::real_type reduction)
  {
    using Dune::PDELab::Backend::Native;
    using Dune::PDELab::Backend::native;
    using Op = NonOverlappingOperator<NativeMat, NativeVec, NativeVec, Communication>;

    std::shared_ptr<NativeMat> As = merge->active() ? merge->assemble(native(A)) : A.storage();
    if (!matrix_is_additive) ::make_additive(*As, *novlp_comm);

    // If it's the first time this function is called, create the overlapping matrix.
    // In the subsequent calls, we only update the matrix.
    if (!ovlp_comm) {
      Dune::initSolverFactories<Op>();

      int overlap = subtree.get("overlap", 1);
      ovlp_comm = make_overlapping_communication(*novlp_comm, *As, overlap).first;

      // Create a communicator on the overlapping index set
      typename Communication::AllSet allset;
      interface_ext.build(ovlp_comm->remoteIndices(), allset, allset);
      varcomm = std::make_unique<Dune::VariableSizeCommunicator<>>(interface_ext);

      CreateMatrixDataHandle cmdh(*As, ovlp_comm->indexSet());
      varcomm->forward(cmdh);
      A_ovlp = std::make_shared<NativeMat>(cmdh.getOverlappingMatrix());

      AddMatrixDataHandle amdh(*As, *A_ovlp, ovlp_comm->indexSet());
      varcomm->forward(amdh);

      pou = std::make_shared<PartitionOfUnity>(*A_ovlp, *ovlp_comm, subtree.sub("pou"), overlap);

      // Extend the template vectors that were created in the constructor to the overlapping
      // subdomains.

      std::vector<NativeVec> extended_template_vecs(native_template_vecs.size(), NativeVec(A_ovlp->N()));
      for (std::size_t i = 0; i < native_template_vecs.size(); ++i) {
        extended_template_vecs[i] = 0;
        for (std::size_t j = 0; j < native_template_vecs[i].N(); ++j) extended_template_vecs[i][j] = native_template_vecs[i][j];
        ovlp_comm->copyOwnerToAll(extended_template_vecs[i], extended_template_vecs[i]);
      }
      native_template_vecs = std::move(extended_template_vecs);
    }
    else {
      // Update the overlapping matrix for subsequent calls
      *A_ovlp = 0;
      AddMatrixDataHandle amdh(*As, *A_ovlp, ovlp_comm->indexSet());
      varcomm->forward(amdh);
    }

    // Set up the preconditioner
    POUCoarseSpace coarse_space(native_template_vecs, *pou);
    auto fine = std::make_shared<FineLevel>(A_ovlp, ovlp_comm, pou, subtree, "fine");
    fine->novlp_comm = novlp_comm;

    auto prec = std::make_shared<CombinedPreconditioner<NativeVec>>(subtree, "");
    auto op = std::make_shared<Op>(As, novlp_comm);
    prec->set_op(op);
    prec->add(fine);

    bool tls = subtree.get("TwoLevel", (bool) true);
    if (tls){
      // std::cout << "pass coarse grid correction" << std::endl;
      auto coarse = std::make_shared<CoarseLevel>(*A_ovlp, coarse_space.get_basis(), ovlp_comm, subtree, "coarse");
      prec->add(coarse);
    }

    // Set up the solver
    int rank = ovlp_comm->communicator().rank();
    Dune::ParameterTree solver_subtree;
    if (subtree.hasSub("solver")) { solver_subtree = subtree.sub("solver"); }
    else {
      solver_subtree["type"] = "restartedgmressolver";
      solver_subtree["restart"] = "30";
      solver_subtree["maxit"] = "1000";
      solver_subtree["verbose"] = "0";
    }
    solver_subtree["verbose"] = rank == 0 ? solver_subtree["verbose"] : "0"; // verbosity is only set on MPI root rank

    // Precision not loss by passing to istl
    std::ostringstream red;
    red << std::setprecision(17) << reduction;   // 1e-8 -> "1e-08", no digits lost
    solver_subtree["reduction"] = red.str();

    auto solver = Dune::getSolverFromFactory(op, solver_subtree, prec);

    // Make the rhs consistent (this is how the preconditioner, nonoverlapping operator and scalar product expect it)
    // Solve the linear system
    Dune::InverseOperatorResult stat;
    if (merge->active()) {
      NativeVec d(merge->size()), x(merge->size());
      merge->reduce(native(r), d);
      merge->reduce(native(z), x);
      novlp_comm->addOwnerCopyToAll(d, d);
      solver->apply(x, d, reduction, stat);
      merge->prolong(x, native(z));       // solution to all copies
    }
    else {
      auto& d = native(r);
      novlp_comm->addOwnerCopyToAll(d, d);
      solver->apply(native(z), d, reduction, stat);
    }
    res.converged = stat.converged;
    res.iterations = stat.iterations;
    res.elapsed = stat.elapsed;
    res.reduction = stat.reduction;
    res.conv_rate = stat.conv_rate;
  }

  typename Vec::ElementType norm(const Vec& v) const
  {
    using Dune::PDELab::Backend::Native;
    using Dune::PDELab::Backend::native;

    // Make vector consistent before computing norm
    NativeVec x = merge->active() ? NativeVec(merge->size()) : native(v);
    if (merge->active()) merge->reduce(native(v), x);
    novlp_comm->addOwnerCopyToOwnerCopy(x, x);
    return novlp_comm->norm(x);
  }

private:
  std::shared_ptr<NativeMat> A_ovlp;
  std::shared_ptr<PartitionOfUnity> pou;

  std::shared_ptr<Communication> novlp_comm;
  std::shared_ptr<Communication> ovlp_comm;

  Dune::Interface interface_ext;
  std::unique_ptr<Dune::VariableSizeCommunicator<>> varcomm;

  std::vector<NativeVec> native_template_vecs;

  Dune::ParameterTree subtree;
  std::unique_ptr<DofMerge<NativeMat, NativeVec>> merge;

  bool matrix_is_additive;
};
#endif // HAVE_DUNE_PDELAB
