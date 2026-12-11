#pragma once

#include "ddm/check.hh"
#include "ddm/debug/vec_sink.hh"
#include "ddm/logger.hh"
#include "ddm/mat/mat.hh"
#include "ddm/overlap.hh"
#include "ddm/pou.hh"
#include "ddm/prec/prec.hh"
#include "ddm/region.hh"
#include "ddm/solver/solver.hh"
#include "ddm/vec/vec.hh"

#include <algorithm>
#include <array>
#include <dune/common/parametertree.hh>
#include <dune/istl/solvercategory.hh>
#include <memory>
#include <mpi.h>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace ddm {
/** Additive Schwarz preconditioner: z = sum_i R_i^T A_i^{-1} R_i r, where R_i restricts to the overlapping subdomain
 *  of rank i and A_i = R_i A R_i^T. The restricted variant (RAS) weights the subdomain corrections with the partition
 *  of unity: z = sum_i R_i^T D_i A_i^{-1} R_i r.
 *
 *  The overlapping subdomains are built from the index set of the matrix's communication, extended along the pattern
 *  of the local matrix, and split into local subdomains (see partition_matrix_with_overlap()). They can also be given
 *  (see SubdomainLayout), e.g. on a coarse level of a multilevel method. A_i^{-1} is applied by a sequential solver, so it is inexact unless that solver is exact. The
 *  solver is set up (e.g. A_i is factorised) in the constructor, or with defer_factorization on the first call of
 *  setup_solvers(), get_subdomain_solvers() or apply(). The owner can then choose when the factorisation lives in memory:
 *  TwoLevelSchwarzPrec only sets it up after a coarse space that does not need it (e.g. GenEO), so that it does not add
 *  to the peak memory of the eigensolver. The setup is timed as the event "Schwarz"/"factorize", and also counts as
 *  "Schwarz"/"setup", which therefore always contains the factorisation.
 *
 *  With eliminate_boundary, the subdomain problems have homogeneous Dirichlet conditions on the outermost layer of the
 *  overlapping index set: A_i gets identity rows there (only the rows, so A_i can also be used for harmonic extensions)
 *  and the defect is set to zero there, so the subdomain correction vanishes on that layer.
 *
 *  Config:
 *  - variant:            additive | restricted (default additive)
 *  - overlap:            number of layers added to the index set of the matrix (default 1, restricted needs at least 1).
 *                        With a given layout it is the layout's, a value in the config must agree with it
 *  - local_subdomains:   number of subdomains per MPI rank (default 1), see partition_matrix_with_overlap(). Not used
 *                        with a given layout
 *  - eliminate_boundary: eliminate the outermost layer, see above (default true, only used with overlap >= 1)
 *  - pou:                config of the partition of unity (see partition_of_unity()), only used with overlap >= 1
 *  - subdomain_mat:      config of the subdomain matrix A_i (see create_local_mat_like(), default: the type of A's local
 *                        matrix)
 *  - subdomain_solver:   config of the solver for A_i (see create_subproblem_solver(), default: exact solve)
 *  - subdomain_prec:     config of the preconditioner of that solver (see create_subproblem_solver())
 */
template <class T>
class SchwarzPrec final : public Prec<T> {
public:
  // Collective. The subdomains are built from A, see above
  SchwarzPrec(const Dune::ParameterTree& config, std::shared_ptr<const Mat<T>> A, bool defer_factorization = false)
      : SchwarzPrec(config, std::move(A), std::nullopt, defer_factorization)
  {
  }

  // Collective. The subdomains are the ones of the layout (see SubdomainLayout). The overlap is the layout's number of
  // layers, an overlap in the config must be the same
  SchwarzPrec(const Dune::ParameterTree& config, std::shared_ptr<const Mat<T>> A, SubdomainLayout layout, bool defer_factorization = false)
      : SchwarzPrec(config, std::move(A), std::optional<SubdomainLayout>(std::move(layout)), defer_factorization)
  {
  }

  // On a single rank, the matrix is sequential, and so is the preconditioner
  Dune::SolverCategory::Category category() const override
  {
    return this->mat()->category();
  }

  // Get the overlap object, containing the overlapping communication and the layer information
  std::shared_ptr<const Overlap> get_overlap() const
  {
    return ovlp_;
  }

  // Get the overlapping matrices
  std::vector<std::shared_ptr<const Mat<T>>> get_overlapping_mats() const
  {
    return A_subs_;
  }

  // Get the matrix on the overlapping index set of the rank, i.e. on the union of the local subdomains. If the only
  // local subdomain is the whole overlapping index set (see whole_subdomain()), this is the matrix of that subdomain (so
  // with eliminate_boundary, it has identity rows on the outermost layer)
  std::shared_ptr<const LocalMat<T>> get_full_overlapping_mat() const
  {
    return A_full_;
  }

  // Get the local subdomains (see partition_matrix_with_overlap())
  const std::vector<LocalSubdomain>& get_subdomains() const
  {
    return subdomains_;
  }

  // Get the partitions of unity on the local subdomains (empty with overlap 0)
  std::vector<std::shared_ptr<const Vec<T>>> get_pous() const
  {
    return pous_;
  }

  // Get the number of local subdomains per MPI rank
  int get_local_subdomains() const
  {
    return local_subdomains_;
  }

  // Get the subdomain solvers, sets them up if that has not happened yet (see setup_solvers())
  std::vector<std::shared_ptr<Solver<T>>> get_subdomain_solvers()
  {
    setup_solvers();
    return solvers_;
  }

  // Sets up the subdomain solvers (e.g. factorises A_i) if that has not happened yet. Not collective, the subdomain
  // solver is sequential
  void setup_solvers()
  {
    if (not solvers_.empty()) return;
    Logger::ScopedLog setup{setup_event_};
    Logger::ScopedLog factorize{factorize_event_};
    for (Index i = 0; i < local_subdomains_; ++i) solvers_.emplace_back(create_subproblem_solver<T>(config_.sub("subdomain_solver"), config_.sub("subdomain_prec"), A_subs_[i]));
  }

  // True if the outermost layer is eliminated (see eliminate_boundary), i.e. the subdomain solver also computes harmonic
  // extensions from that layer
  bool eliminates_boundary() const
  {
    return eliminate_boundary_;
  }

private:
  // Collective. Without a layout, the subdomains are built from A
  SchwarzPrec(const Dune::ParameterTree& config, std::shared_ptr<const Mat<T>> A, std::optional<SubdomainLayout> layout, bool defer_factorization)
      : Prec<T>(std::move(A))
      , config_(config)
      , defer_factorization_(defer_factorization)
      , restricted_(parse_variant(config.get("variant", "additive")))
      , layers_(parse_layers(config, layout))
      , eliminate_boundary_(config.get("eliminate_boundary", true) && layers_ >= 1)
      , local_subdomains_(layout ? static_cast<int>(layout->subdomains.size()) : config.get("local_subdomains", 1))
      , ovlp_(layout ? layout->overlap : std::make_shared<const Overlap>(extend_overlap(communication(), this->mat()->local().pattern(), layers_)))
      , subdomains_(layout ? std::move(layout->subdomains) : std::vector<LocalSubdomain>{})
      , apply_event_(Logger::get().registerOrGetEvent("Schwarz", "apply"))
      , solve_event_(Logger::get().registerOrGetEvent("Schwarz", "subdomain solve"))
      , setup_event_(Logger::get().registerOrGetEvent("Schwarz", "setup"))
      , factorize_event_(Logger::get().registerOrGetEvent("Schwarz", "factorize"))
  {
    DDM_CHECK(!restricted_ || layers_ >= 1, "schwarz: the restricted variant needs an overlap of at least 1, got {}", layers_);
    if (layout) check_layout();
    do_update();
  }

  static bool parse_variant(const std::string& variant)
  {
    DDM_CHECK(variant == "additive" || variant == "restricted", "schwarz: unknown variant '{}', expected 'additive' or 'restricted'", variant);
    return variant == "restricted";
  }

  // The number of layers: the layout's if there is one (a value in the config must agree), otherwise the config's
  static int parse_layers(const Dune::ParameterTree& config, const std::optional<SubdomainLayout>& layout)
  {
    if (!layout) return config.get("overlap", 1);
    DDM_CHECK(layout->overlap != nullptr, "schwarz: the subdomain layout has no overlapping index set");
    const int layers = layout->overlap->layers;
    // The arguments of DDM_CHECK are evaluated also if the check passes: config["overlap"] would throw without the key
    DDM_CHECK(!config.hasKey("overlap") || config.get<int>("overlap") == layers, "schwarz: the config asks for overlap {}, but the subdomain layout has {} layers",
              config.get("overlap", std::string{}), layers);
    return layers;
  }

  // Checks the requirements of a given layout (see SubdomainLayout). Collective: the errors are summed over all ranks,
  // so that all of them throw
  void check_layout() const
  {
    const auto n_ext = static_cast<Index>(ovlp_->layer.size());
    const auto& roots = ovlp_->comm->roots();
    const int rank = ovlp_->comm->rank();

    // The ranks whose overlapping index set does not extend the matrix's index set, the local subdomains that are no
    // regions of the overlapping index set (and the ranks without any), and the owned indices outside all cores
    std::array<long long, 3> errors{};
    if (ovlp_->n_original != this->mat()->local().rows() || std::ssize(roots) != n_ext) ++errors[0];
    if (subdomains_.empty()) ++errors[1];
    std::vector<bool> in_core(n_ext, false);
    for (const auto& sd : subdomains_) {
      const bool is_region = sd.region.subdomain_size() == n_ext && std::ssize(sd.layer) == sd.region.size() && std::ranges::all_of(sd.layer, [&](int l) { return l >= 0 && l <= layers_; });
      if (!is_region) {
        ++errors[1];
        continue;
      }
      for (Index k = 0; k < sd.region.size(); ++k)
        if (sd.layer[k] == 0) in_core[sd.region.subdomain_index(k)] = true;
    }
    if (errors[0] == 0)
      for (Index i = 0; i < ovlp_->n_original; ++i)
        if (roots[i].rank == rank && !in_core[i]) ++errors[2];

    MPI_Allreduce(MPI_IN_PLACE, errors.data(), static_cast<int>(errors.size()), MPI_LONG_LONG, MPI_SUM, ovlp_->comm->communication_pattern().communicator());
    DDM_CHECK(errors[0] == 0, "schwarz: on {} ranks, the original indices of the subdomain layout's overlapping index set are not the indices of the matrix", errors[0]);
    DDM_CHECK(errors[1] == 0, "schwarz: {} local subdomains of the subdomain layout (summed over the ranks) are no regions of the overlapping index set with layers from 0 to {}, or a rank has none",
              errors[1], layers_);
    DDM_CHECK(errors[2] == 0, "schwarz: {} indices (summed over the ranks) are owned by a rank but lie in none of the cores of its local subdomains", errors[2]);
  }

  // True if the only local subdomain is the whole overlapping index set, as with local_subdomains 1. Then the subdomain
  // solves work on the vectors of the overlapping index set directly
  bool whole_subdomain() const
  {
    return subdomains_.size() == 1 && subdomains_[0].region.is_subdomain();
  }

  // Called while the members are initialized, so the check has to happen here and not in the constructor body
  const Communication& communication() const
  {
    DDM_CHECK(this->mat()->communication() != nullptr, "schwarz: the matrix has no communication");
    return *this->mat()->communication();
  }

  // Collective
  void do_apply(Vec<T>& z, const Vec<T>& r) override
  {
    setup_solvers(); // before the apply event starts, so a deferred setup is not counted as apply time
    Logger::ScopedLog sl{apply_event_};

    // r is consistent, so the owners of the overlap indices have the right values
    d_full_->copy_n_from(r, ovlp_->n_original);
    ovlp_->comm->broadcast(*d_full_);
    x_full_->zero();

    if (whole_subdomain()) {
      // The only local subdomain is the whole overlapping index set, so the solve works on d_full_ and x_full_ directly
      if (eliminate_boundary_) boundary_masks_[0].pointwise_mult(*d_full_, *d_full_);
      Logger::get().startEvent(solve_event_);
      solvers_[0]->solve(*d_full_, *x_full_);
      Logger::get().endEvent(solve_event_);
      if (restricted_) pous_[0]->pointwise_mult(*x_full_, *x_full_);
    }
    else {
      // Restrict the defect to each local subdomain, solve there and add up the corrections in x_full_
      for (std::size_t j = 0; j < solvers_.size(); ++j) {
        const auto indices = subdomains_[j].region.indices();
        d_full_->multivec().pack_rows(indices, ds_[j].multivec());
        if (eliminate_boundary_) boundary_masks_[j].pointwise_mult(ds_[j], ds_[j]);
        xs_[j].zero();
        Logger::get().startEvent(solve_event_);
        solvers_[j]->solve(ds_[j], xs_[j]);
        Logger::get().endEvent(solve_event_);
        if (restricted_) pous_[j]->pointwise_mult(xs_[j], xs_[j]);
        x_full_->multivec().add_rows(xs_[j].multivec(), indices);
      }
    }

    // Sums the subdomain corrections over all subdomains containing an index, which makes the result consistent
    ovlp_->comm->reduce(*x_full_);
    z.copy_n_from(*x_full_, ovlp_->n_original);
  }

  // Collective. The overlapping index set is kept, the subdomain matrix is rebuilt and its solver is set up again (with
  // defer_factorization only on its next use)
  void do_update() override
  {
    {
      Logger::ScopedLog sl{setup_event_};
      setup_subdomains();
    }
    if (!defer_factorization_) setup_solvers();
  }

  void do_info() const override
  {
    logger::info("Overlapping Schwarz preconditioner ({})", restricted_ ? "restricted" : "additive");
    logger::info("Overlap: {}", layers_);
    logger::info("Eliminate boundary: {}", eliminate_boundary_);
    logger::info("Local subdomains: {}", local_subdomains_);
    {
      logger::increase_indent();
      logger::info("Subdomain solver info");
      {
        logger::increase_indent();
        logger::info("Only for local subdomain 0");
        if (not solvers_.empty()) solvers_[0]->info();
        else logger::info("Not set up yet");
        logger::decrease_indent();
      }
      logger::decrease_indent();
    }
  }

  void setup_subdomains()
  {
    auto A_full = overlapping_matrix(config_.sub("subdomain_mat"), *this->mat(), *ovlp_);
    // The local subdomains only depend on the pattern, so like the overlapping index set they are kept on update
    if (subdomains_.empty()) subdomains_ = partition_matrix_with_overlap(*A_full, *ovlp_, local_subdomains_);

    A_subs_.clear();
    boundary_masks_.clear();
    ds_.clear();
    xs_.clear();
    pous_.clear();
    solvers_.clear(); // belongs to the old subdomain matrices, see setup_solvers()
    // A single local subdomain that is the whole overlapping subdomain shares the matrix. With several, the matrices
    // are copies, because the elimination of the boundary below modifies the matrix and the others are taken from it
    auto A_subs = whole_subdomain() ? std::vector<std::shared_ptr<LocalMat<T>>>{A_full} : submatrices(*A_full, std::span<const LocalSubdomain>(subdomains_));
    for (std::size_t j = 0; j < subdomains_.size(); ++j) {
      const auto& sd = subdomains_[j];
      auto& A_sub = A_subs[j];
      if (eliminate_boundary_) {
        std::vector<Index> boundary;
        for (Index k = 0; k < std::ssize(sd.layer); ++k)
          if (sd.layer[k] == layers_) boundary.push_back(k);
        A_sub->zero_rows(boundary);

        // 1 everywhere, 0 on the eliminated layer, to zero the defect there in apply()
        auto& mask = boundary_masks_.emplace_back(A_sub->create_range_vector());
        mask = T{1};
        {
          auto view = mask.host_view(read_write);
          for (auto k : boundary) view[k] = T{0};
        }
      }
      A_subs_.emplace_back(std::make_shared<const Mat<T>>(config_.sub("subdomain_mat"), std::move(A_sub), nullptr));
      if (!whole_subdomain()) {
        ds_.emplace_back(A_subs_.back()->create_range_vector());
        xs_.emplace_back(A_subs_.back()->create_domain_vector());
      }
    }
    // TODO(20261127-134424): Log subdomain dof numbers for all subdomains
    Logger::get().set_stat("Schwarz/subdomain dofs", static_cast<double>(A_subs_[0]->rows()));
    A_full_ = A_full;
    d_full_.emplace(A_full->create_range_vector());
    x_full_.emplace(A_full->create_domain_vector());

    if (layers_ >= 1) {
      for (auto& pou : partition_of_unity(config_.sub("pou"), *ovlp_, subdomains_, *A_full)) pous_.push_back(std::make_shared<const Vec<T>>(std::move(pou)));

      // Write the POU vector to the debug sink: the sum over the local subdomains of the debug rank
      if (debug::has_vec_sink<T>()) {
        auto pou_ovlp = A_full->create_domain_vector();
        if (debug::vec_sink_debug_rank<T>() == this->mat()->communication()->rank())
          for (std::size_t j = 0; j < subdomains_.size(); ++j) pou_ovlp.multivec().add_rows(pous_[j]->multivec(), subdomains_[j].region.indices());
        ovlp_->comm->reduce(pou_ovlp);
        auto pou_novlp = this->mat()->create_domain_vector();
        pou_novlp.copy_n_from(pou_ovlp, pou_novlp.size());
        debug::add_vec_to_sink("pou", pou_novlp);
      }
    }
  }

  Dune::ParameterTree config_;
  bool defer_factorization_;
  bool restricted_;
  int layers_;
  bool eliminate_boundary_;
  int local_subdomains_;
  std::shared_ptr<const Overlap> ovlp_;

  std::vector<LocalSubdomain> subdomains_;            ///< the local subdomains, see partition_matrix_with_overlap() or SubdomainLayout
  std::shared_ptr<const LocalMat<T>> A_full_;         ///< the matrix on the overlapping index set of the rank (the same object as A_subs_[0]'s if whole_subdomain())
  std::vector<std::shared_ptr<const Mat<T>>> A_subs_; ///< A_subs_[j] is the matrix of local subdomain j
  std::vector<std::shared_ptr<Solver<T>>> solvers_;   ///< solvers_[j] is the solver for A_subs_[j], empty until setup_solvers()
  std::vector<std::shared_ptr<const Vec<T>>> pous_;   ///< pous_[j] is the partition of unity on local subdomain j (empty with overlap 0)
  std::optional<Vec<T>> d_full_;                      ///< defect on the overlapping index set of the rank
  std::optional<Vec<T>> x_full_;                      ///< correction on the overlapping index set of the rank
  std::vector<Vec<T>> ds_;                            ///< defects on the local subdomains (not if whole_subdomain())
  std::vector<Vec<T>> xs_;                            ///< corrections on the local subdomains (not if whole_subdomain())
  std::vector<Vec<T>> boundary_masks_;                ///< per local subdomain: 0 on the eliminated layer, 1 elsewhere (only with eliminate_boundary)

  Logger::Event* apply_event_{nullptr};
  Logger::Event* solve_event_{nullptr};
  Logger::Event* setup_event_{nullptr};
  Logger::Event* factorize_event_{nullptr};
};
} // namespace ddm
