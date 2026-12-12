#pragma once

#include "ddm/aggregation.hh"
#include "ddm/check.hh"
#include "ddm/coarse_elements.hh"
#include "ddm/coarse_level.hh"
#include "ddm/coarse_space.hh"
#include "ddm/impl/prec/galerkin.hh"
#include "ddm/impl/prec/two_level_schwarz.hh"
#include "ddm/index.hh"
#include "ddm/logger.hh"
#include "ddm/mat/mat.hh"
#include "ddm/prec/prec.hh"
#include "ddm/region.hh"
#include "ddm/unique_comm.hh"
#include "ddm/vec/vec.hh"

#include <algorithm>
#include <cctype>
#include <dune/common/parametertree.hh>
#include <dune/istl/solvercategory.hh>
#include <format>
#include <limits>
#include <memory>
#include <mpi.h>
#include <optional>
#include <set>
#include <string>
#include <utility>

namespace ddm {
namespace detail {
// Copies every value of src into dst, with prefix in front of its key
inline void copy_values(const Dune::ParameterTree& src, Dune::ParameterTree& dst, const std::string& prefix = "")
{
  for (const auto& key : src.getValueKeys()) dst[prefix + key] = src[key];
  for (const auto& sub : src.getSubKeys()) copy_values(src.sub(sub), dst, prefix + sub + ".");
}

// True for the names of the subtrees of the levels: "level" followed by digits
inline bool is_level_key(const std::string& key)
{
  return key.size() > 5 && key.starts_with("level") && std::all_of(key.begin() + 5, key.end(), [](unsigned char c) { return std::isdigit(c); });
}
} // namespace detail

/** Multilevel Schwarz preconditioner: the two-level Schwarz method (see TwoLevelSchwarzPrec) on every level, whose
 *  coarse problem is solved approximately by the method of the next level, applied once (see NextLevelSolve). The
 *  coarse problem of the last level is solved directly on rank 0 of that level (see CoarseCorrection).
 *
 *  Level 0 is the matrix A, which needs its element blocks (see Mat::element_blocks()) if there are more than two
 *  levels. Level l + 1 is built from level l (see coarse_level.hh): its subdomains are aggregates of the subdomains of
 *  level l (see aggregate_blocks()), its matrix is P_l^H A_l P_l with the coarse space P_l of level l, distributed over
 *  the hosts of the aggregates (see next_level_matrix()), and the overlap of its subdomains consists of layers of whole
 *  blocks (see next_level_layout()). If A has a symmetric part (see Mat::attach_symmetric_matrix()), which then also
 *  needs its element blocks, P_l^H A_sym,l P_l is the symmetric part of level l + 1, so that the coarse spaces of all
 *  levels use it (e.g. MS-GFEM with method two_sided for non-symmetric or indefinite problems).
 *
 *  `levels` counts all levels, also the coarsest one, whose matrix is only built on rank 0 of the level before: with
 *  two levels, this is the two-level method. Without `levels`, the number of levels is not limited, and the first level
 *  N >= 1 with at most `max_coarse_size` unknowns is the coarsest one: it is not built as a Schwarz level, the coarse
 *  problem of level N - 1 is solved directly. A level is also not built if one of its subdomains would cover the whole
 *  level (see some_subdomain_covers_all()), e.g. if it would have a single subdomain; then the coarse problem of the
 *  level before is solved directly, too. So there can be fewer levels than `levels` (see levels()).
 *
 *  Config: everything except `type`, `levels`, `max_coarse_size` and the subtrees `levelN` is the config of the
 *  two-level method of every level (see TwoLevelSchwarzPrec), the subtree `levelN` overrides it for level N (see
 *  level_config()). In addition:
 *  - levels:          the maximum number of levels, at least 2 (default: no maximum)
 *  - max_coarse_size: a level with at most this many unknowns is solved directly (default 2000 if `levels` is not set,
 *                     otherwise 0, i.e. only `levels` and the rules above decide)
 *  - aggregate_size:  the number of subdomains of level N - 1 in a subdomain of level N, about (default 16, see
 *                     aggregate_blocks())
 *  - mat:             the type of the matrix of level N (see create_mat())
 *  - block_graph_dot: if set, the block graph of level N - 1 is written to this file, with the subdomains of level N as
 *                     its aggregates (see write_block_graph_dot())
 *  The last three only for the levels N >= 1. Defaults that differ from the two-level method: coarse_mode deflated and
 *  fine.variant restricted; on the levels N >= 1 also overlap 2 (layers of blocks) and pou.type boolean, unless the
 *  config sets fine.overlap or fine.pou.type. The direct solve of the coarsest level is configured with the subtree
 *  `coarse` of the level before (see CoarseCorrection).
 *
 *  The events and stats of level N >= 1 have the prefix "LN" (see logger::ScopedContext), also those of the
 *  construction of its matrix.
 */
template <class T>
class MultilevelSchwarzPrec final : public Prec<T> {
public:
  // Collective
  MultilevelSchwarzPrec(const Dune::ParameterTree& config, std::shared_ptr<const Mat<T>> A)
      : Prec<T>(std::move(A))
      , config_(config)
      , max_levels_(config.get("levels", std::numeric_limits<int>::max()))
      , max_coarse_size_(config.get<Index>("max_coarse_size", config.hasKey("levels") ? 0 : default_max_coarse_size))
  {
    DDM_CHECK(max_levels_ >= 2, "multilevel schwarz: levels must be at least 2, got {}", max_levels_);
    DDM_CHECK(max_coarse_size_ >= 0, "multilevel schwarz: max_coarse_size must not be negative, got {}", max_coarse_size_);
    // Without `levels`, build_level() checks it once level 1 is too large to be solved directly
    DDM_CHECK(!config.hasKey("levels") || max_levels_ == 2 || this->mat()->element_blocks() != nullptr,
              "multilevel schwarz: more than two levels need the element blocks of the matrix, assemble it with -record_values enabled");
    Logger::ScopedLog sl{Logger::get().registerOrGetEvent("Multilevel Schwarz", "setup")};
    top_ = std::make_unique<TwoLevelSchwarzPrec<T>>(level_config(config_, 0), this->mat(), std::nullopt, next_level_builder(0));
    // A rank only counts the levels it took part in building
    MPI_Allreduce(MPI_IN_PLACE, &levels_, 1, MPI_INT, MPI_MAX, this->mat()->communication()->communication_pattern().communicator());
    logger::info("Multilevel Schwarz: {} levels (levels {}, max_coarse_size {})", levels_, config.get<std::string>("levels", "not set"), max_coarse_size_);
    Logger::get().set_stat("Multilevel Schwarz/levels", static_cast<double>(levels_));
  }

  // On a single rank, the matrix is sequential, and so is the preconditioner
  Dune::SolverCategory::Category category() const override
  {
    return this->mat()->category();
  }

  // The number of levels that were built, including the coarsest one, which is solved directly. The same on all ranks
  int levels() const
  {
    return levels_;
  }

  /** The config of the two-level method of a level: the defaults (see above), overridden by `config` without `type`,
   *  `levels`, `max_coarse_size` and the subtrees `levelN`, overridden by the subtree `levelN` of the level.
   */
  static Dune::ParameterTree level_config(const Dune::ParameterTree& config, int level)
  {
    Dune::ParameterTree result;
    for (const auto& key : config.getValueKeys())
      if (key != "type" && key != "levels" && key != "max_coarse_size") result[key] = config[key];
    for (const auto& sub : config.getSubKeys())
      if (!detail::is_level_key(sub)) detail::copy_values(config.sub(sub), result, sub + ".");
    if (const auto name = std::format("level{}", level); config.hasSub(name)) detail::copy_values(config.sub(name), result);

    // A default only if neither the key nor its alias is set
    const auto set_default = [&](const std::string& key, const std::string& value, const std::string& alias = {}) {
      if (!result.hasKey(key) && (alias.empty() || !result.hasKey(alias))) result[key] = value;
    };
    set_default("coarse_mode", "deflated");
    set_default("fine.variant", "restricted");
    if (level >= 1) {
      set_default("overlap", "2", "fine.overlap");
      set_default("pou.type", "boolean", "fine.pou.type");
      set_default("aggregate_size", "16");
    }
    return result;
  }

  /** The default of max_coarse_size without `levels`. Even a dense LU factorization of 2000 unknowns takes only about
   *  5 GFlop. In 2D (ex0, MS-GFEM, nev 8, 32 ranks), UMFPACK factorized coarse problems of 2048, 4096 and 8192 unknowns
   *  in 0.08, 0.3 and 1.1 s, while building one more level instead cost less than 0.05 s.
   */
  static constexpr Index default_max_coarse_size = 2000;

private:
  // Builds level `level` + 1 for level `level`, or nothing if level + 1 is the coarsest one, which is solved directly
  typename TwoLevelSchwarzPrec<T>::NextLevelBuilder next_level_builder(int level)
  {
    if (level + 2 >= max_levels_) return {};
    return [this, level](const Mat<T>& A, const CoarseSpace<T>& cs) { return build_level(level + 1, A, cs); };
  }

  /** Builds level `level` from the matrix A and the coarse space cs of the level before, and returns the solve of the
   *  coarse problem of the level before on it; nullptr if the level is not built (see above). Collective on the
   *  communicator of A.
   */
  std::unique_ptr<CoarseSolve<T>> build_level(int level, const Mat<T>& A, const CoarseSpace<T>& cs)
  {
    const auto config = level_config(config_, level);
    const logger::ScopedContext context(std::format("L{}", level));
    const auto& numbering = cs.numbering();
    const auto& comm = *cs.overlap()->comm;
    MPI_Comm mpi_comm = comm.communication_pattern().communicator();
    // Only rank 0 of the level before, which need not be rank 0 of MPI_COMM_WORLD, logs
    const auto log = [&](const std::string& message) {
      if (comm.rank() == 0) logger::info_all("{}", message);
    };

    const Index size = numbering.vector_offsets.back();
    if (size <= max_coarse_size_) {
      log(std::format("Level {} has {} unknowns, at most max_coarse_size = {}: the coarse problem of level {} is solved directly", level, size, max_coarse_size_, level - 1));
      return nullptr;
    }
    DDM_CHECK(A.element_blocks() != nullptr,
              "multilevel schwarz: level {} has {} unknowns, more than max_coarse_size = {}, and building it needs the element blocks of the matrix of level {}: assemble the "
              "matrix with -record_values enabled, raise max_coarse_size or set levels 2",
              level, size, max_coarse_size_, level - 1);

    const auto rows = detail::nonzero_rows(cs, detail::neighbour_basis(cs));
    const auto keys = element_keys(A, rows);
    const auto graph = block_graph(cs, keys);
    const auto aggregates = aggregate_blocks(cs, graph, config.get<Index>("aggregate_size"));
    if (config.hasKey("block_graph_dot")) write_block_graph_dot(cs, graph, config["block_graph_dot"], aggregates.of_block);
    if (aggregates.count == 1) {
      log(std::format("Level {} would have a single subdomain, the coarse problem of level {} is solved directly", level, level - 1));
      return nullptr;
    }

    const auto hosts = aggregate_hosts(cs, aggregates);
    const auto hosted = coarse_elements_on_hosts(cs, keys, coarse_elements(A, cs, rows, keys), aggregates, hosts);
    const auto blocks = hosted_blocks(cs, aggregates, hosts);
    const UniqueComm next_comm = split_hosts(mpi_comm, hosts);
    const std::shared_ptr<Mat<T>> M = next_level_matrix<T>(config.sub("mat"), numbering, hosted, blocks, hosts, next_comm.get());

    // The symmetric part of A (see Mat::attach_symmetric_matrix()), which the coarse spaces use instead of A, e.g. the
    // energy matrix of a non-symmetric or indefinite problem: P^H A_sym P, built in the same way, is the symmetric part
    // of the next level
    if (const auto& A_sym = A.get_symmetric_part()) {
      DDM_CHECK(A_sym->element_blocks() != nullptr, "multilevel schwarz: building level {} needs the element blocks of the symmetric part of the matrix of level {}: assemble it with -record_values enabled",
                level, level - 1);
      const auto keys_sym = element_keys(*A_sym, rows);
      const auto hosted_sym = coarse_elements_on_hosts(cs, keys_sym, coarse_elements(*A_sym, cs, rows, keys_sym), aggregates, hosts);
      auto M_sym = next_level_matrix<T>(config.sub("mat"), numbering, hosted_sym, blocks, hosts, next_comm.get());
      if (M) {
        const auto& roots = M->communication()->roots();
        const auto& roots_sym = M_sym->communication()->roots();
        DDM_CHECK(std::ranges::equal(roots, roots_sym, [](const auto& a, const auto& b) { return a.gid == b.gid && a.rank == b.rank; }),
                  "multilevel schwarz: on level {}, the symmetric part has other local indices ({}) than the matrix ({}); the element blocks of the matrix and of its symmetric "
                  "part of level {} have to couple the same dofs",
                  level, roots_sym.size(), roots.size(), level - 1);
        M->attach_symmetric_matrix(std::move(M_sym));
      }
    }

    // On the hosts
    std::optional<SubdomainLayout> layout;
    int covers = 0;
    if (M) {
      const int layers = TwoLevelSchwarzPrec<T>::fine_config(config).template get<int>("overlap");
      layout = next_level_layout(*M, layers, numbering, hosted, blocks);
      covers = some_subdomain_covers_all(*M, layout->subdomains) ? 1 : 0;
    }
    MPI_Allreduce(MPI_IN_PLACE, &covers, 1, MPI_INT, MPI_MAX, mpi_comm);
    if (covers != 0) {
      log(std::format("A subdomain of level {} would cover the whole level, the coarse problem of level {} is solved directly", level, level - 1));
      return nullptr;
    }

    log(std::format("Level {}: {} unknowns, {} subdomains on {} ranks", level, numbering.vector_offsets.back(), aggregates.count, std::set<int>(hosts.begin(), hosts.end()).size()));
    levels_ = std::max(levels_, level + 2);
    std::shared_ptr<Prec<T>> prec;
    if (M) prec = std::make_shared<TwoLevelSchwarzPrec<T>>(config, M, std::move(layout), next_level_builder(level));
    return std::make_unique<NextLevelSolve<T>>(cs, M, std::move(prec));
  }

  void do_apply(Vec<T>& z, const Vec<T>& r) override
  {
    top_->apply(z, r);
  }

  void do_update() override
  {
    TODO("do_update");
  }

  void do_info() const override
  {
    logger::info("Multilevel Schwarz preconditioner, {} levels", levels_);
    logger::increase_indent();
    top_->info();
    logger::decrease_indent();
  }

  Dune::ParameterTree config_;
  int max_levels_;
  Index max_coarse_size_;
  int levels_ = 2; ///< the number of levels built, see levels(); during the construction only those this rank took part in
  std::unique_ptr<TwoLevelSchwarzPrec<T>> top_;
};
} // namespace ddm
