#pragma once

#include "ddm/check.hh"
#include "ddm/index.hh"
#include "ddm/logger.hh"
#include "ddm/mat/block.hh"
#include "ddm/mat/mat.hh"
#include "ddm/prec/prec.hh"
#include "ddm/solver/solver.hh"
#include "ddm/vec/vec.hh"

#include <algorithm>
#include <array>
#include <cstddef>
#include <dune/common/parametertree.hh>
#include <dune/istl/solvercategory.hh>
#include <format>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ddm {
/** Block preconditioner for a matrix with two fields (see Mat::set_fields()), e.g. the velocity and the pressure of a
 *  Stokes problem:
 *
 *    A = [ A_00  A_01 ]
 *        [ A_10  A_11 ]
 *
 *  With the solvers S_0 and S_1 for the diagonal blocks (exact or approximate), z = P^{-1} r is
 *  - lower:    z_0 = S_0 r_0,  z_1 = S_1 (r_1 - A_10 z_0)
 *  - upper:    z_1 = S_1 r_1,  z_0 = S_0 (r_0 - A_01 z_1)
 *  - diagonal: z_0 = S_0 r_0,  z_1 = S_1 r_1
 *
 *  A is the matrix the preconditioner is built from, not necessarily the matrix of the system: for Stokes, its (1, 1)
 *  block is an approximation of the Schur complement (see ex7). The diagonal blocks are taken from A with
 *  extract_block(), so they are matrices of their own, with communication, element blocks and Dirichlet rows, and any
 *  preconditioner works for them, e.g. two-level Schwarz with MS-GFEM for A_00. The coupling block is applied as the
 *  product of all of A with (z_0, 0) or (0, z_1).
 *
 *  If S_0 or S_1 is an iterative solver, P changes from one application to the next and the outer Krylov method must
 *  be a flexible one. Solvers that apply a preconditioner once (solver type direct, the default) keep P fixed.
 *
 *  Config:
 *  - variant:                     lower | upper | diagonal (default lower)
 *  - field0_solver, field0_prec:  config of S_0 (see create_subproblem_solver(), default: exact solve)
 *  - field1_solver, field1_prec:  config of S_1
 */
template <class T>
class BlockTriangularPrec final : public Prec<T> {
public:
  enum class Variant { lower, upper, diagonal };

  // Collective
  BlockTriangularPrec(const Dune::ParameterTree& config, std::shared_ptr<const Mat<T>> A)
      : Prec<T>(std::move(A))
      , config_(config)
      , variant_(parse_variant(config.get("variant", std::string("lower"))))
      , setup_event_(Logger::get().registerOrGetEvent("Block triangular", "setup"))
      , apply_event_(Logger::get().registerOrGetEvent("Block triangular", "apply"))
  {
    const auto& fields = this->mat()->fields();
    DDM_CHECK(!fields.empty(), "block triangular: the matrix has no fields, see Mat::set_fields()");
    DDM_CHECK(std::ranges::all_of(fields, [](int f) { return f == 0 || f == 1; }), "block triangular: the fields must be 0 or 1");
    for (std::size_t f : {0, 1}) indices_[f] = field_indices(*this->mat(), static_cast<int>(f));
    setup();
  }

  Dune::SolverCategory::Category category() const override
  {
    return this->mat()->category();
  }

  // The solver of the diagonal block of field f
  const Solver<T>& solver(std::size_t f) const
  {
    return *solvers_.at(f);
  }

private:
  static Variant parse_variant(std::string_view name)
  {
    if (name == "lower") return Variant::lower;
    if (name == "upper") return Variant::upper;
    DDM_CHECK(name == "diagonal", "block triangular: unknown variant `{}`, known: lower, upper, diagonal", name);
    return Variant::diagonal;
  }

  // Extracts the diagonal blocks and creates their solvers. Collective
  void setup()
  {
    Logger::ScopedLog sl{setup_event_};
    for (std::size_t f : {0, 1}) {
      blocks_[f] = extract_block(*this->mat(), indices_[f]);
      const auto prefix = std::format("field{}_", f);
      solvers_[f] = create_subproblem_solver<T>(config_.sub(prefix + "solver"), config_.sub(prefix + "prec"), blocks_[f]);
      r_[f].emplace(blocks_[f]->create_range_vector());
      z_[f].emplace(blocks_[f]->create_domain_vector());
    }
    x_.emplace(this->mat()->create_domain_vector());
    y_.emplace(this->mat()->create_range_vector());
  }

  // z_f = S_f r_f
  void solve(std::size_t f)
  {
    *z_[f] = T{0};
    solvers_[f]->solve(*r_[f], *z_[f]);
  }

  void do_apply(Vec<T>& z, const Vec<T>& r) override
  {
    Logger::ScopedLog sl{apply_event_};
    for (std::size_t f : {0, 1}) gather(r, indices_[f], *r_[f]);

    if (variant_ == Variant::diagonal) {
      solve(0);
      solve(1);
    }
    else {
      const std::size_t first = variant_ == Variant::lower ? 0 : 1;
      const std::size_t second = 1 - first;
      solve(first);

      // r_second -= A_{second, first} z_first, the rows of the second field of A (z_first, 0)
      *x_ = T{0};
      scatter(*z_[first], indices_[first], *x_);
      this->mat()->apply(*x_, *y_);
      *x_ = r;
      *x_ -= *y_;
      gather(*x_, indices_[second], *r_[second]);
      solve(second);
    }

    // Every index belongs to one of the fields, so this overwrites all of z
    for (std::size_t f : {0, 1}) scatter(*z_[f], indices_[f], z);
  }

  void do_update() override
  {
    setup();
  }

  void do_info() const override
  {
    constexpr std::array names{"lower", "upper", "diagonal"};
    logger::info("Block triangular preconditioner, variant {}", names[static_cast<std::size_t>(variant_)]);
    for (std::size_t f : {0, 1}) {
      logger::info("Field {} ({} rows on this rank):", f, indices_[f].size());
      logger::increase_indent();
      if (solvers_[f]->prec()) solvers_[f]->prec()->info();
      logger::decrease_indent();
    }
  }

  Dune::ParameterTree config_;
  Variant variant_;
  std::array<std::vector<Index>, 2> indices_;         ///< the local indices of A of each field
  std::array<std::shared_ptr<Mat<T>>, 2> blocks_;     ///< the diagonal blocks A_00 and A_11
  std::array<std::shared_ptr<Solver<T>>, 2> solvers_; ///< S_0 and S_1
  std::array<std::optional<Vec<T>>, 2> r_, z_;        ///< right-hand sides and solutions of the blocks
  std::optional<Vec<T>> x_, y_;                       ///< temporaries on all of A
  Logger::Event* setup_event_;
  Logger::Event* apply_event_;
};
} // namespace ddm
