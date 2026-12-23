#pragma once

#include "ddm/impl/prec/coarse_spaces/common.hh"
#include "ddm/logger.hh"
#include "ddm/mat/mat.hh"
#include "ddm/prec/prec.hh"
#include "ddm/registry.hh"

#include <dune/common/parametertree.hh>
#include <memory>
#include <string>
#include <utility>

namespace ddm {
/// The coarse corrections of TwoLevelSchwarzPrec by the name of their coarse space, see register_coarse_space()
/// @ingroup extending
template <class T>
using CoarseSpaceRegistry = Registry<std::unique_ptr<Prec<T>>, const FineLevel<T>&, std::shared_ptr<const Mat<T>>>;

/** Registers a coarse space: `coarse_space_type = name` in the subtree of TwoLevelSchwarzPrec selects it.
 *
 *  @param name       the name of the coarse space
 *  @param build      builds the coarse space, `build(config, fine, A)` with the subtree `coarse_space`, the FineLevel and
 *                    the matrix. Collective.
 *  @param correction makes the coarse correction with it, `correction(config, fine, A, space)` with the subtree `coarse`
 *                    and the result of `build`, returns a std::unique_ptr<Prec<T>>. Collective.
 *
 *  @ingroup extending
 */
template <class T, class Build, class Correction>
void register_coarse_space(std::string name, Build build, Correction correction)
{
  CoarseSpaceRegistry<T>::instance().add(std::move(name), [build, correction](const Dune::ParameterTree& config, const FineLevel<T>& fine, std::shared_ptr<const Mat<T>> A) {
    auto& logger = Logger::get();
    auto space = [&] {
      Logger::ScopedLog sl{logger.registerOrGetEvent("Two-level Schwarz", "coarse space")};
      return build(config.sub("coarse_space"), fine, A);
    }();
    logger.record_memory("after coarse space");
    logger.phase_barrier(fine.overlap->comm->mpi_comm());
    return correction(config.sub("coarse"), fine, A, std::move(space));
  });
}

/** Builds the coarse space `type` and the coarse correction with it. Collective.
 *
 *  @param type   the name of the coarse space, see register_coarse_space()
 *  @param config the subtree of TwoLevelSchwarzPrec
 *  @param fine   the fine level
 *  @param A      the matrix
 */
template <class T>
std::unique_ptr<Prec<T>> create_coarse_correction(const std::string& type, const Dune::ParameterTree& config, const FineLevel<T>& fine, std::shared_ptr<const Mat<T>> A)
{
  initialize();
  return CoarseSpaceRegistry<T>::instance().create_type("coarse space", type, config, fine, std::move(A));
}
} // namespace ddm
