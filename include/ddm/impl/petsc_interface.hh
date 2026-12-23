#pragma once

// Only available if dune-ddm was built with PETSc (DUNE_DDM_HAVE_PETSC)

#include "ddm/impl/petsc_mat.hh"
#include "ddm/index.hh"
#include "ddm/mat/pattern.hh"

#include <span>
#include <vector>

namespace ddm::detail {
/// A vertex, an edge or a face of the interface between the ranks, see interface_components()
struct InterfaceComponent {
  std::vector<Index> dofs; ///< the local indices, in the order of their global numbers
  std::vector<int> ranks;  ///< the ranks that hold the component, ascending (this rank is one of them)
  PetscInt first_dof = 0;  ///< the smallest global number of the dofs, which identifies the component on all ranks
};

/** Splits the interface dofs of this rank, i.e. those it shares with other ranks, into components: two dofs are in the
 *  same component if the same ranks hold them and they are connected in the graph of each of these ranks. The components
 *  are disjoint, and every rank that holds one gets the same dofs in the same order. Dirichlet dofs are in no component.
 *
 *  This is the decomposition that PETSc uses for PCBDDC and its GDSW coarse spaces (PCBDDCGraph).
 *
 *  Collective.
 *
 *  @param numbering the global numbers of the local indices
 *  @param graph     the graph of the local indices. It should contain all couplings between them in the assembled matrix,
 *                   also those that only other ranks assemble
 *  @param dirichlet the local indices of the Dirichlet dofs, every rank that holds one must pass it
 *  @return the components of this rank, ordered by first_dof
 */
std::vector<InterfaceComponent> interface_components(const PetscNumbering& numbering, const Pattern& graph, std::span<const Index> dirichlet);
} // namespace ddm::detail
