#ifdef DUNE_DDM_HAVE_PETSC
#include "ddm/impl/petsc_interface.hh"

#include "ddm/check.hh"
#include "ddm/petsc.hh"

#include <algorithm>
#include <utility>

// PCBDDCGraph is declared in a private header of PETSc, but its functions are exported. It is only included here.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wcast-qual"
#pragma GCC diagnostic ignored "-Wold-style-cast"
#pragma GCC diagnostic ignored "-Wpedantic"
#include <petsc/private/pcbddcprivateimpl.h>
#pragma GCC diagnostic pop

namespace ddm::detail {
std::vector<InterfaceComponent> interface_components(const PetscNumbering& numbering, const Pattern& graph, std::span<const Index> dirichlet)
{
  const auto n = static_cast<PetscInt>(numbering.global().size());
  DDM_CHECK(graph.rows() == n && graph.cols() == n, "interface_components: the graph is {}x{}, but there are {} indices", graph.rows(), graph.cols(), n);

  std::vector<PetscInt> row_ptr{0};
  std::vector<PetscInt> cols;
  row_ptr.reserve(n + 1);
  for (Index i = 0; i < n; ++i) {
    const auto row = graph.row(i);
    cols.insert(cols.end(), row.begin(), row.end());
    row_ptr.push_back(static_cast<PetscInt>(cols.size()));
  }

  const std::vector<PetscInt> dirichlet_idx(dirichlet.begin(), dirichlet.end());
  PetscHandle<IS, ISDestroy> dirichlet_is;
  DDM_PETSC_CALL(ISCreateGeneral(numbering.mpi_comm(), static_cast<PetscInt>(dirichlet_idx.size()), dirichlet_idx.data(), PETSC_COPY_VALUES, dirichlet_is.ptr()));

  // Components of a single dof are the vertices, the others are edges or faces
  constexpr PetscInt max_vertex_size = 1;
  PetscHandle<PCBDDCGraph, PCBDDCGraphDestroy> bddc_graph;
  DDM_PETSC_CALL(PCBDDCGraphCreate(bddc_graph.ptr()));
  PCBDDCGraph g = bddc_graph;
  DDM_PETSC_CALL(PCBDDCGraphInit(g, numbering.l2g(), numbering.n_global(), PETSC_INT_MAX));
  // The graph only borrows the adjacency lists
  g->nvtxs_csr = n;
  g->xadj = row_ptr.data();
  g->adjncy = cols.data();
  g->freecsr = PETSC_FALSE;
  DDM_PETSC_CALL(PCBDDCGraphSetUp(g, max_vertex_size, nullptr, dirichlet_is, 0, nullptr, nullptr));
  DDM_PETSC_CALL(PCBDDCGraphComputeConnectedComponents(g));

  PetscInt* n_holders = nullptr;
  PetscInt** holders = nullptr;
  DDM_PETSC_CALL(ISLocalToGlobalMappingGetNodeInfo(numbering.l2g(), nullptr, &n_holders, &holders));
  std::vector<InterfaceComponent> components;
  const auto add_component = [&](std::span<const PetscInt> dofs) {
    auto& c = components.emplace_back();
    c.dofs.assign(dofs.begin(), dofs.end());
    c.first_dof = numbering.global()[dofs[0]];
    c.ranks.assign(holders[dofs[0]], holders[dofs[0]] + n_holders[dofs[0]]);
    std::ranges::sort(c.ranks);
  };

  // The dofs of the edges and faces are ordered by their global numbers. The vertices are all in one index set.
  PetscInt n_faces = 0;
  PetscInt n_edges = 0;
  IS* faces = nullptr;
  IS* edges = nullptr;
  IS vertices = nullptr;
  DDM_PETSC_CALL(PCBDDCGraphGetCandidatesIS(g, &n_faces, &faces, &n_edges, &edges, &vertices));
  for (const auto& [sets, count] : {std::pair{faces, n_faces}, std::pair{edges, n_edges}, std::pair{&vertices, PetscInt{1}}})
    for (PetscInt k = 0; k < count; ++k) {
      PetscInt size = 0;
      const PetscInt* idx = nullptr;
      DDM_PETSC_CALL(ISGetLocalSize(sets[k], &size));
      DDM_PETSC_CALL(ISGetIndices(sets[k], &idx));
      if (sets == &vertices)
        for (PetscInt i = 0; i < size; ++i) add_component(std::span(idx + i, 1));
      else add_component(std::span(idx, size));
      DDM_PETSC_CALL(ISRestoreIndices(sets[k], &idx));
    }
  DDM_PETSC_CALL(PCBDDCGraphRestoreCandidatesIS(g, &n_faces, &faces, &n_edges, &edges, &vertices));
  DDM_PETSC_CALL(ISLocalToGlobalMappingRestoreNodeInfo(numbering.l2g(), nullptr, &n_holders, &holders));

  std::ranges::sort(components, {}, &InterfaceComponent::first_dof);
  return components;
}
} // namespace ddm::detail
#endif
