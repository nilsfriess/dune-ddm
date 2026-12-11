#pragma once

/** @file coarse_level.hh
 *  @brief The next level of a multilevel method: its matrix from the coarse elements, on the hosts of the aggregates.
 *
 *  The matrix of the next level is P^H A P, stored additively like every Mat: every host holds a sum of coarse
 *  elements, and the sum over the hosts is the whole matrix. A coarse element C_K (see coarse_elements.hh) is the
 *  projection of all fine elements with key K. Every rank computes the part of C_K from its own elements, so several
 *  ranks can hold parts of the same C_K. coarse_elements_on_hosts() sends every part to one host, the same for all
 *  parts of a key, which adds them up.
 */

#include "ddm/aggregation.hh"
#include "ddm/check.hh"
#include "ddm/coarse_elements.hh"
#include "ddm/coarse_space.hh"
#include "ddm/communication.hh"
#include "ddm/communication_nodes.hh"
#include "ddm/impl/prec/galerkin.hh"
#include "ddm/index.hh"
#include "ddm/logger.hh"
#include "ddm/mat/assembly.hh"
#include "ddm/mat/mat.hh"
#include "ddm/mat/pattern.hh"
#include "ddm/overlap.hh"
#include "ddm/prec/prec.hh"
#include "ddm/region.hh"
#include "ddm/sparse_exchange.hh"
#include "ddm/vec/host_view.hh"
#include "ddm/vec/vec.hh"

#include <algorithm>
#include <cstddef>
#include <dune/common/parallel/mpitraits.hh>
#include <dune/common/parametertree.hh>
#include <map>
#include <memory>
#include <mpi.h>
#include <numeric>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace ddm {
namespace detail {
// Tags for the messages of the functions below, distinct from the ones of the other exchanges
inline constexpr int aggregates_tag = 130;
inline constexpr int element_indices_tag = 131;
inline constexpr int element_values_tag = 132;
inline constexpr int hosted_blocks_tag = 133;

// An aggregate and one of its blocks, as hosted_blocks() sends them to the host of the aggregate
struct AggregateBlock {
  Index aggregate;
  Index block;
};
} // namespace detail

/** The coarse elements a host holds for the matrix of the next level, see coarse_elements_on_hosts(). Empty on the
 *  ranks that host no aggregate.
 */
template <class T>
struct HostedElements {
  std::vector<std::vector<Index>> keys; ///< the key of every element, ascending
  ElementBlocks<T> elements;            ///< the coarse element of every key, its dofs are the global numbers of the vectors of the blocks of the key, in its order
  std::map<Index, int> host_of_block;   ///< the host of every block in keys, the owner of its vectors on the next level
};

/** Sends the parts of the coarse elements to the hosts, where they are added up. parts are the parts of this rank (see
 *  coarse_elements()) for the keys in keys (see element_keys()), aggregates the aggregates of our blocks (see
 *  aggregate_blocks()) and hosts the host of every aggregate (see aggregate_hosts()).
 *
 *  The parts of key K go to the smallest host among the blocks of K. That only depends on K, so all parts of a coarse
 *  element arrive on the same host. Every rank first sends the aggregates of its blocks to its neighbours, whose blocks
 *  can be in its keys (see detail::neighbour_basis()), then every part to its host, with the hosts of the blocks of
 *  its key. Collective.
 */
template <class T>
HostedElements<T> coarse_elements_on_hosts(const CoarseSpace<T>& cs, const ElementKeys& keys, const ElementBlocks<T>& parts, const Aggregates& aggregates, std::span<const int> hosts)
{
  Logger::ScopedLog sl{Logger::get().registerOrGetEvent("Coarse level", "send elements")};
  const auto& numbering = cs.numbering();
  const auto& comm = *cs.overlap()->comm;
  const auto& pattern = comm.communication_pattern();
  MPI_Comm mpi_comm = pattern.communicator();
  const int rank = comm.rank();
  const auto first_block = numbering.first_block(rank);
  DDM_CHECK(parts.size() == keys.keys.size(), "coarse_elements_on_hosts: {} parts for {} keys", parts.size(), keys.keys.size());
  DDM_CHECK(std::ssize(aggregates.of_block) == numbering.n_blocks(rank), "coarse_elements_on_hosts: {} aggregates for {} blocks", aggregates.of_block.size(), numbering.n_blocks(rank));

  // The host of our blocks and of the blocks of our neighbours
  std::map<Index, int> host_of;
  for (Index k = 0; k < std::ssize(aggregates.of_block); ++k) host_of[first_block + k] = hosts[aggregates.of_block[k]];
  std::map<int, std::vector<Index>> send_aggregates;
  for (const auto& [peer, indices] : pattern.reduction_indices()) send_aggregates[peer] = aggregates.of_block;
  for (const auto& [peer, of_block] : sparse_exchange(mpi_comm, detail::aggregates_tag, send_aggregates))
    for (Index k = 0; k < std::ssize(of_block); ++k) host_of[numbering.first_block(peer) + k] = hosts[of_block[k]];

  // Every part to the smallest host among the blocks of its key: the size of the key, its blocks and their hosts, and
  // separately the values
  std::map<int, std::vector<Index>> send_indices;
  std::map<int, std::vector<T>> send_values;
  for (std::size_t k = 0; k < keys.keys.size(); ++k) {
    const auto& key = keys.keys[k];
    std::vector<int> key_hosts;
    for (auto b : key) {
      const auto it = host_of.find(b);
      DDM_ASSERT(it != host_of.end(), "coarse_elements_on_hosts: block {} of a key is neither ours nor a neighbour's", b);
      key_hosts.push_back(it->second);
    }
    const int target = std::ranges::min(key_hosts);
    auto& indices = send_indices[target];
    indices.push_back(std::ssize(key));
    indices.insert(indices.end(), key.begin(), key.end());
    indices.insert(indices.end(), key_hosts.begin(), key_hosts.end());
    const auto values = parts.values(k);
    send_values[target].insert(send_values[target].end(), values.begin(), values.end());
  }
  const auto received_indices = sparse_exchange(mpi_comm, detail::element_indices_tag, send_indices);
  const auto received_values = sparse_exchange(mpi_comm, detail::element_values_tag, send_values);

  // Add up the parts of every key
  HostedElements<T> hosted;
  std::map<std::vector<Index>, std::vector<T>> merged;
  for (const auto& [sender, indices] : received_indices) {
    const auto& values = received_values.at(sender);
    std::size_t v = 0;
    for (std::size_t i = 0; i < indices.size();) {
      const auto size = indices[i++];
      std::vector<Index> key(indices.begin() + i, indices.begin() + i + size);
      i += size;
      Index m = 0; // the number of vectors of the key
      for (auto b : key) {
        hosted.host_of_block[b] = indices[i++];
        m += numbering.n_vectors(b);
      }
      auto& sum = merged.try_emplace(std::move(key), m * m, T{0}).first->second;
      DDM_ASSERT(v + sum.size() <= values.size(), "coarse_elements_on_hosts: rank {} sent too few values", sender);
      for (std::size_t p = 0; p < sum.size(); ++p) sum[p] += values[v + p];
      v += sum.size();
    }
    DDM_ASSERT(v == values.size(), "coarse_elements_on_hosts: rank {} sent {} values for parts with {} entries", sender, values.size(), v);
  }

  std::vector<Index> dofs;
  for (auto& [key, values] : merged) {
    dofs.clear();
    for (auto b : key)
      for (Index v = 0; v < numbering.n_vectors(b); ++v) dofs.push_back(numbering.first_vector(b) + v);
    hosted.elements.add(dofs, values);
    hosted.keys.push_back(key);
  }
  return hosted;
}

/** The blocks of the aggregates this rank hosts. Every rank sends the number of each of its blocks to the host of the
 *  block's aggregate. A host needs these blocks because it owns their vectors on the next level, also those of a block
 *  that is in none of the keys of its coarse elements. Collective on the level's communicator.
 *
 *  @param cs the coarse space of the level
 *  @param aggregates the aggregates of our blocks (see aggregate_blocks())
 *  @param hosts the host of every aggregate (see aggregate_hosts())
 *  @return aggregate -> its blocks, ascending, for every aggregate this rank hosts (empty on the ranks that host none)
 */
template <class T>
std::map<Index, std::vector<Index>> hosted_blocks(const CoarseSpace<T>& cs, const Aggregates& aggregates, std::span<const int> hosts)
{
  const auto& numbering = cs.numbering();
  const auto& comm = *cs.overlap()->comm;
  const auto first_block = numbering.first_block(comm.rank());
  DDM_CHECK(std::ssize(aggregates.of_block) == numbering.n_blocks(comm.rank()), "hosted_blocks: {} aggregates for {} blocks", aggregates.of_block.size(), numbering.n_blocks(comm.rank()));

  // host -> every block of ours in an aggregate it hosts, with that aggregate
  std::map<int, std::vector<detail::AggregateBlock>> send;
  for (Index k = 0; k < std::ssize(aggregates.of_block); ++k) {
    const auto a = aggregates.of_block[k];
    send[hosts[a]].push_back({.aggregate = a, .block = first_block + k});
  }

  std::map<Index, std::vector<Index>> blocks;
  for (const auto& [sender, received] : sparse_exchange(comm.communication_pattern().communicator(), detail::hosted_blocks_tag, send))
    for (const auto& [a, b] : received) blocks[a].push_back(b);
  for (auto& [a, bs] : blocks) std::ranges::sort(bs);
  return blocks;
}

/** The matrix of the next level, P^H A P, on the communicator of the hosts: the sum of the coarse elements on the
 *  hosts, with them as its element blocks (see Mat::element_blocks()).
 *
 *  The local indices of a host are the vectors of the blocks in the keys of its coarse elements and of the blocks of
 *  the aggregates it hosts, ascending by their global numbers, which are their global ids. A vector is owned by the
 *  host of its block's aggregate.
 *
 *  Only the hosts communicate, on `next`. On the other ranks, `next` is MPI_COMM_NULL and the function returns nullptr
 *  without communicating (after checking that `hosted` and `blocks` are empty), so all ranks of the level can call it.
 *
 *  @param config the type of the local matrix (see create_mat())
 *  @param numbering the numbering of the blocks and vectors of the level (see CoarseSpace::numbering())
 *  @param hosted the coarse elements this rank hosts (see coarse_elements_on_hosts())
 *  @param blocks aggregate -> its blocks, for every aggregate this rank hosts (see hosted_blocks())
 *  @param hosts the host of every aggregate, a rank of the level (see aggregate_hosts())
 *  @param next the communicator of the hosts (see split_hosts()), MPI_COMM_NULL on the other ranks; may be freed
 *         afterwards
 *  @return the matrix on the hosts, nullptr on the other ranks
 */
template <class T>
std::shared_ptr<Mat<T>> next_level_matrix(const Dune::ParameterTree& config,
                                          const BlockNumbering& numbering,
                                          const HostedElements<T>& hosted,
                                          const std::map<Index, std::vector<Index>>& blocks,
                                          std::span<const int> hosts,
                                          MPI_Comm next)
{
  if (next == MPI_COMM_NULL) {
    DDM_CHECK(hosted.keys.empty() && blocks.empty(), "next_level_matrix: a rank without the communicator of the hosts holds coarse elements or blocks of aggregates");
    return nullptr;
  }
  Logger::ScopedLog sl{Logger::get().registerOrGetEvent("Coarse level", "matrix")};

  // The rank of a host on the next level: the hosts keep their order (see split_hosts())
  std::vector<int> next_ranks(hosts.begin(), hosts.end());
  std::ranges::sort(next_ranks);
  next_ranks.erase(std::ranges::unique(next_ranks).begin(), next_ranks.end());
  const auto next_rank = [&](int host) {
    return static_cast<int>(std::ranges::lower_bound(next_ranks, host) - next_ranks.begin());
  };
  int our_next_rank = -1;
  MPI_Comm_rank(next, &our_next_rank);
  DDM_CHECK(!blocks.empty(), "next_level_matrix: rank {} of the communicator of the hosts hosts no aggregate", our_next_rank);

  // block -> its host, for every block we hold: those in the keys of our elements and those of our aggregates
  auto host_of_block = hosted.host_of_block;
  for (const auto& [a, bs] : blocks) {
    DDM_CHECK(next_rank(hosts[a]) == our_next_rank, "next_level_matrix: we host aggregate {}, but are rank {} of the communicator of the hosts instead of {}", a, our_next_rank, next_rank(hosts[a]));
    for (auto b : bs) {
      const auto [it, inserted] = host_of_block.emplace(b, hosts[a]);
      DDM_ASSERT(it->second == hosts[a], "next_level_matrix: block {} of our aggregate {} has the host {}", b, a, it->second);
    }
  }

  // The vectors of these blocks are the local indices, ascending: the map is sorted by block, and the vectors of a
  // block are numbered consecutively
  std::vector<Index> gids;
  std::vector<CommunicationNodes> roots;
  for (const auto& [b, host] : host_of_block)
    for (Index v = 0; v < numbering.n_vectors(b); ++v) {
      gids.push_back(numbering.first_vector(b) + v);
      roots.push_back({.rank = next_rank(host), .gid = gids.back()});
    }
  const auto n = std::ssize(gids);
  const auto local_index = [&](Index gid) {
    return Index(std::ranges::lower_bound(gids, gid) - gids.begin());
  };

  // The dofs of coarse element e in local numbering
  std::vector<Index> dofs;
  const auto local_dofs = [&](std::size_t e) {
    dofs.clear();
    for (auto gid : hosted.elements.dofs(e)) dofs.push_back(local_index(gid));
    return std::span<const Index>(dofs);
  };

  // With the diagonal, so that the vectors in no coarse element of ours have a row too
  Pattern pattern(n, n);
  for (Index i = 0; i < n; ++i) pattern.add(i, i);
  for (std::size_t e = 0; e < hosted.elements.size(); ++e) {
    const auto element_dofs = local_dofs(e);
    for (auto i : element_dofs)
      for (auto j : element_dofs) pattern.add(i, j);
  }
  pattern.finalize();

  // The matrix records every coarse element as an element block
  auto M = create_mat<T>(config, pattern, std::make_shared<Communication>(next, roots));
  M->set_record_values(true);
  for (std::size_t e = 0; e < hosted.elements.size(); ++e) {
    const auto element_dofs = local_dofs(e);
    M->add_values(element_dofs, element_dofs, hosted.elements.values(e));
  }
  M->assemble();
  return M;
}

/** The subdomains of the next level on a host: one local subdomain per aggregate it hosts, in the order of the
 *  aggregates, on the overlapping index set of `M` with `layers` layers (see extend_overlap()). Every coarse element
 *  couples all vectors of its blocks, so the layers consist of whole blocks.
 *
 *  The local subdomains come from a partition of the local indices of `M` (see local_subdomains_from_partition()), one
 *  part per aggregate: the vectors of our blocks belong to the part of their block's aggregate, the vectors of a block
 *  of another host (which is in the key of one of our coarse elements) to the smallest part among our blocks in the
 *  keys of our coarse elements that contain it. So the own indices of a local subdomain are the vectors of the blocks
 *  of its aggregate.
 *
 *  Only on the hosts, collective on the communicator of `M`.
 *
 *  @param M the matrix of the next level (see next_level_matrix())
 *  @param layers the number of layers of the overlap on the next level
 *  @param numbering the numbering of the blocks and vectors of the level (see CoarseSpace::numbering())
 *  @param hosted the coarse elements this rank hosts (see coarse_elements_on_hosts())
 *  @param blocks aggregate -> its blocks, for every aggregate this rank hosts (see hosted_blocks())
 */
template <class T>
SubdomainLayout next_level_layout(const Mat<T>& M, int layers, const BlockNumbering& numbering, const HostedElements<T>& hosted, const std::map<Index, std::vector<Index>>& blocks)
{
  Logger::ScopedLog sl{Logger::get().registerOrGetEvent("Coarse level", "layout")};
  DDM_CHECK(!blocks.empty(), "next_level_layout: rank {} of the next level hosts no aggregate", M.communication()->rank());
  const auto parts = static_cast<int>(blocks.size());

  // block -> its part, for our blocks: the position of its aggregate
  std::map<Index, int> part_of_ours;
  int p = 0;
  for (const auto& [a, bs] : blocks) {
    for (auto b : bs) part_of_ours[b] = p;
    ++p;
  }

  // block -> its part, for the blocks of other hosts: the smallest part of our blocks in the keys that contain it
  std::map<Index, int> part_of_others;
  for (const auto& key : hosted.keys) {
    int smallest = parts;
    for (auto b : key)
      if (const auto it = part_of_ours.find(b); it != part_of_ours.end()) smallest = std::min(smallest, it->second);
    DDM_ASSERT(smallest < parts, "next_level_layout: a coarse element of ours has no block of our aggregates");
    for (auto b : key)
      if (!part_of_ours.contains(b)) {
        const auto [it, inserted] = part_of_others.emplace(b, smallest);
        it->second = std::min(it->second, smallest);
      }
  }

  const auto& roots = M.communication()->roots();
  std::vector<int> part(M.rows());
  for (Index i = 0; i < M.rows(); ++i) {
    const auto b = numbering.block_of_vector(roots[i].gid);
    if (const auto it = part_of_ours.find(b); it != part_of_ours.end()) part[i] = it->second;
    else {
      const auto other = part_of_others.find(b);
      DDM_ASSERT(other != part_of_others.end(), "next_level_layout: block {} is neither ours nor in a key of our coarse elements", b);
      part[i] = other->second;
    }
  }

  // Only the pattern of the matrix on the overlapping index set is needed. SchwarzPrec builds the matrix again
  auto ovlp = std::make_shared<const Overlap>(extend_overlap(*M.communication(), M.local().pattern(), layers));
  const auto M_ovlp = overlapping_matrix(Dune::ParameterTree{}, M, *ovlp);
  return {.overlap = ovlp, .subdomains = local_subdomains_from_partition(*M_ovlp, *ovlp, part, parts)};
}

/** True if one of the local subdomains of some rank covers all indices of the matrix `M` of a level. Then it has no
 *  boundary for the harmonic functions of MS-GFEM, and its local solve is a direct solve of the whole level, so a
 *  multilevel method does not build such a level (see MultilevelSchwarzPrec). Collective on the communicator of `M`.
 *
 *  @param subdomains our local subdomains, on the overlapping index set of `M` (see SubdomainLayout)
 */
template <class T>
bool some_subdomain_covers_all(const Mat<T>& M, std::span<const LocalSubdomain> subdomains)
{
  MPI_Comm comm = M.communication()->communication_pattern().communicator();
  const int rank = M.communication()->rank();
  Index n = std::ranges::count_if(M.communication()->roots(), [&](const auto& node) { return node.rank == rank; });
  MPI_Allreduce(MPI_IN_PLACE, &n, 1, Dune::MPITraits<Index>::getType(), MPI_SUM, comm);
  int covers = std::ranges::any_of(subdomains, [&](const auto& sd) { return sd.region.size() == n; }) ? 1 : 0;
  MPI_Allreduce(MPI_IN_PLACE, &covers, 1, MPI_INT, MPI_LOR, comm);
  return covers != 0;
}

/** Moves coarse vectors between a level and the next one (see next_level_matrix()). On the level, a coarse vector is
 *  distributed by blocks: every rank holds the coefficients of the vectors of its blocks, as CoarseCorrection holds
 *  its part of R_0 r. On the next level, it is a consistent vector of the next level's matrix, on the hosts.
 *
 *  Both directions run on a Communication on the level's communicator, whose indices are the vectors of all blocks:
 *  every rank holds the vectors of its blocks, and every host also the local indices of the next level. The owner of a
 *  vector is the owner of its block. to_next() is a broadcast from the owners to the holders on the next level,
 *  from_next() a reverse broadcast, in which the owner keeps one of the values of the holders on the next level; they
 *  are all the same, as the next level's vectors are consistent.
 */
template <class T>
class LevelTransfer {
public:
  // cs is the coarse space of the level, next the matrix of the next level, nullptr on the ranks that host no
  // aggregate. Collective on the level's communicator
  LevelTransfer(const CoarseSpace<T>& cs, const Mat<T>* next)
      : has_next_(next != nullptr)
      , event_(Logger::get().registerOrGetEvent("Coarse level", "transfer"))
  {
    const auto& numbering = cs.numbering();
    const auto& comm = *cs.overlap()->comm;
    const int rank = comm.rank();
    const auto first = numbering.first_vector(numbering.first_block(rank));
    const auto n_ours = numbering.first_vector(numbering.first_block(rank + 1)) - first;

    // The vectors we hold: those of our blocks and the local indices of the next level, ascending
    std::vector<Index> gids(n_ours);
    std::iota(gids.begin(), gids.end(), first);
    if (next)
      for (const auto& node : next->communication()->roots()) gids.push_back(node.gid);
    std::ranges::sort(gids);
    gids.erase(std::ranges::unique(gids).begin(), gids.end());
    const auto position = [&](Index gid) {
      return Index(std::ranges::lower_bound(gids, gid) - gids.begin());
    };

    std::vector<CommunicationNodes> roots;
    roots.reserve(gids.size());
    for (auto gid : gids) roots.push_back({.rank = numbering.owner(numbering.block_of_vector(gid)), .gid = gid});
    comm_ = std::make_shared<Communication>(comm.communication_pattern().communicator(), roots);
    work_.emplace(create_vec<T>(Dune::ParameterTree{}, std::ssize(gids)));

    ours_.resize(n_ours);
    for (Index k = 0; k < n_ours; ++k) ours_[k] = position(first + k);
    if (next)
      for (const auto& node : next->communication()->roots()) next_.push_back(position(node.gid));
  }

  // ours holds the coefficients of the vectors of our blocks; gives next (on the hosts, nullptr elsewhere) the
  // coefficient of each of its local indices. Collective on the level's communicator
  void to_next(const Vec<T>& ours, Vec<T>* next)
  {
    Logger::ScopedLog sl{event_};
    DDM_CHECK(ours.size() == std::ssize(ours_) && (next != nullptr) == has_next_ && (!next || next->size() == std::ssize(next_)),
              "LevelTransfer::to_next: vectors of the wrong sizes, or a vector of the next level on a rank that hosts no aggregate");
    {
      auto work = work_->host_view(write);
      const auto view = ours.host_view(read);
      for (std::size_t k = 0; k < ours_.size(); ++k) work[ours_[k]] = view[k];
    }
    comm_->broadcast(*work_);
    if (next) {
      auto view = next->host_view(write);
      const auto work = std::as_const(*work_).host_view(read);
      for (std::size_t i = 0; i < next_.size(); ++i) view[i] = work[next_[i]];
    }
  }

  // next is a consistent vector of the next level (on the hosts, nullptr elsewhere); gives ours its values at the
  // vectors of our blocks. Collective on the level's communicator
  void from_next(const Vec<T>* next, Vec<T>& ours)
  {
    Logger::ScopedLog sl{event_};
    DDM_CHECK(ours.size() == std::ssize(ours_) && (next != nullptr) == has_next_ && (!next || next->size() == std::ssize(next_)),
              "LevelTransfer::from_next: vectors of the wrong sizes, or a vector of the next level on a rank that hosts no aggregate");
    if (next) {
      auto work = work_->host_view(write);
      const auto view = next->host_view(read);
      for (std::size_t i = 0; i < next_.size(); ++i) work[next_[i]] = view[i];
    }
    comm_->broadcast(*work_, Direction::reverse);
    auto view = ours.host_view(write);
    const auto work = std::as_const(*work_).host_view(read);
    for (std::size_t k = 0; k < ours_.size(); ++k) view[k] = work[ours_[k]];
  }

private:
  bool has_next_;
  Logger::Event* event_;
  std::shared_ptr<Communication> comm_; ///< on the vectors of all blocks, owned by the owners of the blocks
  std::optional<Vec<T>> work_;          ///< a vector of comm_
  std::vector<Index> ours_;             ///< the position in work_ of every vector of our blocks
  std::vector<Index> next_;             ///< the position in work_ of every local index of the next level
};

/** The coarse problem of a level, solved approximately on the next level (see CoarseCorrection and CoarseSolve): the
 *  coarse defect goes to the next level (see LevelTransfer), the preconditioner of the next level is applied once to
 *  it, and the result comes back as the solution.
 */
template <class T>
class NextLevelSolve final : public CoarseSolve<T> {
public:
  /** Collective on the level's communicator.
   *
   *  @param cs the coarse space of the level
   *  @param next the matrix of the next level (see next_level_matrix()), nullptr on the ranks that host no aggregate
   *  @param prec the preconditioner for `next`, nullptr where `next` is
   */
  NextLevelSolve(const CoarseSpace<T>& cs, std::shared_ptr<const Mat<T>> next, std::shared_ptr<Prec<T>> prec)
      : transfer_(cs, next.get())
      , next_(std::move(next))
      , prec_(std::move(prec))
  {
    DDM_CHECK((next_ == nullptr) == (prec_ == nullptr), "NextLevelSolve: a matrix of the next level without a preconditioner, or the other way round");
    DDM_CHECK(!prec_ || prec_->mat() == next_, "NextLevelSolve: the preconditioner is not one for the matrix of the next level");
    if (next_) {
      d_.emplace(next_->create_range_vector());
      x_.emplace(next_->create_domain_vector());
    }
  }

  void solve(Vec<T>& c) override
  {
    transfer_.to_next(c, d_ ? &*d_ : nullptr);
    if (prec_) prec_->apply(*x_, *d_);
    transfer_.from_next(x_ ? &*x_ : nullptr, c);
  }

  // Only on the hosts, so the info of the next level is not printed if rank 0 hosts no aggregate
  void info() const override
  {
    if (prec_) prec_->info();
  }

private:
  LevelTransfer<T> transfer_;
  std::shared_ptr<const Mat<T>> next_;
  std::shared_ptr<Prec<T>> prec_;
  std::optional<Vec<T>> d_; ///< the defect on the next level (on the hosts)
  std::optional<Vec<T>> x_; ///< the correction on the next level (on the hosts)
};
} // namespace ddm
