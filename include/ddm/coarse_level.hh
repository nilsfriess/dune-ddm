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
#include "ddm/index.hh"
#include "ddm/logger.hh"
#include "ddm/mat/assembly.hh"
#include "ddm/sparse_exchange.hh"

#include <algorithm>
#include <cstddef>
#include <map>
#include <span>
#include <vector>

namespace ddm {
namespace detail {
// Tags for the messages of coarse_elements_on_hosts(), distinct from the ones of the other exchanges
inline constexpr int aggregates_tag = 130;
inline constexpr int element_indices_tag = 131;
inline constexpr int element_values_tag = 132;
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
} // namespace ddm
