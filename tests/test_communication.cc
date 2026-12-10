// Tests of Communication::broadcast() in both directions. Run on 1, 2 and 4 ranks; with 1 rank nothing is shared.
//
// Every rank r holds m + 2 indices:
// - a chain: local index k = 0, ..., m has the global id r * m + k, so the last index of rank r is the first index of
//   rank r + 1, which is owned by rank r
// - one index that all ranks hold, owned by rank 0 (local index m + 1)
// The value of local index k on rank r is 100 (r + 1) + k, so every value says where it came from.

#include "ddm/communication.hh"
#include "ddm/communication_nodes.hh"
#include "ddm/index.hh"
#include "ddm/vec/vec.hh"

#include <cstdint>
#include <dune/common/exceptions.hh>
#include <dune/common/parallel/mpihelper.hh>
#include <dune/common/parametertree.hh>
#include <dune/common/test/testsuite.hh>
#include <format>
#include <memory>
#include <mpi.h>
#include <numeric>
#include <vector>

namespace {
using namespace ddm;
using Dune::TestSuite;

constexpr Index m = 3;

struct Layout {
  int rank = 0;
  int size = 1;

  Index n() const
  {
    return m + 2;
  }

  CommunicationNodes node(Index k) const
  {
    if (k == m + 1) return {.rank = 0, .gid = std::int64_t{size} * m + 1};
    return {.rank = (k == 0 && rank > 0) ? rank - 1 : rank, .gid = std::int64_t{rank} * m + k};
  }

  // The value of local index k on rank r before the exchange
  static double value(int r, Index k)
  {
    return 100.0 * (r + 1) + static_cast<double>(k);
  }

  bool is_copy(Index k) const
  {
    return node(k).rank != rank;
  }

  // True if this rank owns local index k and another rank holds a copy of it
  bool has_copies(Index k) const
  {
    if (is_copy(k)) return false;
    if (k == m + 1) return size > 1;
    return k == m && rank < size - 1;
  }
};

Layout layout()
{
  Layout L;
  MPI_Comm_rank(MPI_COMM_WORLD, &L.rank);
  MPI_Comm_size(MPI_COMM_WORLD, &L.size);
  return L;
}

std::shared_ptr<Communication> communication(const Layout& L, MPI_Comm comm = MPI_COMM_WORLD)
{
  std::vector<CommunicationNodes> nodes(L.n());
  for (Index k = 0; k < L.n(); ++k) nodes[k] = L.node(k);
  return std::make_shared<Communication>(comm, nodes);
}

Vec<double> initial_values(const Layout& L)
{
  auto v = create_vec<double>(Dune::ParameterTree{}, L.n());
  auto view = v.host_view(ddm::write);
  for (Index k = 0; k < L.n(); ++k) view[k] = Layout::value(L.rank, k);
  return v;
}

// The value the owner of local index k holds before the exchange
double owner_value(const Layout& L, Index k)
{
  if (k == m + 1) return Layout::value(0, m + 1);
  return Layout::value(L.node(k).rank, m); // a copy at k = 0 is the last index of the rank below
}

// The sum of the values of all copies of local index k if this rank owns it, otherwise 0
double copies_sum(const Layout& L, Index k)
{
  if (!L.has_copies(k)) return 0;
  if (k == m + 1) {
    double sum = 0;
    for (int r = 1; r < L.size; ++r) sum += Layout::value(r, m + 1);
    return sum;
  }
  return Layout::value(L.rank + 1, 0);
}

void check_values(TestSuite& t, const Layout& L, const Vec<double>& v, auto&& expected)
{
  const auto view = v.host_view(ddm::read);
  for (Index k = 0; k < L.n(); ++k) {
    const double e = expected(k);
    t.check(view[k] == e, std::format("rank {}: local index {} is {}, expected {}", L.rank, k, view[k], e));
  }
}

TestSuite test_forward()
{
  TestSuite t("broadcast forward");
  const auto L = layout();
  const auto comm = communication(L);

  // The default replaces the copies by the owner's value
  auto v = initial_values(L);
  comm->broadcast(v);
  check_values(t, L, v, [&](Index k) { return L.is_copy(k) ? owner_value(L, k) : Layout::value(L.rank, k); });

  // Addition adds the owner's value to the copies
  v = initial_values(L);
  comm->broadcast(v, Direction::forward, ReductionOperation::Addition);
  check_values(t, L, v, [&](Index k) { return Layout::value(L.rank, k) + (L.is_copy(k) ? owner_value(L, k) : 0.0); });
  return t;
}

TestSuite test_reverse()
{
  TestSuite t("broadcast reverse");
  const auto L = layout();
  const auto comm = communication(L);

  // Addition: every owner adds the values of all its copies, the copies keep theirs. The index that all ranks hold
  // collects the values of all other ranks on rank 0
  auto v = initial_values(L);
  comm->broadcast(v, Direction::reverse, ReductionOperation::Addition);
  check_values(t, L, v, [&](Index k) { return Layout::value(L.rank, k) + copies_sum(L, k); });

  // None: an owner takes the value of its copies, which only makes sense if they agree. Here every copy holds 10 times
  // the global id, and the owners hold -1, which they keep if nobody holds a copy
  {
    auto view = v.host_view(ddm::write);
    for (Index k = 0; k < L.n(); ++k) view[k] = L.is_copy(k) ? 10.0 * static_cast<double>(L.node(k).gid) : -1.0;
  }
  comm->broadcast(v, Direction::reverse);
  check_values(t, L, v, [&](Index k) { return (L.is_copy(k) || L.has_copies(k)) ? 10.0 * static_cast<double>(L.node(k).gid) : -1.0; });

  // Non-blocking: the values are in place after wait()
  v = initial_values(L);
  auto exchange = comm->broadcast(v, Direction::reverse, ReductionOperation::Addition);
  exchange.wait();
  check_values(t, L, v, [&](Index k) { return Layout::value(L.rank, k) + copies_sum(L, k); });
  return t;
}

// Only one broadcast may be in flight, in either direction. With one rank nothing is sent, so nothing is in flight
TestSuite test_one_in_flight()
{
  TestSuite t("one broadcast in flight");
  const auto L = layout();
  if (L.size == 1) return t;
  const auto comm = communication(L);

  auto v = initial_values(L);
  auto w = initial_values(L);
  auto forward = comm->broadcast(v);
  bool threw = false;
  try {
    comm->broadcast(w, Direction::reverse, ReductionOperation::Addition);
  }
  catch (const Dune::InvalidStateException&) {
    threw = true;
  }
  forward.wait();
  t.check(threw, std::format("rank {}: a reverse broadcast started while a forward one was in flight", L.rank));
  check_values(t, L, v, [&](Index k) { return L.is_copy(k) ? owner_value(L, k) : Layout::value(L.rank, k); });
  return t;
}
} // namespace

/* A Communication keeps working after the communicator it was built on is freed, e.g. the communicator of a coarse
 * level that only lives during the setup. Collective
 */
TestSuite test_independent_of_communicator()
{
  TestSuite t("independent of the communicator it was built on");
  const auto L = layout();
  MPI_Comm comm = MPI_COMM_NULL;
  MPI_Comm_dup(MPI_COMM_WORLD, &comm);
  const auto c = communication(L, comm);
  MPI_Comm_free(&comm);

  t.check(c->rank() == L.rank && c->size() == L.size, std::format("rank {}: rank {} of {}, expected {} of {}", L.rank, c->rank(), c->size(), L.rank, L.size));

  // Every global id has one owner: the ranks hold the ids 0, ..., size * m and the one at index m + 1
  const auto owners = std::size_t(L.size) * m + 2;
  t.check(c->count_owners() == owners, std::format("rank {}: {} owners, expected {}", L.rank, c->count_owners(), owners));

  std::vector<Index> all(L.n());
  std::iota(all.begin(), all.end(), 0);
  t.check(c->subcommunication(all).count_owners() == owners, std::format("rank {}: the subcommunication of all indices has a different number of owners", L.rank));

  auto v = initial_values(L);
  c->broadcast(v);
  check_values(t, L, v, [&](Index k) { return L.is_copy(k) ? owner_value(L, k) : Layout::value(L.rank, k); });
  return t;
}

int main(int argc, char** argv)
{
  Dune::MPIHelper::instance(argc, argv);
  TestSuite t;
  t.subTest(test_forward());
  t.subTest(test_reverse());
  t.subTest(test_one_in_flight());
  t.subTest(test_independent_of_communicator());
  return t.exit();
}
