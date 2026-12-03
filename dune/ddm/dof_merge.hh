#pragma once

#include <cstddef>
#include <cstdint>
#include <dune/common/exceptions.hh>
#include <dune/common/parallel/indexset.hh>
#include <dune/istl/owneroverlapcopy.hh>
#include <limits>
#include <memory>
#include <unordered_map>
#include <vector>

/** One local DoF per global number.
 *
 * In DG, the DoFs belong to the element. ALUGrid creates one ghost element per shared face, so a
 * neighbour cell that touches this rank across two faces exists twice, and its DoFs get two local
 * numbers with the same global number. dune-ddm maps global -> local with
 * ParallelIndexSet::operator[], which returns only one of them, so rows and columns are written to
 * one copy only. The other copy stays empty: zero rows in the overlapping matrix, which is singular.
 *
 * DofMerge merges all copies of a global number into one DoF before the solver builds anything:
 * reduce() takes the value of the first copy, prolong() writes a value to all copies, and
 * assemble() builds Ar(u(i), u(j)) += A(i, j). If no rank has duplicates (e.g. UGGrid, YaspGrid),
 * active() is false and nothing changes. Collective: the constructor calls allreduce.
 */
template <class NativeMat, class NativeVec>
class DofMerge {
public:
  using Communication = Dune::OwnerOverlapCopyCommunication<std::size_t, int>;

  /** full_comm is the communication on all local DoFs (from make_communication()), n the number of
   *  local DoFs. With symmetric_pattern, the merged matrix also gets the transposed positions of all
   *  entries (the overlap extension assumes a symmetric pattern). */
  DofMerge(std::shared_ptr<Communication> full_comm, std::size_t n, bool symmetric_pattern = true)
      : full_comm_(std::move(full_comm))
      , N_(n)
      , symmetric_pattern_(symmetric_pattern)
  {
    constexpr auto none = std::numeric_limits<std::uint64_t>::max();
    std::vector<std::uint64_t> glob(N_, none);
    std::vector<int> attr(N_, -1);
    std::vector<char> pub(N_, 0);
    for (const auto& idx : full_comm_->indexSet()) {
      const auto i = idx.local().local();
      glob[i] = idx.global();
      attr[i] = idx.local().attribute();
      pub[i] = idx.local().isPublic();
    }
    for (std::size_t i = 0; i < N_; ++i)
      if (glob[i] == none) DUNE_THROW(Dune::Exception, "DofMerge: local DoF " << i << " has no global index");

    // Merge DoFs with the same global number. emplace never overwrites: the first copy defines the
    // merged DoF, later copies are mapped to it.
    std::unordered_map<std::uint64_t, std::size_t> g2u; // global to unique map
    g2u.reserve(N_);
    u_.resize(N_);
    std::vector<char> upub;
    for (std::size_t i = 0; i < N_; ++i) {
      auto [it, inserted] = g2u.emplace(glob[i], first_.size());
      if (inserted) {
        first_.push_back(i);
        upub.push_back(pub[i]);
      }
      else {
        upub[it->second] = upub[it->second] || pub[i];
        if (attr[first_[it->second]] != attr[i])
          DUNE_THROW(Dune::Exception, "DofMerge: copies of global index " << glob[i] << " have different owner/copy attributes");
      }
      u_[i] = it->second;
    }
    M_ = first_.size();

    const auto& c = full_comm_->communicator();
    merged_local_ = N_ - M_;
    merged_total_ = c.sum(merged_local_);
    if (merged_total_ == 0) {
      merged_comm_ = full_comm_;
      return;
    }

    // The merged index set: one entry per global number, with the attribute of the copies and public
    // if any copy is public
    merged_comm_ = std::make_shared<Communication>(c, Dune::SolverCategory::nonoverlapping);
    auto& ris = merged_comm_->indexSet(); // reduce index set
    ris.beginResize();
    for (std::size_t k = 0; k < M_; ++k)
      ris.add(glob[first_[k]], {k, static_cast<Dune::OwnerOverlapCopyAttributeSet::AttributeSet>(attr[first_[k]]), static_cast<bool>(upub[k])});
    ris.endResize();
    merged_comm_->remoteIndices().setNeighbours(full_comm_->remoteIndices().getNeighbours());
    merged_comm_->remoteIndices().template rebuild<false>();
  }

  /// true if some rank has duplicate global numbers (the same on all ranks)
  bool active() const { return merged_total_ > 0; }

  /// The communication on the merged DoFs (the original one if not active())
  std::shared_ptr<Communication> communication() const { return merged_comm_; }

  /// Number of merged local DoFs (N if not active())
  std::size_t size() const { return M_; }

  /// Number of local DoFs that were merged into another copy, on this rank and on all ranks
  std::size_t merged_local() const { return merged_local_; }
  std::size_t merged_total() const { return merged_total_; }

  /// full vector -> merged vector (value of the first copy)
  void reduce(const NativeVec& full, NativeVec& red) const
  {
    red.resize(M_);
    for (std::size_t k = 0; k < M_; ++k) red[k] = full[first_[k]];
  }

  /// merged vector -> full vector (all copies)
  void prolong(const NativeVec& red, NativeVec& full) const
  {
    for (std::size_t i = 0; i < N_; ++i) full[i] = red[u_[i]];
  }

  /// The merged matrix Ar(u(i), u(j)) += A(i, j). The pattern is built on the first call; later calls
  /// expect the same pattern of A and only update the values.
  std::shared_ptr<NativeMat> assemble(const NativeMat& A)
  {
    if (!Ar_) {
      const std::size_t avg = A.N() ? A.nonzeroes() / A.N() + 2 : 4;
      Ar_ = std::make_shared<NativeMat>(M_, M_, avg, 0.5, NativeMat::implicit);
      for (auto row = A.begin(); row != A.end(); ++row) {
        const auto i = row.index();
        for (auto col = row->begin(); col != row->end(); ++col) {
          Ar_->entry(u_[i], u_[col.index()]) = 0.0;
          if (symmetric_pattern_) Ar_->entry(u_[col.index()], u_[i]) = 0.0;
        }
      }
      Ar_->compress();
    }
    *Ar_ = 0.0;
    for (auto row = A.begin(); row != A.end(); ++row) {
      auto& arow = (*Ar_)[u_[row.index()]];
      for (auto col = row->begin(); col != row->end(); ++col) arow[u_[col.index()]] += *col;
    }
    return Ar_;
  }

private:
  std::shared_ptr<Communication> full_comm_;
  std::shared_ptr<Communication> merged_comm_;
  std::size_t N_ = 0;
  std::size_t M_ = 0;
  std::size_t merged_local_ = 0;
  std::size_t merged_total_ = 0;
  bool symmetric_pattern_;
  std::vector<std::size_t> u_;     // local DoF -> merged DoF
  std::vector<std::size_t> first_; // merged DoF -> first local copy
  std::shared_ptr<NativeMat> Ar_;
};
