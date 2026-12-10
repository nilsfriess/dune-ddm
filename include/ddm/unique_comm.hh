#pragma once

#include <mpi.h>
#include <utility>

namespace ddm {
/** Owns an MPI communicator, e.g. one from MPI_Comm_split(), and frees it when it is destroyed, like std::unique_ptr
 *  owns a pointer. It may hold MPI_COMM_NULL, e.g. on the ranks that MPI_Comm_split() leaves out. Freeing is
 *  collective, so all ranks of the communicator have to destroy their objects together, and before MPI_Finalize().
 */
class UniqueComm {
public:
  UniqueComm() = default;

  explicit UniqueComm(MPI_Comm comm)
      : comm_(comm)
  {
  }

  UniqueComm(UniqueComm&& other) noexcept
      : comm_(std::exchange(other.comm_, MPI_COMM_NULL))
  {
  }

  UniqueComm& operator=(UniqueComm&& other) noexcept
  {
    if (this != &other) {
      free();
      comm_ = std::exchange(other.comm_, MPI_COMM_NULL);
    }
    return *this;
  }

  UniqueComm(const UniqueComm&) = delete;
  UniqueComm& operator=(const UniqueComm&) = delete;

  ~UniqueComm()
  {
    free();
  }

  // The communicator, MPI_COMM_NULL if there is none
  MPI_Comm get() const
  {
    return comm_;
  }

  // True if there is a communicator, i.e. on the ranks that are in it
  explicit operator bool() const
  {
    return comm_ != MPI_COMM_NULL;
  }

private:
  void free()
  {
    if (comm_ != MPI_COMM_NULL) MPI_Comm_free(&comm_);
  }

  MPI_Comm comm_ = MPI_COMM_NULL;
};
} // namespace ddm
