## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from typing import Any, Protocol

## third-party
import numpy

from numpy.typing import NDArray

##
## === SUBDOMAIN BOUNDS
##


def get_subdomain_slice(
    num_cells: int,
    *,
    num_ranks: int,
    rank_index: int,
) -> slice:
    """Return which cells along an axis a rank holds when they are shared as evenly as possible."""
    return slice(
        rank_index * num_cells // num_ranks,
        (rank_index + 1) * num_cells // num_ranks,
    )


##
## === DATA TYPES
##


class SubdomainCommunicator(Protocol):
    """How the processes that each hold one subdomain of the grid exchange data."""

    num_ranks: int
    rank_index: int

    def exchange_ghost_planes(
        self,
        farray: NDArray[Any],
        *,
        num_ghosts: int,
    ) -> tuple[NDArray[Any], NDArray[Any]]:
        """Return the planes just below and just above this subdomain along the second axis; the grid is periodic."""
        ...

    def exchange_blocks(
        self,
        send_array: NDArray[Any],
        *,
        send_sizes: list[int],
        receive_sizes: list[int],
    ) -> NDArray[Any]:
        """Send one contiguous block of the flat `send_array` to every rank; return the blocks received, in order."""
        ...

    def sum_over_ranks(
        self,
        array: NDArray[Any],
    ) -> NDArray[Any]:
        ...


class SingleProcess:
    """One process that holds the whole grid."""

    def __init__(
        self,
    ) -> None:
        self.num_ranks = 1
        self.rank_index = 0

    def exchange_ghost_planes(
        self,
        farray: NDArray[Any],
        *,
        num_ghosts: int,
    ) -> tuple[NDArray[Any], NDArray[Any]]:
        num_planes = farray.shape[1]
        return farray[:, num_planes - num_ghosts:], farray[:, :num_ghosts]

    def exchange_blocks(
        self,
        send_array: NDArray[Any],
        *,
        send_sizes: list[int],
        receive_sizes: list[int],
    ) -> NDArray[Any]:
        assert send_sizes == receive_sizes == [send_array.size]
        return send_array

    def sum_over_ranks(
        self,
        array: NDArray[Any],
    ) -> NDArray[Any]:
        return array


class MpiProcesses:
    """
    The processes of an `mpi4py` communicator.

    Only methods of the communicator are used, so `sleipnir` itself never imports `mpi4py`.
    """

    def __init__(
        self,
        mpi_communicator: Any,
    ) -> None:
        self._mpi_communicator = mpi_communicator
        self.num_ranks = int(mpi_communicator.Get_size())
        self.rank_index = int(mpi_communicator.Get_rank())

    def exchange_ghost_planes(
        self,
        farray: NDArray[Any],
        *,
        num_ghosts: int,
    ) -> tuple[NDArray[Any], NDArray[Any]]:
        num_planes = farray.shape[1]
        lower_rank = (self.rank_index - 1) % self.num_ranks
        upper_rank = (self.rank_index + 1) % self.num_ranks
        ghost_shape = (farray.shape[0], num_ghosts, *farray.shape[2:])
        lower_ghosts = numpy.empty(ghost_shape, dtype=farray.dtype)
        upper_ghosts = numpy.empty(ghost_shape, dtype=farray.dtype)
        self._mpi_communicator.Sendrecv(
            sendbuf=numpy.ascontiguousarray(farray[:, num_planes - num_ghosts:]),
            dest=upper_rank,
            recvbuf=lower_ghosts,
            source=lower_rank,
        )
        self._mpi_communicator.Sendrecv(
            sendbuf=numpy.ascontiguousarray(farray[:, :num_ghosts]),
            dest=lower_rank,
            recvbuf=upper_ghosts,
            source=upper_rank,
        )
        return lower_ghosts, upper_ghosts

    def exchange_blocks(
        self,
        send_array: NDArray[Any],
        *,
        send_sizes: list[int],
        receive_sizes: list[int],
    ) -> NDArray[Any]:
        receive_array = numpy.empty(sum(receive_sizes), dtype=send_array.dtype)
        self._mpi_communicator.Alltoallv(
            [send_array, send_sizes],
            [receive_array, receive_sizes],
        )
        return receive_array

    def sum_over_ranks(
        self,
        array: NDArray[Any],
    ) -> NDArray[Any]:
        summed_array = numpy.empty_like(array)
        self._mpi_communicator.Allreduce(array, summed_array)
        return summed_array


## } MODULE
