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
## === SLAB BOUNDS
##


def get_slab_slice(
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


class SlabCommunicator(Protocol):
    """How the processes that each hold one slab of the grid exchange data."""

    num_ranks: int
    rank_index: int

    def exchange_ghost_planes(
        self,
        farray: NDArray[Any],
        *,
        num_ghosts: int,
    ) -> tuple[NDArray[Any], NDArray[Any]]:
        """Return the planes just below and just above this slab along the second axis; the grid is periodic."""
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


## } MODULE
