## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from dataclasses import dataclass
from functools import cached_property, partial
from typing import Any

## third-party
import numpy

from numpy.typing import NDArray

## local
from sleipnir.uniform_grid import (
    _mode_grid,
    _subdomain_communicators,
    _thread_team,
)

##
## === DATA TYPES
##


@dataclass(frozen=True)
class SubdomainTransposes:
    """
    Moves a spectral array between a split into planes and a split into rows, by exchanging blocks between every
    rank.

    A transform needs the whole of its axis, so the first axis can only be transformed while the array is
    split into rows.
    """

    num_cells: int
    subdomain_communicator: _subdomain_communicators.SubdomainCommunicator
    thread_team: _thread_team.ThreadTeam

    @cached_property
    def _subdomain_slices(
        self,
    ) -> list[slice]:
        """The planes that each rank holds of a real array, and the rows that it holds of a spectral one."""
        return [
            _subdomain_communicators.get_subdomain_slice(
                self.num_cells,
                num_ranks=self.subdomain_communicator.num_ranks,
                rank_index=_rank_index,
            ) for _rank_index in range(self.subdomain_communicator.num_ranks)
        ]

    @property
    def own_slice(
        self,
    ) -> slice:
        return self._subdomain_slices[self.subdomain_communicator.rank_index]

    @property
    def num_planes(
        self,
    ) -> int:
        return self.own_slice.stop - self.own_slice.start

    def move_split_to_rows(
        self,
        spectral_sarray: NDArray[Any],
    ) -> NDArray[Any]:
        """Turn a split into planes, `(num_planes, num_cells, :)`, into one into rows, `(num_cells, num_rows, :)`."""
        if self.subdomain_communicator.num_ranks == 1:
            return spectral_sarray
        num_modes = spectral_sarray.shape[2]
        row_counts = [_slice.stop - _slice.start for _slice in self._subdomain_slices]
        send_sizes = [self.num_planes * _num_rows * num_modes for _num_rows in row_counts]
        receive_sizes = [_num_planes * self.num_planes * num_modes for _num_planes in row_counts]
        send_offsets = numpy.concatenate([[0], numpy.cumsum(send_sizes)])
        send_array = numpy.empty(send_offsets[-1], dtype=spectral_sarray.dtype)
        self.thread_team.run(
            partial(
                self._pack_rows,
                spectral_sarray=spectral_sarray,
                out_array=send_array,
                offsets=send_offsets,
            ),
            items=range(self.subdomain_communicator.num_ranks),
        )
        receive_array = self.subdomain_communicator.exchange_blocks(
            send_array,
            send_sizes=send_sizes,
            receive_sizes=receive_sizes,
        )
        return receive_array.reshape(self.num_cells, self.num_planes, num_modes)

    def _pack_rows(
        self,
        rank_index: int,
        *,
        spectral_sarray: NDArray[Any],
        out_array: NDArray[Any],
        offsets: NDArray[Any],
    ) -> None:
        """Copy the rows that one rank will hold into its part of the flat array."""
        block = spectral_sarray[:, self._subdomain_slices[rank_index]]
        out_array[offsets[rank_index]:offsets[rank_index + 1]].reshape(block.shape)[...] = block

    def move_split_to_planes(
        self,
        spectral_sarray: NDArray[Any],
        *,
        max_mode_number: int,
    ) -> NDArray[Any]:
        """
        Turn a split into rows into one into planes, `(num_planes, num_cells, :)`.

        The input holds only the rows with mode numbers up to `max_mode_number`; the others are filled with zeros.
        """
        num_modes = spectral_sarray.shape[2]
        full_mode_numbers = _mode_grid.compute_full_mode_numbers(self.num_cells)
        rows_by_rank = [
            _slice.start + _mode_grid.get_low_mode_indices(
                mode_numbers=full_mode_numbers[_slice],
                max_mode_number=max_mode_number,
            ) for _slice in self._subdomain_slices
        ]
        receive_sizes = [self.num_planes * len(_rows) * num_modes for _rows in rows_by_rank]
        receive_offsets = numpy.concatenate([[0], numpy.cumsum(receive_sizes)])
        ## the planes of each rank are already contiguous
        receive_array = self.subdomain_communicator.exchange_blocks(
            spectral_sarray.reshape(-1),
            send_sizes=[
                (_slice.stop - _slice.start) * spectral_sarray.shape[1] * num_modes
                for _slice in self._subdomain_slices
            ],
            receive_sizes=receive_sizes,
        )
        padded_sarray = numpy.zeros(
            (self.num_planes, self.num_cells, num_modes),
            dtype=spectral_sarray.dtype,
        )
        blocks = [
            receive_array[receive_offsets[_rank_index]:receive_offsets[_rank_index + 1]].reshape(
                self.num_planes,
                len(_rows),
                num_modes,
            ) for _rank_index, _rows in enumerate(rows_by_rank)
        ]
        self.thread_team.run(
            partial(
                self._unpack_rows,
                blocks=blocks,
                rows_by_rank=rows_by_rank,
                out_sarray=padded_sarray,
            ),
            items=self.thread_team.split_range(self.num_planes),
        )
        return padded_sarray

    @staticmethod
    def _unpack_rows(
        planes: slice,
        *,
        blocks: list[NDArray[Any]],
        rows_by_rank: list[NDArray[Any]],
        out_sarray: NDArray[Any],
    ) -> None:
        """Copy the rows received from every rank to where they belong in some of the planes."""
        for block, rows in zip(blocks, rows_by_rank, strict=True):
            out_sarray[planes, rows] = block[planes]


## } MODULE
