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
import scipy.fft

from numpy.typing import NDArray

## local
from sleipnir import shell_types
from sleipnir.uniform_grid import (
    _compute_sources,
    _mode_grid,
    _subdomain_communicators,
    _subdomain_transposes,
    _thread_team,
)

##
## === DATA TYPES
##


@dataclass(frozen=True)
class _ModeRuns:
    """
    Runs of neighbouring modes that share a shell, over some of the planes of a spectral array.

    The shell can only change a few times along the last axis, so summing over runs first leaves few values to bin.
    This matters for threads: `numpy.add.reduceat` releases the interpreter lock, and `numpy.bincount` does not.

    Fields
    ---
    - `modes`:
        The planes, along the first axis of that array.

    - `run_starts`:
        Where each run starts in the flattened planes.

    - `run_shell_indices`:
        The shell of each run, shifted by one so that `0` is below the first shell.
    """

    modes: slice
    run_starts: NDArray[numpy.int64]
    run_shell_indices: NDArray[numpy.int32]


@dataclass(frozen=True)
class SubdomainTransforms:
    """
    Fourier transforms of real arrays on a cubic grid that is split into subdomains, and the split of their modes
    into shells.

    Each rank holds some planes of a real array, with shape `(num_planes, num_cells, num_cells)`. A spectral array is
    split along the second axis instead, and has shape `(num_cells, num_rows, num_cells // 2 + 1)`. The normalisation
    is that of `_spectral_grid.SpectralGrid`.
    """

    num_cells: int
    domain_length: float
    shells: shell_types.Shells
    subdomain_communicator: _subdomain_communicators.SubdomainCommunicator
    thread_team: _thread_team.ThreadTeam

    @property
    def _num_half_modes(
        self,
    ) -> int:
        return self.num_cells // 2 + 1

    @cached_property
    def _subdomain_transposes(
        self,
    ) -> _subdomain_transposes.SubdomainTransposes:
        return _subdomain_transposes.SubdomainTransposes(
            num_cells=self.num_cells,
            subdomain_communicator=self.subdomain_communicator,
            thread_team=self.thread_team,
        )

    @property
    def _own_slice(
        self,
    ) -> slice:
        return self._subdomain_transposes.own_slice

    @property
    def _num_planes(
        self,
    ) -> int:
        return self._subdomain_transposes.num_planes

    @cached_property
    def _full_mode_numbers(
        self,
    ) -> NDArray[Any]:
        return _mode_grid.compute_full_mode_numbers(self.num_cells)

    @cached_property
    def _half_mode_numbers(
        self,
    ) -> NDArray[Any]:
        return _mode_grid.compute_half_mode_numbers(self.num_cells)

    @cached_property
    def _mode_weights(
        self,
    ) -> NDArray[Any]:
        return _mode_grid.compute_half_mode_weights(self.num_cells)

    @cached_property
    def _shell_indices(
        self,
    ) -> NDArray[numpy.int32]:
        """
        The shell of each mode that this rank holds, shifted by one so that `0` is below the first shell.

        Threads fill it, so it is never first read inside a thread; that would leave the team waiting for itself.
        """
        shell_indices = numpy.empty(
            (self.num_cells, self._num_planes, self._num_half_modes),
            dtype=numpy.int32,
        )
        self.thread_team.run(
            partial(
                self._fill_shell_indices,
                out_shell_indices=shell_indices,
            ),
            items=self.thread_team.split_range(self.num_cells),
        )
        return shell_indices

    def _fill_shell_indices(
        self,
        modes: slice,
        *,
        out_shell_indices: NDArray[numpy.int32],
    ) -> None:
        mode_grid = _mode_grid.ModeGrid(
            num_cells=self.num_cells,
            domain_length=self.domain_length,
            mode_numbers_3d=(
                self._full_mode_numbers[modes],
                self._full_mode_numbers[self._own_slice],
                self._half_mode_numbers,
            ),
        )
        mode_magnitudes = numpy.sqrt(mode_grid.mode_number_squared)
        out_shell_indices[modes] = self.shells.get_shell_indices(mode_magnitudes) + 1

    @cached_property
    def _mode_runs(
        self,
    ) -> list[_ModeRuns]:
        """As for `_shell_indices`, never first read this inside a thread."""
        return self.thread_team.run(
            partial(
                self._find_mode_runs,
                shell_indices=self._shell_indices,
            ),
            items=self.thread_team.split_range(self.num_cells),
        )

    @staticmethod
    def _find_mode_runs(
        modes: slice,
        *,
        shell_indices: NDArray[numpy.int32],
    ) -> _ModeRuns:
        is_run_start = numpy.ones(shell_indices[modes].shape, dtype=bool)
        is_run_start[:, :, 1:] = numpy.diff(shell_indices[modes], axis=2) != 0
        run_starts = numpy.flatnonzero(is_run_start)
        return _ModeRuns(
            modes=modes,
            run_starts=run_starts,
            run_shell_indices=shell_indices[modes].ravel()[run_starts],
        )

    def transform_to_spectral(
        self,
        sarray_3d: NDArray[Any],
    ) -> NDArray[Any]:
        """Transform the part of a real array that this rank holds into its part of the spectral one."""
        num_threads = self.thread_team.num_threads
        spectral_sarray = numpy.asarray(
            scipy.fft.rfft(
                sarray_3d,
                axis=2,
                norm="forward",
                workers=num_threads,
            ),
        )
        spectral_sarray = numpy.asarray(
            scipy.fft.fft(
                spectral_sarray,
                axis=1,
                norm="forward",
                overwrite_x=True,
                workers=num_threads,
            ),
        )
        return numpy.asarray(
            scipy.fft.fft(
                self._subdomain_transposes.move_split_to_rows(spectral_sarray),
                axis=0,
                norm="forward",
                overwrite_x=True,
                workers=num_threads,
            ),
        )

    def _filter_low_modes(
        self,
        source_quantity: _compute_sources.SourceQuantity,
        *,
        spectral_farray: NDArray[Any],
        shell_index: int,
        max_mode_number: int,
    ) -> NDArray[Any]:
        """Compute the quantity in one shell, keeping only the rows and columns that the shell reaches."""
        rows = _mode_grid.get_low_mode_indices(
            mode_numbers=self._full_mode_numbers[self._own_slice],
            max_mode_number=max_mode_number,
        )
        planes = _mode_grid.get_low_mode_indices(
            mode_numbers=self._full_mode_numbers,
            max_mode_number=max_mode_number,
        )
        num_modes = max_mode_number + 1
        filtered_farray = numpy.zeros(
            (spectral_farray.shape[0], self.num_cells, len(rows), num_modes),
            dtype=spectral_farray.dtype,
        )
        self.thread_team.run(
            partial(
                self._filter_planes,
                source_quantity=source_quantity,
                spectral_farray=spectral_farray,
                shell_indices=self._shell_indices,
                shell_index=shell_index,
                planes=planes,
                rows=rows,
                out_farray=filtered_farray,
            ),
            items=self.thread_team.split_range(len(planes)),
        )
        return filtered_farray

    def _filter_planes(
        self,
        some: slice,
        *,
        source_quantity: _compute_sources.SourceQuantity,
        spectral_farray: NDArray[Any],
        shell_indices: NDArray[numpy.int32],
        shell_index: int,
        planes: NDArray[Any],
        rows: NDArray[Any],
        out_farray: NDArray[Any],
    ) -> None:
        some_planes = planes[some]
        num_modes = out_farray.shape[-1]
        is_in_shell = shell_indices[some_planes[:, None], rows, :num_modes] == shell_index + 1
        out_farray[:, some_planes] = _compute_sources.compute_spectral_source_quantity(
            source_quantity,
            spectral_farray=numpy.where(
                is_in_shell,
                spectral_farray[:, some_planes[:, None], rows, :num_modes],
                0.0,
            ),
            mode_grid=_mode_grid.ModeGrid(
                num_cells=self.num_cells,
                domain_length=self.domain_length,
                mode_numbers_3d=(
                    self._full_mode_numbers[some_planes],
                    self._full_mode_numbers[self._own_slice][rows],
                    self._half_mode_numbers[:num_modes],
                ),
            ),
        )

    def compute_source_farray(
        self,
        source_quantity: _compute_sources.SourceQuantity,
        *,
        spectral_farray: NDArray[Any],
        shell_index: int,
    ) -> NDArray[Any]:
        """
        Compute the quantity in one shell, and transform it to a real array on this subdomain.

        A shell holds no modes above its upper edge, so the transforms skip the rows and columns beyond it.
        """
        upper_edge = float(self.shells.shell_edges[shell_index + 1])
        max_mode_number = int(
            numpy.clip(
                upper_edge,
                0,
                self.num_cells // 2,
            ),
        )
        num_threads = self.thread_team.num_threads
        filtered_farray = self._filter_low_modes(
            source_quantity,
            spectral_farray=spectral_farray,
            shell_index=shell_index,
            max_mode_number=max_mode_number,
        )
        num_comps = filtered_farray.shape[0]
        source_farray_3d = numpy.empty(
            (num_comps, self._num_planes, self.num_cells, self.num_cells),
            dtype=numpy.real(filtered_farray).dtype,
        )
        for comp_index in range(num_comps):
            spectral_sarray = numpy.asarray(
                scipy.fft.ifft(
                    filtered_farray[comp_index],
                    axis=0,
                    norm="forward",
                    overwrite_x=True,
                    workers=num_threads,
                ),
            )
            spectral_sarray = numpy.asarray(
                scipy.fft.ifft(
                    self._subdomain_transposes.move_split_to_planes(
                        spectral_sarray,
                        max_mode_number=max_mode_number,
                    ),
                    axis=1,
                    norm="forward",
                    overwrite_x=True,
                    workers=num_threads,
                ),
            )
            real_sarray_3d = numpy.asarray(
                scipy.fft.irfft(
                    spectral_sarray,
                    n=self.num_cells,
                    axis=2,
                    norm="forward",
                    overwrite_x=True,
                    workers=num_threads,
                ),
            )
            self.thread_team.run(
                partial(
                    self._copy_planes,
                    from_sarray_3d=real_sarray_3d,
                    to_sarray_3d=source_farray_3d[comp_index],
                ),
                items=self.thread_team.split_range(self._num_planes),
            )
        return source_farray_3d

    @staticmethod
    def _copy_planes(
        planes: slice,
        *,
        from_sarray_3d: NDArray[Any],
        to_sarray_3d: NDArray[Any],
    ) -> None:
        to_sarray_3d[planes] = from_sarray_3d[planes]

    def compute_shell_sums_of_product(
        self,
        *,
        spectral_f_sarray: NDArray[Any],
        spectral_g_sarray: NDArray[Any],
    ) -> NDArray[Any]:
        """
        Compute the part of the volume average of `f^K g`, for every shell `K`, that the modes of this rank hold.

        Summing over the ranks gives the average, by the theorem of Parseval.
        """
        binned_products = self.thread_team.run(
            partial(
                self._bin_product,
                spectral_f_sarray=spectral_f_sarray,
                spectral_g_sarray=spectral_g_sarray,
            ),
            items=self._mode_runs,
        )
        ## leave out the modes below the first shell and above the last
        return numpy.sum(binned_products, axis=0)[1:self.shells.num_shells + 1]

    def _bin_product(
        self,
        mode_runs: _ModeRuns,
        *,
        spectral_f_sarray: NDArray[Any],
        spectral_g_sarray: NDArray[Any],
    ) -> NDArray[Any]:
        modes = mode_runs.modes
        mode_products = numpy.real(numpy.conj(spectral_f_sarray[modes]) * spectral_g_sarray[modes])
        return numpy.bincount(
            mode_runs.run_shell_indices,
            weights=numpy.add.reduceat(
                (self._mode_weights * mode_products).ravel(),
                mode_runs.run_starts,
            ),
            minlength=self.shells.num_shells + 2,
        )


## } MODULE
