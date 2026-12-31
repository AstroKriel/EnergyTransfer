## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from dataclasses import dataclass
from functools import cached_property
from typing import Any

## third-party
import numpy

from numpy.typing import NDArray

## local
from sleipnir import shell_types
from sleipnir.uniform_grid import _mode_grid

##
## === CONSTANTS
##

_SPATIAL_AXES = (-3, -2, -1)

##
## === DATA TYPES
##


@dataclass(frozen=True)
class SpectralGrid:
    """
    Fourier transforms of real arrays on a cubic grid, and the split of their modes into shells.

    Transforms are normalised by the number of cells, so summing `|f_hat|^2` over every mode gives the volume
    average of `f^2`. Only half of the modes are stored; the mode weights count the other half.
    """

    num_cells: int
    domain_length: float
    shells: shell_types.Shells

    @cached_property
    def mode_grid(
        self,
    ) -> _mode_grid.ModeGrid:
        full_mode_numbers = _mode_grid.compute_full_mode_numbers(self.num_cells)
        return _mode_grid.ModeGrid(
            num_cells=self.num_cells,
            domain_length=self.domain_length,
            mode_numbers_3d=(
                full_mode_numbers,
                full_mode_numbers,
                _mode_grid.compute_half_mode_numbers(self.num_cells),
            ),
        )

    @cached_property
    def _shell_indices(
        self,
    ) -> NDArray[numpy.int64]:
        return self.shells.get_shell_indices(numpy.sqrt(self.mode_grid.mode_number_squared))

    @cached_property
    def _mode_weights(
        self,
    ) -> NDArray[Any]:
        return _mode_grid.compute_half_mode_weights(self.num_cells)

    def transform_to_spectral(
        self,
        farray: NDArray[Any],
    ) -> NDArray[Any]:
        """Transform the last three axes; leading axes hold components."""
        return numpy.fft.rfftn(
            farray,
            axes=_SPATIAL_AXES,
            norm="forward",
        )

    def transform_to_real(
        self,
        spectral_farray: NDArray[Any],
    ) -> NDArray[Any]:
        return numpy.fft.irfftn(
            spectral_farray,
            s=(self.num_cells, self.num_cells, self.num_cells),
            axes=_SPATIAL_AXES,
            norm="forward",
        )

    def extract_shell(
        self,
        spectral_farray: NDArray[Any],
        *,
        shell_index: int,
    ) -> NDArray[Any]:
        """Zero every mode outside the shell; the result is still spectral."""
        return numpy.where(self._shell_indices == shell_index, spectral_farray, 0.0)

    def compute_shell_averages_of_product(
        self,
        *,
        spectral_f_varray: NDArray[Any],
        spectral_g_varray: NDArray[Any],
    ) -> NDArray[Any]:
        """
        Compute the volume average of `f^K_i g_i` for every shell `K`.

        By the theorem of Parseval this equals `sum_k Re(conj(f_hat_i) g_hat_i)` over the modes of the shell, so
        `f` is never filtered to one shell at a time.
        """
        mode_products = numpy.sum(
            numpy.real(numpy.conj(spectral_f_varray) * spectral_g_varray),
            axis=0,
        )
        num_shells = self.shells.num_shells
        ## shift by one, so that index 0 collects the modes below the first shell
        binned_products = numpy.bincount(
            self._shell_indices.ravel() + 1,
            weights=(self._mode_weights * mode_products).ravel(),
            minlength=num_shells + 2,
        )
        return binned_products[1:num_shells + 1]


## } MODULE
