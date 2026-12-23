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
    average of `f^2`. Only half of the modes are stored; `_mode_weights` counts the other half.
    """

    num_cells: int
    domain_length: float
    shells: shell_types.Shells

    @cached_property
    def mode_number_grids(
        self,
    ) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any]]:
        full_mode_numbers = numpy.fft.fftfreq(self.num_cells) * self.num_cells
        half_mode_numbers = numpy.fft.rfftfreq(self.num_cells) * self.num_cells
        return (
            full_mode_numbers[:, None, None],
            full_mode_numbers[None, :, None],
            half_mode_numbers[None, None, :],
        )

    @cached_property
    def _mode_number_squared(
        self,
    ) -> NDArray[Any]:
        k_0, k_1, k_2 = self.mode_number_grids
        return k_0**2 + k_1**2 + k_2**2

    @cached_property
    def _shell_indices(
        self,
    ) -> NDArray[numpy.int64]:
        return self.shells.get_shell_indices(numpy.sqrt(self._mode_number_squared))

    @cached_property
    def _mode_weights(
        self,
    ) -> NDArray[Any]:
        mode_weights = numpy.full(self.num_cells // 2 + 1, 2.0)
        ## the k_2 = 0 plane holds its own conjugates, and so does the Nyquist plane, which only an even grid has
        mode_weights[0] = 1.0
        if self.num_cells % 2 == 0:
            mode_weights[-1] = 1.0
        return mode_weights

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

    def compute_spectral_laplacian(
        self,
        spectral_farray: NDArray[Any],
    ) -> NDArray[Any]:
        """Compute `nabla^2 f = -k^2 f_hat`."""
        k_scale = 2.0 * numpy.pi / self.domain_length
        return -(k_scale**2) * self._mode_number_squared * spectral_farray

    def compute_spectral_grad_of_divergence(
        self,
        spectral_varray: NDArray[Any],
    ) -> NDArray[Any]:
        """Compute `d_i d_j f_j = -k_i k_j f_hat_j`."""
        k_scale = 2.0 * numpy.pi / self.domain_length
        k_dot_f = numpy.zeros_like(spectral_varray[0])
        first_derivative_grids: list[NDArray[Any]] = []
        for comp_index, mode_number_grid in enumerate(self.mode_number_grids):
            ## the sign of a Nyquist mode number is ambiguous, so its first derivative is set to zero
            is_nyquist = 2.0 * numpy.abs(mode_number_grid) == self.num_cells
            first_derivative_grid = k_scale * numpy.where(is_nyquist, 0.0, mode_number_grid)
            first_derivative_grids.append(first_derivative_grid)
            k_dot_f += first_derivative_grid * spectral_varray[comp_index]
        return -numpy.stack([_grid * k_dot_f for _grid in first_derivative_grids])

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
