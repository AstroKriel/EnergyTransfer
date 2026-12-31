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

##
## === DATA TYPES
##


@dataclass(frozen=True)
class ModeGrid:
    """
    The integer mode numbers of a spectral array, and the derivatives that multiply by them.

    Fields
    ---
    - `num_cells`:
        Number of cells along each side of the whole grid, even when the array holds only some of its modes.

    - `mode_numbers_3d`:
        Mode numbers along each axis of the array.
    """

    num_cells: int
    domain_length: float
    mode_numbers_3d: tuple[NDArray[Any], NDArray[Any], NDArray[Any]]

    @property
    def _k_scale(
        self,
    ) -> float:
        return 2.0 * numpy.pi / self.domain_length

    @cached_property
    def mode_number_grids(
        self,
    ) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any]]:
        mode_numbers_0, mode_numbers_1, mode_numbers_2 = self.mode_numbers_3d
        return (
            mode_numbers_0[:, None, None],
            mode_numbers_1[None, :, None],
            mode_numbers_2[None, None, :],
        )

    @cached_property
    def mode_number_squared(
        self,
    ) -> NDArray[Any]:
        k_0, k_1, k_2 = self.mode_number_grids
        return k_0**2 + k_1**2 + k_2**2

    def compute_spectral_laplacian(
        self,
        spectral_farray: NDArray[Any],
    ) -> NDArray[Any]:
        """Compute `nabla^2 f = -k^2 f_hat`."""
        return -(self._k_scale**2) * self.mode_number_squared * spectral_farray

    def compute_spectral_grad_of_divergence(
        self,
        spectral_varray: NDArray[Any],
    ) -> NDArray[Any]:
        """Compute `d_i d_j f_j = -k_i k_j f_hat_j`."""
        k_dot_f = numpy.zeros_like(spectral_varray[0])
        first_derivative_grids: list[NDArray[Any]] = []
        for comp_index, mode_number_grid in enumerate(self.mode_number_grids):
            ## the sign of a Nyquist mode number is ambiguous, so its first derivative is set to zero
            is_nyquist = 2.0 * numpy.abs(mode_number_grid) == self.num_cells
            first_derivative_grid = self._k_scale * numpy.where(is_nyquist, 0.0, mode_number_grid)
            first_derivative_grids.append(first_derivative_grid)
            k_dot_f += first_derivative_grid * spectral_varray[comp_index]
        return -numpy.stack([_grid * k_dot_f for _grid in first_derivative_grids])


##
## === MODE NUMBERS
##


def compute_full_mode_numbers(
    num_cells: int,
) -> NDArray[Any]:
    """Compute the mode numbers along an axis that stores every mode, in the order of the transform."""
    return numpy.fft.fftfreq(num_cells) * num_cells


def compute_half_mode_numbers(
    num_cells: int,
) -> NDArray[Any]:
    """Compute the mode numbers along the last axis, which leaves out the conjugates of the modes it stores."""
    return numpy.fft.rfftfreq(num_cells) * num_cells


def compute_half_mode_weights(
    num_cells: int,
) -> NDArray[Any]:
    """Compute how many modes each entry of the last axis stands for: itself, and its conjugate if left out."""
    mode_weights = numpy.full(num_cells // 2 + 1, 2.0)
    ## the k_2 = 0 plane holds its own conjugates, and so does the Nyquist plane, which only an even grid has
    mode_weights[0] = 1.0
    if num_cells % 2 == 0:
        mode_weights[-1] = 1.0
    return mode_weights


def get_low_mode_indices(
    *,
    mode_numbers: NDArray[Any],
    max_mode_number: int,
) -> NDArray[Any]:
    """Return where the mode numbers, of either sign, are at most `max_mode_number` in magnitude."""
    return numpy.flatnonzero(numpy.abs(mode_numbers) <= max_mode_number)


## } MODULE
