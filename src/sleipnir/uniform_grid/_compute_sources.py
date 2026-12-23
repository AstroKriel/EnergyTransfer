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
from sleipnir import transfer_types
from sleipnir.uniform_grid import _spectral_grid

## personal (local)
from jormi.ww_arrays.uniform_grid.farrays_3d import farray_operators

##
## === DATA TYPES
##


@dataclass(frozen=True)
class UnfilteredArrays:
    """
    The arrays that every source shell shares.

    Fields
    ---
    - `spectral_farrays`:
        Transforms of the fields that a source shell filters, by quantity: `w`, `v`, `b`, `p`, `a`. Scalars are
        held as one-component vectors.
    """

    cell_widths_3d: tuple[float, float, float]
    grad_order: int
    sqrt_rho_sarray_3d: NDArray[Any]
    v_varray_3d: NDArray[Any]
    b_varray_3d: NDArray[Any] | None
    spectral_farrays: dict[str, NDArray[Any]]

    @cached_property
    def div_v_sarray_3d(
        self,
    ) -> NDArray[Any]:
        return farray_operators.compute_varray_divergence(
            self.v_varray_3d,
            cell_widths_3d=self.cell_widths_3d,
            grad_order=self.grad_order,
        )

    @cached_property
    def c_alfven_varray_3d(
        self,
    ) -> NDArray[Any]:
        return self.get_b_varray_3d() / self.sqrt_rho_sarray_3d

    def get_b_varray_3d(
        self,
    ) -> NDArray[Any]:
        if self.b_varray_3d is None:
            raise ValueError("`<b_varray_3d>` must not be `None` for a magnetic term.")
        return self.b_varray_3d


@dataclass(frozen=True)
class SourceShell:
    """The fields filtered to one source shell `Q`, and the source array of each term that they give."""

    unfiltered_arrays: UnfilteredArrays
    spectral_grid: _spectral_grid.SpectralGrid
    shell_index: int

    def _filter_spectral(
        self,
        quantity: str,
    ) -> NDArray[Any]:
        return self.spectral_grid.extract_shell(
            self.unfiltered_arrays.spectral_farrays[quantity],
            shell_index=self.shell_index,
        )

    @cached_property
    def _w_varray_3d(
        self,
    ) -> NDArray[Any]:
        return self.spectral_grid.transform_to_real(self._filter_spectral("w"))

    @cached_property
    def _b_varray_3d(
        self,
    ) -> NDArray[Any]:
        return self.spectral_grid.transform_to_real(self._filter_spectral("b"))

    def _compute_gradient(
        self,
        sarray_3d: NDArray[Any],
    ) -> NDArray[Any]:
        return farray_operators.compute_sarray_grad(
            sarray_3d,
            cell_widths_3d=self.unfiltered_arrays.cell_widths_3d,
            grad_order=self.unfiltered_arrays.grad_order,
        )

    def _compute_divergence(
        self,
        varray_3d: NDArray[Any],
    ) -> NDArray[Any]:
        return farray_operators.compute_varray_divergence(
            varray_3d,
            cell_widths_3d=self.unfiltered_arrays.cell_widths_3d,
            grad_order=self.unfiltered_arrays.grad_order,
        )

    def _compute_directional_derivative(
        self,
        *,
        target_varray_3d: NDArray[Any],
        along_varray_3d: NDArray[Any],
    ) -> NDArray[Any]:
        return farray_operators.compute_varray_directional_derivative(
            target_varray_3d=target_varray_3d,
            along_varray_3d=along_varray_3d,
            cell_widths_3d=self.unfiltered_arrays.cell_widths_3d,
            grad_order=self.unfiltered_arrays.grad_order,
        )

    def _compute_advection_and_compression(
        self,
        f_varray_3d: NDArray[Any],
    ) -> NDArray[Any]:
        """Compute `-(v_j d_j) f_i - f_i (d_j v_j) / 2`."""
        advection_varray_3d = self._compute_directional_derivative(
            target_varray_3d=f_varray_3d,
            along_varray_3d=self.unfiltered_arrays.v_varray_3d,
        )
        return -advection_varray_3d - 0.5 * f_varray_3d * self.unfiltered_arrays.div_v_sarray_3d

    def _compute_magnetic_tension_on_flow(
        self,
    ) -> NDArray[Any]:
        """Compute `(c_alfven_j d_j) b^Q_i`."""
        return self._compute_directional_derivative(
            target_varray_3d=self._b_varray_3d,
            along_varray_3d=self.unfiltered_arrays.c_alfven_varray_3d,
        )

    def _compute_field_line_stretching(
        self,
    ) -> NDArray[Any]:
        """Compute `d_j (c_alfven_j w^Q_i)`."""
        return numpy.stack(
            [
                self._compute_divergence(self.unfiltered_arrays.c_alfven_varray_3d * _w_sarray_3d)
                for _w_sarray_3d in self._w_varray_3d
            ],
        )

    def _compute_magnetic_pressure_on_flow(
        self,
    ) -> NDArray[Any]:
        """Compute `-d_i (b_j b^Q_j) / (2 sqrt(rho))`."""
        b_dot_b_sarray_3d = numpy.sum(self.unfiltered_arrays.get_b_varray_3d() * self._b_varray_3d, axis=0)
        return -self._compute_gradient(b_dot_b_sarray_3d) / (2.0 * self.unfiltered_arrays.sqrt_rho_sarray_3d)

    def _compute_field_compression(
        self,
    ) -> NDArray[Any]:
        """Compute `-b_i d_j (w^Q_j / (2 sqrt(rho)))`."""
        half_v_varray_3d = self._w_varray_3d / (2.0 * self.unfiltered_arrays.sqrt_rho_sarray_3d)
        return -self.unfiltered_arrays.get_b_varray_3d() * self._compute_divergence(half_v_varray_3d)

    def _compute_thermal_pressure_on_flow(
        self,
    ) -> NDArray[Any]:
        """Compute `-d_i p^Q / sqrt(rho)`."""
        p_sarray_3d = self.spectral_grid.transform_to_real(self._filter_spectral("p"))[0]
        return -self._compute_gradient(p_sarray_3d) / self.unfiltered_arrays.sqrt_rho_sarray_3d

    def _compute_forcing_on_flow(
        self,
    ) -> NDArray[Any]:
        """Compute `sqrt(rho) a^Q_i`."""
        a_varray_3d = self.spectral_grid.transform_to_real(self._filter_spectral("a"))
        return self.unfiltered_arrays.sqrt_rho_sarray_3d * a_varray_3d

    def _compute_viscous_force_on_flow(
        self,
    ) -> NDArray[Any]:
        """Compute `sqrt(rho) (nabla^2 v^Q_i + d_i d_j v^Q_j / 3)`."""
        spectral_v_varray = self._filter_spectral("v")
        spectral_force_varray = (
            self.spectral_grid.compute_spectral_laplacian(spectral_v_varray) +
            self.spectral_grid.compute_spectral_grad_of_divergence(spectral_v_varray) / 3.0
        )
        return self.unfiltered_arrays.sqrt_rho_sarray_3d * self.spectral_grid.transform_to_real(
            spectral_force_varray,
        )

    def _compute_resistive_diffusion(
        self,
    ) -> NDArray[Any]:
        """Compute `nabla^2 b^Q_i`."""
        return self.spectral_grid.transform_to_real(
            self.spectral_grid.compute_spectral_laplacian(self._filter_spectral("b")),
        )

    def compute_source_varray(
        self,
        term: transfer_types.TransferTerm,
    ) -> NDArray[Any]:
        """
        Compute what the source shell adds to `dw_i/dt`, or to `db_i/dt` when the sink of the term is magnetic.

        The two dissipation terms are per unit viscosity and per unit resistivity.
        """
        terms = transfer_types.TransferTerm
        if term is terms.KINETIC_TO_KINETIC:
            return self._compute_advection_and_compression(self._w_varray_3d)
        elif term is terms.MAGNETIC_TO_MAGNETIC:
            return self._compute_advection_and_compression(self._b_varray_3d)
        elif term is terms.MAGNETIC_TO_KINETIC_BY_TENSION:
            return self._compute_magnetic_tension_on_flow()
        elif term is terms.KINETIC_TO_MAGNETIC_BY_TENSION:
            return self._compute_field_line_stretching()
        elif term is terms.MAGNETIC_TO_KINETIC_BY_PRESSURE:
            return self._compute_magnetic_pressure_on_flow()
        elif term is terms.KINETIC_TO_MAGNETIC_BY_PRESSURE:
            return self._compute_field_compression()
        elif term is terms.INTERNAL_TO_KINETIC:
            return self._compute_thermal_pressure_on_flow()
        elif term is terms.FORCING_TO_KINETIC:
            return self._compute_forcing_on_flow()
        elif term is terms.VISCOUS_DISSIPATION:
            return self._compute_viscous_force_on_flow()
        else:
            return self._compute_resistive_diffusion()


## } MODULE
