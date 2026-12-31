## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from dataclasses import dataclass
from enum import Enum
from functools import cached_property
from typing import Any

## third-party
import numpy

from numpy.typing import NDArray

## local
from sleipnir import transfer_types
from sleipnir.uniform_grid import _mode_grid

## personal (local)
from jormi.ww_arrays.uniform_grid.farrays_3d import farray_operators

##
## === DATA TYPES
##


class SourceQuantity(str, Enum):
    """The quantities that are filtered to a source shell; each term needs exactly one of them."""

    WEIGHTED_VELOCITY = "w"
    MAGNETIC_FIELD = "b"
    PRESSURE = "p"
    ACCELERATION = "a"
    VISCOUS_ACCELERATION = "nabla^2 v + nabla(div(v)) / 3"
    RESISTIVE_DIFFUSION = "nabla^2 b"


@dataclass(frozen=True)
class UnfilteredArrays:
    """
    The arrays that every source shell shares, over the whole grid or over a part of it.

    A part of the grid must carry enough neighbouring cells on each side for the derivatives of its inner cells.
    """

    cell_widths_3d: tuple[float, float, float]
    grad_order: int
    sqrt_rho_sarray_3d: NDArray[Any]
    v_varray_3d: NDArray[Any]
    b_varray_3d: NDArray[Any] | None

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


##
## === QUANTITY OF EACH TERM
##

_SOURCE_QUANTITY_LOOKUP = {
    transfer_types.TransferTerm.KINETIC_TO_KINETIC: SourceQuantity.WEIGHTED_VELOCITY,
    transfer_types.TransferTerm.MAGNETIC_TO_MAGNETIC: SourceQuantity.MAGNETIC_FIELD,
    transfer_types.TransferTerm.MAGNETIC_TO_KINETIC_BY_TENSION: SourceQuantity.MAGNETIC_FIELD,
    transfer_types.TransferTerm.KINETIC_TO_MAGNETIC_BY_TENSION: SourceQuantity.WEIGHTED_VELOCITY,
    transfer_types.TransferTerm.MAGNETIC_TO_KINETIC_BY_PRESSURE: SourceQuantity.MAGNETIC_FIELD,
    transfer_types.TransferTerm.KINETIC_TO_MAGNETIC_BY_PRESSURE: SourceQuantity.WEIGHTED_VELOCITY,
    transfer_types.TransferTerm.INTERNAL_TO_KINETIC: SourceQuantity.PRESSURE,
    transfer_types.TransferTerm.FORCING_TO_KINETIC: SourceQuantity.ACCELERATION,
    transfer_types.TransferTerm.VISCOUS_DISSIPATION: SourceQuantity.VISCOUS_ACCELERATION,
    transfer_types.TransferTerm.RESISTIVE_DISSIPATION: SourceQuantity.RESISTIVE_DIFFUSION,
}

_SPECTRAL_NAME_LOOKUP = {
    SourceQuantity.WEIGHTED_VELOCITY: "w",
    SourceQuantity.MAGNETIC_FIELD: "b",
    SourceQuantity.PRESSURE: "p",
    SourceQuantity.ACCELERATION: "a",
    SourceQuantity.VISCOUS_ACCELERATION: "v",
    SourceQuantity.RESISTIVE_DIFFUSION: "b",
}


def group_terms_by_source_quantity(
    terms: list[transfer_types.TransferTerm],
) -> dict[SourceQuantity, list[transfer_types.TransferTerm]]:
    """Group the terms that share a filtered quantity, so that only one has to be held at a time."""
    grouped_terms: dict[SourceQuantity, list[transfer_types.TransferTerm]] = {}
    for term in terms:
        grouped_terms.setdefault(_SOURCE_QUANTITY_LOOKUP[term], []).append(term)
    return grouped_terms


def get_spectral_name(
    source_quantity: SourceQuantity,
) -> str:
    """Return which transformed field the quantity is computed from: `w`, `b`, `p`, `a`, or `v`."""
    return _SPECTRAL_NAME_LOOKUP[source_quantity]


def get_sink_name(
    term: transfer_types.TransferTerm,
) -> str:
    """Return which transformed field the source array of the term is projected on: `w` or `b`."""
    if term.has_magnetic_sink:
        return "b"
    else:
        return "w"


def compute_spectral_source_quantity(
    source_quantity: SourceQuantity,
    *,
    spectral_farray: NDArray[Any],
    mode_grid: _mode_grid.ModeGrid,
) -> NDArray[Any]:
    """Compute the quantity from the transformed field that `get_spectral_name` names."""
    if source_quantity is SourceQuantity.VISCOUS_ACCELERATION:
        return (
            mode_grid.compute_spectral_laplacian(spectral_farray) +
            mode_grid.compute_spectral_grad_of_divergence(spectral_farray) / 3.0
        )
    elif source_quantity is SourceQuantity.RESISTIVE_DIFFUSION:
        return mode_grid.compute_spectral_laplacian(spectral_farray)
    else:
        return spectral_farray


##
## === SOURCE ARRAY OF EACH TERM
##


def _compute_directional_derivative(
    *,
    unfiltered_arrays: UnfilteredArrays,
    target_varray_3d: NDArray[Any],
    along_varray_3d: NDArray[Any],
) -> NDArray[Any]:
    return farray_operators.compute_varray_directional_derivative(
        target_varray_3d=target_varray_3d,
        along_varray_3d=along_varray_3d,
        cell_widths_3d=unfiltered_arrays.cell_widths_3d,
        grad_order=unfiltered_arrays.grad_order,
    )


def _compute_gradient(
    *,
    unfiltered_arrays: UnfilteredArrays,
    sarray_3d: NDArray[Any],
) -> NDArray[Any]:
    return farray_operators.compute_sarray_grad(
        sarray_3d,
        cell_widths_3d=unfiltered_arrays.cell_widths_3d,
        grad_order=unfiltered_arrays.grad_order,
    )


def _compute_divergence(
    *,
    unfiltered_arrays: UnfilteredArrays,
    varray_3d: NDArray[Any],
) -> NDArray[Any]:
    return farray_operators.compute_varray_divergence(
        varray_3d,
        cell_widths_3d=unfiltered_arrays.cell_widths_3d,
        grad_order=unfiltered_arrays.grad_order,
    )


def _compute_advection_and_compression(
    *,
    unfiltered_arrays: UnfilteredArrays,
    f_varray_3d: NDArray[Any],
) -> NDArray[Any]:
    """Compute `-(v_j d_j) f_i - f_i (d_j v_j) / 2`."""
    advection_varray_3d = _compute_directional_derivative(
        unfiltered_arrays=unfiltered_arrays,
        target_varray_3d=f_varray_3d,
        along_varray_3d=unfiltered_arrays.v_varray_3d,
    )
    return -advection_varray_3d - 0.5 * f_varray_3d * unfiltered_arrays.div_v_sarray_3d


def _compute_magnetic_tension_on_flow(
    *,
    unfiltered_arrays: UnfilteredArrays,
    b_varray_3d: NDArray[Any],
) -> NDArray[Any]:
    """Compute `(c_alfven_j d_j) b^Q_i`."""
    return _compute_directional_derivative(
        unfiltered_arrays=unfiltered_arrays,
        target_varray_3d=b_varray_3d,
        along_varray_3d=unfiltered_arrays.c_alfven_varray_3d,
    )


def _compute_field_line_stretching(
    *,
    unfiltered_arrays: UnfilteredArrays,
    w_varray_3d: NDArray[Any],
) -> NDArray[Any]:
    """Compute `d_j (c_alfven_j w^Q_i)`."""
    return numpy.stack(
        [
            _compute_divergence(
                unfiltered_arrays=unfiltered_arrays,
                varray_3d=unfiltered_arrays.c_alfven_varray_3d * _w_sarray_3d,
            ) for _w_sarray_3d in w_varray_3d
        ],
    )


def _compute_magnetic_pressure_on_flow(
    *,
    unfiltered_arrays: UnfilteredArrays,
    b_varray_3d: NDArray[Any],
) -> NDArray[Any]:
    """Compute `-d_i (b_j b^Q_j) / (2 sqrt(rho))`."""
    b_dot_b_sarray_3d = numpy.sum(unfiltered_arrays.get_b_varray_3d() * b_varray_3d, axis=0)
    grad_varray_3d = _compute_gradient(
        unfiltered_arrays=unfiltered_arrays,
        sarray_3d=b_dot_b_sarray_3d,
    )
    return -grad_varray_3d / (2.0 * unfiltered_arrays.sqrt_rho_sarray_3d)


def _compute_field_compression(
    *,
    unfiltered_arrays: UnfilteredArrays,
    w_varray_3d: NDArray[Any],
) -> NDArray[Any]:
    """Compute `-b_i d_j (w^Q_j / (2 sqrt(rho)))`."""
    half_v_varray_3d = w_varray_3d / (2.0 * unfiltered_arrays.sqrt_rho_sarray_3d)
    div_sarray_3d = _compute_divergence(
        unfiltered_arrays=unfiltered_arrays,
        varray_3d=half_v_varray_3d,
    )
    return -unfiltered_arrays.get_b_varray_3d() * div_sarray_3d


def _compute_thermal_pressure_on_flow(
    *,
    unfiltered_arrays: UnfilteredArrays,
    p_sarray_3d: NDArray[Any],
) -> NDArray[Any]:
    """Compute `-d_i p^Q / sqrt(rho)`."""
    grad_varray_3d = _compute_gradient(
        unfiltered_arrays=unfiltered_arrays,
        sarray_3d=p_sarray_3d,
    )
    return -grad_varray_3d / unfiltered_arrays.sqrt_rho_sarray_3d


def compute_source_varray(
    term: transfer_types.TransferTerm,
    *,
    unfiltered_arrays: UnfilteredArrays,
    source_farray_3d: NDArray[Any],
) -> NDArray[Any]:
    """
    Compute what the source shell adds to `dw_i/dt`, or to `db_i/dt` when the sink of the term is magnetic.

    `source_farray_3d` holds the quantity that the term needs, filtered to the source shell, with its components
    on the first axis. The two dissipation terms are per unit viscosity and per unit resistivity.
    """
    terms = transfer_types.TransferTerm
    if term in (terms.KINETIC_TO_KINETIC, terms.MAGNETIC_TO_MAGNETIC):
        return _compute_advection_and_compression(
            unfiltered_arrays=unfiltered_arrays,
            f_varray_3d=source_farray_3d,
        )
    elif term is terms.MAGNETIC_TO_KINETIC_BY_TENSION:
        return _compute_magnetic_tension_on_flow(
            unfiltered_arrays=unfiltered_arrays,
            b_varray_3d=source_farray_3d,
        )
    elif term is terms.KINETIC_TO_MAGNETIC_BY_TENSION:
        return _compute_field_line_stretching(
            unfiltered_arrays=unfiltered_arrays,
            w_varray_3d=source_farray_3d,
        )
    elif term is terms.MAGNETIC_TO_KINETIC_BY_PRESSURE:
        return _compute_magnetic_pressure_on_flow(
            unfiltered_arrays=unfiltered_arrays,
            b_varray_3d=source_farray_3d,
        )
    elif term is terms.KINETIC_TO_MAGNETIC_BY_PRESSURE:
        return _compute_field_compression(
            unfiltered_arrays=unfiltered_arrays,
            w_varray_3d=source_farray_3d,
        )
    elif term is terms.INTERNAL_TO_KINETIC:
        return _compute_thermal_pressure_on_flow(
            unfiltered_arrays=unfiltered_arrays,
            p_sarray_3d=source_farray_3d[0],
        )
    elif term in (terms.FORCING_TO_KINETIC, terms.VISCOUS_DISSIPATION):
        ## sqrt(rho) times the acceleration of the shell
        return unfiltered_arrays.sqrt_rho_sarray_3d * source_farray_3d
    else:
        return source_farray_3d


## } MODULE
