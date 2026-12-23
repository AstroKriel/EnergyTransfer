## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from collections.abc import Sequence
from typing import Any

## third-party
import numpy
from numpy.typing import NDArray

## local
from sleipnir import shell_types, transfer_types
from sleipnir.uniform_grid import _compute_sources, _spectral_grid, flow_field_types

## personal (local)
from jormi.ww_fields.uniform_grid.fields_3d import field_models
from jormi.ww_validation import validate_types

##
## === INTERNAL HELPERS
##


def _ensure_terms_are_available(
    *,
    flow_fields_3d: flow_field_types.FlowFields_3D,
    terms: Sequence[transfer_types.TransferTerm],
) -> None:
    if len(terms) == 0:
        raise ValueError("`<terms>` must hold at least one term.")
    available_terms = flow_fields_3d.get_available_terms()
    for term in terms:
        validate_types.ensure_type(
            param=term,
            param_name="<terms>",
            valid_types=transfer_types.TransferTerm,
        )
        if term not in available_terms:
            raise ValueError(
                f"`<terms>` includes `{term.name}`, but `<flow_fields_3d>` lacks a field that it needs.",
            )


def _extract_float64_varray(
    vfield_3d: field_models.VectorField_3D,
) -> NDArray[Any]:
    return field_models.extract_3d_varray(vfield_3d).astype(numpy.float64)


def _create_unfiltered_arrays(
    *,
    flow_fields_3d: flow_field_types.FlowFields_3D,
    spectral_grid: _spectral_grid.SpectralGrid,
    grad_order: int,
) -> _compute_sources.UnfilteredArrays:
    sqrt_rho_sarray_3d = numpy.sqrt(
        field_models.extract_3d_sarray(flow_fields_3d.density_sfield_3d).astype(numpy.float64),
    )
    v_varray_3d = _extract_float64_varray(flow_fields_3d.velocity_vfield_3d)
    spectral_farrays = {
        "w": spectral_grid.transform_to_spectral(sqrt_rho_sarray_3d * v_varray_3d),
        "v": spectral_grid.transform_to_spectral(v_varray_3d),
    }
    if flow_fields_3d.magnetic_vfield_3d is None:
        b_varray_3d = None
    else:
        b_varray_3d = _extract_float64_varray(flow_fields_3d.magnetic_vfield_3d)
        spectral_farrays["b"] = spectral_grid.transform_to_spectral(b_varray_3d)
    if flow_fields_3d.pressure_sfield_3d is not None:
        p_sarray_3d = field_models.extract_3d_sarray(flow_fields_3d.pressure_sfield_3d).astype(numpy.float64)
        spectral_farrays["p"] = spectral_grid.transform_to_spectral(p_sarray_3d[None])
    if flow_fields_3d.acceleration_vfield_3d is not None:
        a_varray_3d = _extract_float64_varray(flow_fields_3d.acceleration_vfield_3d)
        spectral_farrays["a"] = spectral_grid.transform_to_spectral(a_varray_3d)
    return _compute_sources.UnfilteredArrays(
        cell_widths_3d=flow_fields_3d.domain.cell_widths,
        grad_order=grad_order,
        sqrt_rho_sarray_3d=sqrt_rho_sarray_3d,
        v_varray_3d=v_varray_3d,
        b_varray_3d=b_varray_3d,
        spectral_farrays=spectral_farrays,
    )


##
## === PUBLIC FUNCTIONS
##


def compute_shell_transfers(
    flow_fields_3d: flow_field_types.FlowFields_3D,
    *,
    shells: shell_types.Shells,
    terms: Sequence[transfer_types.TransferTerm] | None = None,
    grad_order: int = 2,
) -> dict[transfer_types.TransferTerm, transfer_types.ShellTransfers]:
    """
    Compute the shell-to-shell energy transfer rates of Grete et al. (2017, 2023).

    Parameters
    ---
    - `terms`:
        Which terms to compute; `None` computes every term that the fields allow.

    - `grad_order`:
        Order of the centred differences: 2, 4, or 6. Grete et al. use 2. The two dissipation terms take their
        derivatives in Fourier space instead, and are given per unit viscosity and per unit resistivity.
    """
    if terms is None:
        terms = flow_fields_3d.get_available_terms()
    _ensure_terms_are_available(
        flow_fields_3d=flow_fields_3d,
        terms=terms,
    )
    spectral_grid = _spectral_grid.SpectralGrid(
        num_cells=flow_fields_3d.domain.resolution[0],
        domain_length=flow_fields_3d.domain.domain_lengths[0],
        shells=shells,
    )
    unfiltered_arrays = _create_unfiltered_arrays(
        flow_fields_3d=flow_fields_3d,
        spectral_grid=spectral_grid,
        grad_order=grad_order,
    )
    rates_by_term = {_term: numpy.zeros((shells.num_shells, shells.num_shells)) for _term in terms}
    for source_index in range(shells.num_shells):
        source_shell = _compute_sources.SourceShell(
            unfiltered_arrays=unfiltered_arrays,
            spectral_grid=spectral_grid,
            shell_index=source_index,
        )
        for term, rates in rates_by_term.items():
            if term.has_magnetic_sink:
                sink_quantity = "b"
            else:
                sink_quantity = "w"
            source_varray_3d = source_shell.compute_source_varray(term)
            rates[source_index] = spectral_grid.compute_shell_averages_of_product(
                spectral_f_varray=unfiltered_arrays.spectral_farrays[sink_quantity],
                spectral_g_varray=spectral_grid.transform_to_spectral(source_varray_3d),
            )
    return {
        _term: transfer_types.ShellTransfers(
            term=_term,
            shells=shells,
            rates=_rates,
        )
        for _term, _rates in rates_by_term.items()
    }


## } MODULE
