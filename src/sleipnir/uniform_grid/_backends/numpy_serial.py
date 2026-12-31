## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from typing import Any

## third-party
import numpy

from numpy.typing import NDArray

## local
from sleipnir import shell_types, transfer_types
from sleipnir.uniform_grid import (
    _compute_sources,
    _spectral_grid,
    flow_field_types,
)

## personal (local)
from jormi.ww_fields.uniform_grid.fields_3d import field_models

##
## === INTERNAL HELPERS
##


def _extract_float64_varray(
    vfield_3d: field_models.VectorField_3D,
) -> NDArray[Any]:
    return field_models.extract_3d_varray(vfield_3d).astype(numpy.float64)


def _create_unfiltered_arrays(
    *,
    flow_fields_3d: flow_field_types.FlowFields_3D,
    grad_order: int,
) -> _compute_sources.UnfilteredArrays:
    if flow_fields_3d.magnetic_vfield_3d is None:
        b_varray_3d = None
    else:
        b_varray_3d = _extract_float64_varray(flow_fields_3d.magnetic_vfield_3d)
    return _compute_sources.UnfilteredArrays(
        cell_widths_3d=flow_fields_3d.domain.cell_widths,
        grad_order=grad_order,
        sqrt_rho_sarray_3d=numpy.sqrt(
            field_models.extract_3d_sarray(flow_fields_3d.density_sfield_3d).astype(numpy.float64),
        ),
        v_varray_3d=_extract_float64_varray(flow_fields_3d.velocity_vfield_3d),
        b_varray_3d=b_varray_3d,
    )


def _create_spectral_farrays(
    *,
    flow_fields_3d: flow_field_types.FlowFields_3D,
    unfiltered_arrays: _compute_sources.UnfilteredArrays,
    spectral_grid: _spectral_grid.SpectralGrid,
) -> dict[str, NDArray[Any]]:
    """Transform every field that is filtered; scalars are held as one-component vectors."""
    spectral_farrays = {
        "w":
        spectral_grid.transform_to_spectral(
            unfiltered_arrays.sqrt_rho_sarray_3d * unfiltered_arrays.v_varray_3d,
        ),
        "v":
        spectral_grid.transform_to_spectral(unfiltered_arrays.v_varray_3d),
    }
    if unfiltered_arrays.b_varray_3d is not None:
        spectral_farrays["b"] = spectral_grid.transform_to_spectral(unfiltered_arrays.b_varray_3d)
    if flow_fields_3d.pressure_sfield_3d is not None:
        p_sarray_3d = field_models.extract_3d_sarray(flow_fields_3d.pressure_sfield_3d).astype(numpy.float64)
        spectral_farrays["p"] = spectral_grid.transform_to_spectral(p_sarray_3d[None])
    if flow_fields_3d.acceleration_vfield_3d is not None:
        a_varray_3d = _extract_float64_varray(flow_fields_3d.acceleration_vfield_3d)
        spectral_farrays["a"] = spectral_grid.transform_to_spectral(a_varray_3d)
    return spectral_farrays


##
## === COMPUTE THE RATES ON ONE CORE
##


def compute_rates(
    flow_fields_3d: flow_field_types.FlowFields_3D,
    *,
    shells: shell_types.Shells,
    terms: list[transfer_types.TransferTerm],
    grad_order: int,
) -> dict[transfer_types.TransferTerm, NDArray[Any]]:
    """
    Compute the rates of every term, indexed `[source shell, sink shell]`.

    This is the reference for the other backends: every array covers the whole grid, and every transform is whole.
    """
    spectral_grid = _spectral_grid.SpectralGrid(
        num_cells=flow_fields_3d.domain.resolution[0],
        domain_length=flow_fields_3d.domain.domain_lengths[0],
        shells=shells,
    )
    unfiltered_arrays = _create_unfiltered_arrays(
        flow_fields_3d=flow_fields_3d,
        grad_order=grad_order,
    )
    spectral_farrays = _create_spectral_farrays(
        flow_fields_3d=flow_fields_3d,
        unfiltered_arrays=unfiltered_arrays,
        spectral_grid=spectral_grid,
    )
    grouped_terms = _compute_sources.group_terms_by_source_quantity(terms)
    rates_by_term = {_term: numpy.zeros((shells.num_shells, shells.num_shells)) for _term in terms}
    for source_index in range(shells.num_shells):
        for source_quantity, terms_in_group in grouped_terms.items():
            spectral_name = _compute_sources.get_spectral_name(source_quantity)
            spectral_source_farray = _compute_sources.compute_spectral_source_quantity(
                source_quantity,
                spectral_farray=spectral_grid.extract_shell(
                    spectral_farrays[spectral_name],
                    shell_index=source_index,
                ),
                mode_grid=spectral_grid.mode_grid,
            )
            source_farray_3d = spectral_grid.transform_to_real(spectral_source_farray)
            for term in terms_in_group:
                source_varray_3d = _compute_sources.compute_source_varray(
                    term,
                    unfiltered_arrays=unfiltered_arrays,
                    source_farray_3d=source_farray_3d,
                )
                rates_by_term[term][source_index] = spectral_grid.compute_shell_averages_of_product(
                    spectral_f_varray=spectral_farrays[_compute_sources.get_sink_name(term)],
                    spectral_g_varray=spectral_grid.transform_to_spectral(source_varray_3d),
                )
    return rates_by_term


## } MODULE
