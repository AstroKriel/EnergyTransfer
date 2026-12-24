## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from collections.abc import Sequence

## third-party
import numpy

## local
from sleipnir import shell_types, transfer_types
from sleipnir.uniform_grid import (
    _slab_communicators,
    _thread_team,
    _validate_terms,
    flow_field_types,
    flow_slab_types,
)
from sleipnir.uniform_grid._backends import backend_types, numpy_serial, scipy_slabs

## personal (local)
from jormi.ww_fields.uniform_grid.fields_3d import field_models

##
## === INTERNAL HELPERS
##


def _create_whole_slab(
    flow_fields_3d: flow_field_types.FlowFields_3D,
) -> flow_slab_types.FlowSlab_3D:
    """View the whole grid as one slab; no field is copied."""
    if flow_fields_3d.magnetic_vfield_3d is None:
        magnetic_varray_3d = None
    else:
        magnetic_varray_3d = field_models.extract_3d_varray(flow_fields_3d.magnetic_vfield_3d)
    if flow_fields_3d.pressure_sfield_3d is None:
        pressure_sarray_3d = None
    else:
        pressure_sarray_3d = field_models.extract_3d_sarray(flow_fields_3d.pressure_sfield_3d)
    if flow_fields_3d.acceleration_vfield_3d is None:
        acceleration_varray_3d = None
    else:
        acceleration_varray_3d = field_models.extract_3d_varray(flow_fields_3d.acceleration_vfield_3d)
    return flow_slab_types.FlowSlab_3D(
        num_cells=flow_fields_3d.domain.resolution[0],
        domain_length=float(flow_fields_3d.domain.domain_lengths[0]),
        density_sarray_3d=field_models.extract_3d_sarray(flow_fields_3d.density_sfield_3d),
        velocity_varray_3d=field_models.extract_3d_varray(flow_fields_3d.velocity_vfield_3d),
        magnetic_varray_3d=magnetic_varray_3d,
        pressure_sarray_3d=pressure_sarray_3d,
        acceleration_varray_3d=acceleration_varray_3d,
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
    backend: str | backend_types.Backends = backend_types.Backends.NUMPY_SERIAL,
    num_threads: int | None = None,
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

    - `backend`:
        A `Backends` member or its value; every backend gives the same rates, to rounding error.

    - `num_threads`:
        Only for the `scipy-threads` backend; `None` uses every core that this process may use.
    """
    resolved_backend = backend_types.resolve_backend(backend)
    resolved_terms = _validate_terms.as_available_terms(
        terms,
        available_terms=flow_fields_3d.get_available_terms(),
    )
    if resolved_backend is backend_types.Backends.NUMPY_SERIAL:
        if num_threads is not None:
            raise ValueError(f"`<num_threads>` must be `None` for the `{resolved_backend.value}` backend.")
        rates_by_term = numpy_serial.compute_rates(
            flow_fields_3d,
            shells=shells,
            terms=resolved_terms,
            grad_order=grad_order,
        )
    else:
        rates_by_term = scipy_slabs.compute_rates(
            _create_whole_slab(flow_fields_3d),
            slab_communicator=_slab_communicators.SingleProcess(),
            num_threads=_thread_team.resolve_num_threads(num_threads),
            shells=shells,
            terms=resolved_terms,
            grad_order=grad_order,
            dtype=numpy.float64,
        )
    return transfer_types.create_transfers_by_term(
        rates_by_term,
        shells=shells,
    )


## } MODULE
