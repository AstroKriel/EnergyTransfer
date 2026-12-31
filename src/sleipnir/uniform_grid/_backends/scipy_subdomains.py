## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from functools import partial
from typing import Any

## third-party
import numpy

from numpy.typing import NDArray

## local
from sleipnir import shell_types, transfer_types
from sleipnir.uniform_grid import (
    _compute_sources,
    _subdomain_communicators,
    _subdomain_transforms,
    _thread_team,
    _tiled_arrays,
    flow_field_types,
)

## personal (local)
from jormi.ww_fields.uniform_grid.fields_3d import field_models

##
## === CONSTANTS
##

## wide enough that few cells are ghosts, and small enough that the temporary arrays of a thread stay small
_MAX_TILE_WIDTH = 32

##
## === PREPARE THE FIELDS
##


def _create_real_farrays(
    *,
    flow_fields_3d: flow_field_types.FlowFields_3D,
    dtype: type[numpy.floating[Any]],
) -> dict[str, NDArray[Any]]:
    """Collect the real fields that the terms multiply with; scalars are held as one-component vectors."""
    real_farrays = {
        "sqrt_rho":
        numpy.sqrt(field_models.extract_3d_sarray(flow_fields_3d.density_sfield_3d), dtype=dtype)[None],
        "v":
        field_models.extract_3d_varray(flow_fields_3d.velocity_vfield_3d).astype(dtype, copy=False),
    }
    if flow_fields_3d.magnetic_vfield_3d is not None:
        b_varray_3d = field_models.extract_3d_varray(flow_fields_3d.magnetic_vfield_3d)
        real_farrays["b"] = b_varray_3d.astype(dtype, copy=False)
    return real_farrays


def _create_spectral_farray(
    name: str,
    *,
    flow_fields_3d: flow_field_types.FlowFields_3D,
    real_farrays: dict[str, NDArray[Any]],
    subdomain_transforms: _subdomain_transforms.SubdomainTransforms,
    dtype: type[numpy.floating[Any]],
) -> NDArray[Any]:
    """Transform `w`, `v`, `b`, `p`, or `a`, one component at a time."""
    if name == "w":
        sarrays_3d = (real_farrays["sqrt_rho"][0] * _v_sarray_3d for _v_sarray_3d in real_farrays["v"])
    elif name in ("v", "b"):
        sarrays_3d = iter(real_farrays[name])
    elif name == "p":
        assert flow_fields_3d.pressure_sfield_3d is not None
        p_sarray_3d = field_models.extract_3d_sarray(flow_fields_3d.pressure_sfield_3d)
        sarrays_3d = iter([p_sarray_3d.astype(dtype, copy=False)])
    else:
        assert flow_fields_3d.acceleration_vfield_3d is not None
        a_varray_3d = field_models.extract_3d_varray(flow_fields_3d.acceleration_vfield_3d)
        sarrays_3d = iter(
            a_varray_3d.astype(
                dtype,
                copy=False,
            ),
        )
    return numpy.stack([subdomain_transforms.transform_to_spectral(_sarray_3d) for _sarray_3d in sarrays_3d])


##
## === COMPUTE THE SOURCE ARRAYS IN TILES
##


def _fill_source_tile(
    tile: _tiled_arrays.Tile,
    *,
    term: transfer_types.TransferTerm,
    cell_width: float,
    grad_order: int,
    real_subdomains: dict[str, _tiled_arrays.GhostedSubdomain],
    source_subdomain: _tiled_arrays.GhostedSubdomain,
    out_varray_3d: NDArray[Any],
) -> None:
    if "b" in real_subdomains:
        b_varray_3d = real_subdomains["b"].extract_tile(tile)
    else:
        b_varray_3d = None
    source_varray_3d = _compute_sources.compute_source_varray(
        term,
        unfiltered_arrays=_compute_sources.UnfilteredArrays(
            cell_widths_3d=(cell_width, cell_width, cell_width),
            grad_order=grad_order,
            sqrt_rho_sarray_3d=real_subdomains["sqrt_rho"].extract_tile(tile)[0],
            v_varray_3d=real_subdomains["v"].extract_tile(tile),
            b_varray_3d=b_varray_3d,
        ),
        source_farray_3d=source_subdomain.extract_tile(tile),
    )
    ## the derivatives are wrong in the ghost cells, because they have no neighbours of their own
    num_ghosts = source_subdomain.num_ghosts
    out_varray_3d[:, tile.planes, tile.rows] = source_varray_3d[
        :,
        num_ghosts:-num_ghosts,
        num_ghosts:-num_ghosts,
    ]


##
## === COMPUTE THE RATES ON SUBDOMAINS
##


def compute_rates(
    flow_fields_3d: flow_field_types.FlowFields_3D,
    *,
    subdomain_communicator: _subdomain_communicators.SubdomainCommunicator,
    num_threads: int,
    shells: shell_types.Shells,
    terms: list[transfer_types.TransferTerm],
    grad_order: int,
    dtype: type[numpy.floating[Any]],
) -> dict[transfer_types.TransferTerm, NDArray[Any]]:
    """
    Compute the rates of every term, indexed `[source shell, sink shell]`; every rank returns all of them.

    Parameters
    ---
    - `flow_fields_3d`:
        The fields on the subdomain of this rank, which is the whole grid when there is one rank.

    - `dtype`:
        The precision that fields are stored and transformed in. Derivatives and sums over modes are always in
        double precision.
    """
    num_planes = flow_fields_3d.domain.resolution[0]
    num_cells = flow_fields_3d.full_domain.resolution[0]
    domain_length = float(flow_fields_3d.full_domain.domain_lengths[0])
    with _thread_team.ThreadTeam(num_threads) as thread_team:
        subdomain_transforms = _subdomain_transforms.SubdomainTransforms(
            num_cells=num_cells,
            domain_length=domain_length,
            shells=shells,
            subdomain_communicator=subdomain_communicator,
            thread_team=thread_team,
        )
        create_ghosted_subdomain = partial(
            _tiled_arrays.GhostedSubdomain.from_subdomain,
            subdomain_communicator=subdomain_communicator,
            num_ghosts=grad_order // 2,
        )
        real_farrays = _create_real_farrays(
            flow_fields_3d=flow_fields_3d,
            dtype=dtype,
        )
        real_subdomains = {
            _name: create_ghosted_subdomain(_farray_3d)
            for _name, _farray_3d in real_farrays.items()
        }
        grouped_terms = _compute_sources.group_terms_by_source_quantity(terms)
        source_names = [_compute_sources.get_spectral_name(_quantity) for _quantity in grouped_terms]
        sink_names = [_compute_sources.get_sink_name(_term) for _term in terms]
        spectral_farrays = {
            _name:
            _create_spectral_farray(
                _name,
                flow_fields_3d=flow_fields_3d,
                real_farrays=real_farrays,
                subdomain_transforms=subdomain_transforms,
                dtype=dtype,
            )
            for _name in dict.fromkeys(source_names + sink_names)
        }
        tiles = _tiled_arrays.create_tiles(
            num_planes=num_planes,
            num_rows=num_cells,
            max_tile_width=_MAX_TILE_WIDTH,
        )
        source_varray_3d = numpy.empty_like(real_farrays["v"])
        rates_by_term = {_term: numpy.zeros((shells.num_shells, shells.num_shells)) for _term in terms}
        for source_index in range(shells.num_shells):
            for source_quantity, terms_in_group in grouped_terms.items():
                spectral_name = _compute_sources.get_spectral_name(source_quantity)
                source_subdomain = create_ghosted_subdomain(
                    subdomain_transforms.compute_source_farray(
                        source_quantity,
                        spectral_farray=spectral_farrays[spectral_name],
                        shell_index=source_index,
                    ),
                )
                for term in terms_in_group:
                    thread_team.run(
                        partial(
                            _fill_source_tile,
                            term=term,
                            cell_width=domain_length / num_cells,
                            grad_order=grad_order,
                            real_subdomains=real_subdomains,
                            source_subdomain=source_subdomain,
                            out_varray_3d=source_varray_3d,
                        ),
                        items=tiles,
                    )
                    spectral_sink_varray = spectral_farrays[_compute_sources.get_sink_name(term)]
                    for spectral_sink_sarray, source_sarray_3d in zip(
                            spectral_sink_varray,
                            source_varray_3d,
                            strict=True,
                    ):
                        rates_by_term[term][source_index
                                            ] += subdomain_transforms.compute_shell_sums_of_product(
                                                spectral_f_sarray=spectral_sink_sarray,
                                                spectral_g_sarray=subdomain_transforms.
                                                transform_to_spectral(source_sarray_3d),
                                            )
    return {_term: subdomain_communicator.sum_over_ranks(_rates) for _term, _rates in rates_by_term.items()}


## } MODULE
