## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from collections.abc import Sequence
from typing import Any

## third-party
import numpy

## local
from sleipnir import shell_types, transfer_types
from sleipnir.uniform_grid import (
    _subdomain_communicators,
    _validate_terms,
    flow_field_types,
)
from sleipnir.uniform_grid._backends import scipy_subdomains

## personal (local)
from jormi.ww_fields.uniform_grid.fields_3d import domain_models

##
## === VALIDATION
##


def _ensure_domain_fits_rank(
    *,
    flow_fields_3d: flow_field_types.FlowFields_3D,
    mpi_communicator: Any,
    grad_order: int,
) -> None:
    own_subdomain = create_own_subdomain(
        flow_fields_3d.full_domain,
        mpi_communicator=mpi_communicator,
    )
    if flow_fields_3d.domain != own_subdomain:
        raise ValueError(
            "`<flow_fields_3d>` must be on the subdomain that `create_own_subdomain` gives this process,"
            f" with `cell_range` {own_subdomain.cell_range}; got the domain {flow_fields_3d.domain}.",
        )
    num_planes = own_subdomain.resolution[0]
    if num_planes < grad_order // 2:
        raise ValueError(
            f"every process must hold at least {grad_order // 2} planes for `<grad_order>` {grad_order};"
            f" got {num_planes} on rank {mpi_communicator.Get_rank()}.",
        )


##
## === PUBLIC FUNCTIONS
##


def create_own_subdomain(
    full_domain_3d: domain_models.UniformGridDomain_3D,
    *,
    mpi_communicator: Any,
) -> domain_models.Subdomain_3D:
    """
    Create the subdomain that this process must load: some planes along the first axis, and all of the other two.

    This split is commonly called a slab decomposition.
    """
    num_x0_cells, num_x1_cells, num_x2_cells = full_domain_3d.resolution
    return domain_models.Subdomain_3D(
        full_domain=full_domain_3d,
        cell_range=(
            _subdomain_communicators.get_subdomain_slice(
                num_x0_cells,
                num_ranks=int(mpi_communicator.Get_size()),
                rank_index=int(mpi_communicator.Get_rank()),
            ),
            slice(0, num_x1_cells),
            slice(0, num_x2_cells),
        ),
    )


def compute_shell_transfers(
    flow_fields_3d: flow_field_types.FlowFields_3D,
    *,
    mpi_communicator: Any,
    shells: shell_types.Shells,
    terms: Sequence[transfer_types.TransferTerm] | None = None,
    grad_order: int = 2,
    num_threads: int = 1,
    use_single_precision: bool = False,
) -> dict[transfer_types.TransferTerm, transfer_types.ShellTransfers]:
    """
    Compute the same rates as `compute_transfers.compute_shell_transfers`, with the grid split over MPI processes.

    Every process calls this with the fields on its own subdomain, from `create_own_subdomain`, and otherwise equal
    arguments. Every process returns all of the rates.

    Parameters
    ---
    - `mpi_communicator`:
        An `mpi4py` communicator, such as `MPI.COMM_WORLD`.

    - `num_threads`:
        Threads of each process. Fewer processes with more threads each hold fewer ghost planes.

    - `use_single_precision`:
        Store and transform the fields in single precision, which halves the memory.
    """
    subdomain_communicator = _subdomain_communicators.MpiProcesses(mpi_communicator)
    _ensure_domain_fits_rank(
        flow_fields_3d=flow_fields_3d,
        mpi_communicator=mpi_communicator,
        grad_order=grad_order,
    )
    if use_single_precision:
        dtype = numpy.float32
    else:
        dtype = numpy.float64
    rates_by_term = scipy_subdomains.compute_rates(
        flow_fields_3d,
        subdomain_communicator=subdomain_communicator,
        num_threads=num_threads,
        shells=shells,
        terms=_validate_terms.as_available_terms(
            terms,
            available_terms=flow_fields_3d.get_available_terms(),
        ),
        grad_order=grad_order,
        dtype=dtype,
    )
    return transfer_types.create_transfers_by_term(
        rates_by_term,
        shells=shells,
    )


## } MODULE
