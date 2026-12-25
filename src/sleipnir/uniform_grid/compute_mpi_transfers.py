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
from sleipnir.uniform_grid import _slab_communicators, _validate_terms, flow_slab_types
from sleipnir.uniform_grid._backends import scipy_slabs

##
## === VALIDATION
##


def _ensure_slab_fits_rank(
    *,
    flow_slab_3d: flow_slab_types.FlowSlab_3D,
    slab_communicator: _slab_communicators.SlabCommunicator,
    grad_order: int,
) -> None:
    own_planes = _slab_communicators.get_slab_slice(
        flow_slab_3d.num_cells,
        num_ranks=slab_communicator.num_ranks,
        rank_index=slab_communicator.rank_index,
    )
    expected_num_planes = own_planes.stop - own_planes.start
    if flow_slab_3d.num_planes != expected_num_planes:
        raise ValueError(
            f"`<flow_slab_3d>` must hold {expected_num_planes} planes on rank {slab_communicator.rank_index};"
            f" got {flow_slab_3d.num_planes}.",
        )
    if expected_num_planes < grad_order // 2:
        raise ValueError(
            f"every rank must hold at least {grad_order // 2} planes for `<grad_order>` {grad_order};"
            f" got {expected_num_planes} on rank {slab_communicator.rank_index}.",
        )


##
## === PUBLIC FUNCTIONS
##


def get_own_planes(
    num_cells: int,
    *,
    mpi_communicator: Any,
) -> slice:
    """Return which planes along the first axis of the grid this process must load."""
    return _slab_communicators.get_slab_slice(
        num_cells,
        num_ranks=int(mpi_communicator.Get_size()),
        rank_index=int(mpi_communicator.Get_rank()),
    )


def compute_shell_transfers(
    flow_slab_3d: flow_slab_types.FlowSlab_3D,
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

    Every process calls this with its own slab and otherwise equal arguments, and every process returns all of the
    rates.

    Parameters
    ---
    - `mpi_communicator`:
        An `mpi4py` communicator, such as `MPI.COMM_WORLD`.

    - `num_threads`:
        Threads of each process. Fewer processes with more threads each hold fewer ghost planes.

    - `use_single_precision`:
        Store and transform the fields in single precision, which halves the memory.
    """
    slab_communicator = _slab_communicators.MpiProcesses(mpi_communicator)
    _ensure_slab_fits_rank(
        flow_slab_3d=flow_slab_3d,
        slab_communicator=slab_communicator,
        grad_order=grad_order,
    )
    if use_single_precision:
        dtype = numpy.float32
    else:
        dtype = numpy.float64
    rates_by_term = scipy_slabs.compute_rates(
        flow_slab_3d,
        slab_communicator=slab_communicator,
        num_threads=num_threads,
        shells=shells,
        terms=_validate_terms.as_available_terms(
            terms,
            available_terms=flow_slab_3d.get_available_terms(),
        ),
        grad_order=grad_order,
        dtype=dtype,
    )
    return transfer_types.create_transfers_by_term(
        rates_by_term,
        shells=shells,
    )


## } MODULE
