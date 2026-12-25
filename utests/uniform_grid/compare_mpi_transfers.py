## { SCRIPT

##
## === DEPENDENCIES
##

## third-party
import numpy

from mpi4py import MPI

## local
from sleipnir import shell_types
from sleipnir.uniform_grid import compute_mpi_transfers, compute_transfers, flow_slab_types
from utests.uniform_grid import example_flows

##
## === COMPARE WITH THE REFERENCE
##


def ensure_mpi_rates_match(
    *,
    num_cells: int,
    grad_order: int,
    num_threads: int,
    use_single_precision: bool,
) -> None:
    flow_fields_3d = example_flows.create_random_flow_fields(
        example_flows.create_domain(resolution=(num_cells, num_cells, num_cells)),
    )
    shells = shell_types.create_linear_shells(num_cells)
    expected_transfers = compute_transfers.compute_shell_transfers(
        flow_fields_3d,
        shells=shells,
        grad_order=grad_order,
    )
    own_planes = compute_mpi_transfers.get_own_planes(
        num_cells,
        mpi_communicator=MPI.COMM_WORLD,
    )
    assert flow_fields_3d.magnetic_vfield_3d is not None
    assert flow_fields_3d.pressure_sfield_3d is not None
    assert flow_fields_3d.acceleration_vfield_3d is not None
    transfers = compute_mpi_transfers.compute_shell_transfers(
        flow_slab_types.FlowSlab_3D(
            num_cells=num_cells,
            domain_length=1.0,
            density_sarray_3d=flow_fields_3d.density_sfield_3d.fdata.farray[own_planes],
            velocity_varray_3d=flow_fields_3d.velocity_vfield_3d.fdata.farray[:, own_planes],
            magnetic_varray_3d=flow_fields_3d.magnetic_vfield_3d.fdata.farray[:, own_planes],
            pressure_sarray_3d=flow_fields_3d.pressure_sfield_3d.fdata.farray[own_planes],
            acceleration_varray_3d=flow_fields_3d.acceleration_vfield_3d.fdata.farray[:, own_planes],
        ),
        mpi_communicator=MPI.COMM_WORLD,
        shells=shells,
        grad_order=grad_order,
        num_threads=num_threads,
        use_single_precision=use_single_precision,
    )
    if use_single_precision:
        tolerance = 1e-5
    else:
        tolerance = 1e-12
    assert set(transfers) == set(expected_transfers)
    for term, expected_transfer in expected_transfers.items():
        numpy.testing.assert_allclose(
            transfers[term].rates,
            expected_transfer.rates,
            rtol=0.0,
            atol=tolerance * numpy.max(numpy.abs(expected_transfer.rates)),
            err_msg=f"{term.name}: {num_cells} cells, order {grad_order}, {num_threads} threads.",
        )


##
## === PROGRAM MAIN
##


def main() -> None:
    for num_cells in (12, 13):
        for grad_order in (2, 6):
            for use_single_precision in (False, True):
                ensure_mpi_rates_match(
                    num_cells=num_cells,
                    grad_order=grad_order,
                    num_threads=grad_order // 2,
                    use_single_precision=use_single_precision,
                )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    main()

## } SCRIPT
