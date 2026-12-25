## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import unittest

from unittest import mock

## third-party
import numpy

## local
from sleipnir import shell_types
from sleipnir.transfer_types import TransferTerm
from sleipnir.uniform_grid import compute_transfers
from sleipnir.uniform_grid._backends import scipy_subdomains
from utests.uniform_grid import example_flows

##
## === TEST SUITE
##


class TestScipyThreads_AgainstReference(unittest.TestCase):

    def _assert_backends_agree(
        self,
        *,
        num_cells: int,
        shells: shell_types.Shells,
        grad_order: int,
        num_threads: int,
    ) -> None:
        flow_fields_3d = example_flows.create_random_flow_fields(
            example_flows.create_domain(resolution=(num_cells, num_cells, num_cells)),
        )
        expected_transfers = compute_transfers.compute_shell_transfers(
            flow_fields_3d,
            shells=shells,
            grad_order=grad_order,
        )
        transfers = compute_transfers.compute_shell_transfers(
            flow_fields_3d,
            shells=shells,
            grad_order=grad_order,
            backend="scipy-threads",
            num_threads=num_threads,
        )
        self.assertEqual(set(transfers), set(TransferTerm))
        for term in TransferTerm:
            with self.subTest(
                    num_cells=num_cells,
                    grad_order=grad_order,
                    num_threads=num_threads,
                    term=term.name,
            ):
                expected_rates = expected_transfers[term].rates
                numpy.testing.assert_allclose(
                    transfers[term].rates,
                    expected_rates,
                    atol=1e-12 * numpy.max(numpy.abs(expected_rates)),
                )

    def test_rates_match_for_every_order(
        self,
    ):
        ## odd and even grids store the conjugate modes differently
        for num_cells in (12, 13):
            for grad_order in (2, 4, 6):
                self._assert_backends_agree(
                    num_cells=num_cells,
                    shells=shell_types.create_linear_shells(num_cells),
                    grad_order=grad_order,
                    num_threads=3,
                )

    def test_rates_match_when_tiles_split_the_grid(
        self,
    ):
        ## tiles narrower than the ghosts, an uneven last tile, and tiles that touch both edges
        for max_tile_width in (2, 5, 12):
            with mock.patch.object(scipy_subdomains, "_MAX_TILE_WIDTH", max_tile_width):
                self._assert_backends_agree(
                    num_cells=12,
                    shells=shell_types.create_linear_shells(12),
                    grad_order=6,
                    num_threads=1,
                )

    def test_rates_match_for_shells_with_the_mean_and_the_corners(
        self,
    ):
        ## the first shell holds only the mean, and the last holds modes beyond `num_cells / 2`
        self._assert_backends_agree(
            num_cells=12,
            shells=shell_types.Shells(shell_edges=numpy.array([-0.5, 0.0, 2.5, 5.9, 11.0])),
            grad_order=2,
            num_threads=2,
        )


class TestScipyThreads_Inputs(unittest.TestCase):

    def test_does_not_change_the_fields(
        self,
    ):
        flow_fields_3d = example_flows.create_random_flow_fields(example_flows.create_domain())
        velocity_varray_3d = flow_fields_3d.velocity_vfield_3d.fdata.farray
        original_varray_3d = velocity_varray_3d.copy()
        compute_transfers.compute_shell_transfers(
            flow_fields_3d,
            shells=shell_types.create_linear_shells(12),
            backend="scipy-threads",
        )
        numpy.testing.assert_array_equal(velocity_varray_3d, original_varray_3d)

    def test_rejects_threads_for_the_serial_backend(
        self,
    ):
        with self.assertRaises(ValueError):
            compute_transfers.compute_shell_transfers(
                example_flows.create_random_flow_fields(example_flows.create_domain()),
                shells=shell_types.create_linear_shells(12),
                num_threads=2,
            )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
