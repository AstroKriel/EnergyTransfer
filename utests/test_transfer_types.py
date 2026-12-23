## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import unittest

## third-party
import numpy

## local
from sleipnir import shell_types, transfer_types

##
## === TEST SUITE
##


class TestShellTransfers_Sums(unittest.TestCase):

    def setUp(
        self,
    ):
        self.shells = shell_types.Shells(shell_edges=numpy.array([0.0, 1.0, 2.0, 3.0]))
        self.rates = numpy.array([
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
            [7.0, 8.0, 9.0],
        ])

    def _create_shell_transfers(
        self,
        rates: numpy.ndarray,
    ) -> transfer_types.ShellTransfers:
        return transfer_types.ShellTransfers(
            term=transfer_types.TransferTerm.KINETIC_TO_KINETIC,
            shells=self.shells,
            rates=rates,
        )

    def test_net_rates_sum_over_sources(
        self,
    ):
        net_rates = self._create_shell_transfers(self.rates).compute_net_rates()
        self.assertEqual(net_rates.tolist(), [12.0, 15.0, 18.0])

    def test_cross_scale_fluxes_sum_from_below_to_above(
        self,
    ):
        fluxes = self._create_shell_transfers(self.rates).compute_cross_scale_fluxes()
        self.assertEqual(fluxes.tolist(), [2.0 + 3.0, 3.0 + 6.0])

    def test_rejects_bad_rates(
        self,
    ):
        with self.assertRaises(ValueError):
            self._create_shell_transfers(numpy.zeros((2, 3)))
        with self.assertRaises(ValueError):
            self._create_shell_transfers(
                numpy.full(
                    (3, 3),
                    numpy.nan,
                ),
            )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
