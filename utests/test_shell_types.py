## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import unittest

## third-party
import numpy

## local
from sleipnir import shell_types

##
## === TEST SUITE
##


class TestShells_Membership(unittest.TestCase):

    def setUp(
        self,
    ):
        self.shells = shell_types.Shells(shell_edges=numpy.array([0.0, 2.0, 4.0]))

    def test_shell_excludes_lower_edge_and_includes_upper_edge(
        self,
    ):
        shell_indices = self.shells.get_shell_indices(numpy.array([0.0, 1.0, 2.0, 2.1, 4.0, 4.1]))
        self.assertEqual(shell_indices.tolist(), [-1, 0, 0, 1, 1, 2])

    def test_counts_and_interior_edges(
        self,
    ):
        self.assertEqual(self.shells.num_shells, 2)
        self.assertEqual(self.shells.interior_edges.tolist(), [2.0])


class TestShells_Validation(unittest.TestCase):

    def test_rejects_bad_edges(
        self,
    ):
        for name, shell_edges in (
            ("one edge", [1.0]),
            ("decreasing", [2.0, 1.0]),
            ("repeated", [1.0, 1.0]),
            ("not finite", [1.0, numpy.inf]),
        ):
            with self.subTest(name=name), self.assertRaises(ValueError):
                shell_types.Shells(shell_edges=numpy.array(shell_edges))

    def test_edges_are_a_read_only_copy(
        self,
    ):
        shell_edges = numpy.array([1.0, 2.0])
        shells = shell_types.Shells(shell_edges=shell_edges)
        shell_edges[0] = 0.0
        self.assertEqual(shells.shell_edges[0], 1.0)
        with self.assertRaises(ValueError):
            shells.shell_edges[0] = 0.0


class TestCreateShells_Edges(unittest.TestCase):

    def test_log_shells_match_the_definition(
        self,
    ):
        shells = shell_types.create_log_shells(128)
        expected_edges = [0.0] + [2.0**(_index / 4.0 + 2.0) for _index in range(-1, 17)]
        numpy.testing.assert_allclose(shells.shell_edges, expected_edges)
        self.assertEqual(shells.shell_edges[-1], 64.0)

    def test_log_shells_end_at_half_the_cells(
        self,
    ):
        for num_cells in (8, 9, 96, 100, 256):
            with self.subTest(num_cells=num_cells):
                shells = shell_types.create_log_shells(num_cells)
                self.assertEqual(shells.shell_edges[-1], num_cells / 2)

    def test_linear_shells_are_centred_on_integers(
        self,
    ):
        shells = shell_types.create_linear_shells(8)
        self.assertEqual(shells.shell_edges.tolist(), [0.5, 1.5, 2.5, 3.5, 4.5])

    def test_rejects_too_few_cells(
        self,
    ):
        with self.assertRaises(ValueError):
            shell_types.create_log_shells(7)
        with self.assertRaises(ValueError):
            shell_types.create_linear_shells(1)


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
