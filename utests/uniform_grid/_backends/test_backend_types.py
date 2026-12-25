## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import unittest

## local
from sleipnir.uniform_grid._backends import backend_types

##
## === TEST SUITE
##


class TestResolveBackend(unittest.TestCase):

    def test_accepts_members_and_values(
        self,
    ):
        for backend in backend_types.Backends:
            self.assertIs(backend_types.resolve_backend(backend), backend)
            self.assertIs(backend_types.resolve_backend(backend.value), backend)

    def test_rejects_unknown_values(
        self,
    ):
        for unknown_value in ("numpy", "scipy", "mpi", ""):
            with self.subTest(value=unknown_value), self.assertRaises(ValueError):
                backend_types.resolve_backend(unknown_value)


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
