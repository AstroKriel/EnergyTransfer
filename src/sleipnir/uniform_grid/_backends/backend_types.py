## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from enum import Enum

##
## === DATA TYPES
##


class Backends(str, Enum):
    """Ways to compute the transfers on one machine, each named `<what runs the transforms>-<how work is spread>`."""

    NUMPY_SERIAL = "numpy-serial"
    SCIPY_THREADS = "scipy-threads"


##
## === RESOLVE BACKENDS
##


def resolve_backend(
    backend: str | Backends,
) -> Backends:
    """Resolve `backend` (a `Backends` member or its value) to a `Backends` member."""
    valid_values = [_backend.value for _backend in Backends]
    if backend not in valid_values:
        raise ValueError(f"`<backend>` must be one of {valid_values}; got `{backend}`.")
    return Backends(backend)


## } MODULE
