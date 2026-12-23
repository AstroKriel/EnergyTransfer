## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from dataclasses import dataclass
from typing import Any

## third-party
import numpy
from numpy.typing import NDArray

## personal (local)
from jormi.ww_validation import validate_arrays, validate_types

##
## === DATA TYPES
##


@dataclass(frozen=True)
class Shells:
    """
    Contiguous shells of wavenumber magnitude `|k|`, in integer mode numbers.

    Fields
    ---
    - `shell_edges`:
        Strictly increasing. Each shell excludes its lower edge and includes its upper edge, so every mode falls
        in at most one shell. A first edge of `0` leaves out the mean of the field; a negative one includes it.
    """

    shell_edges: NDArray[Any]

    def __post_init__(
        self,
    ) -> None:
        shell_edges = validate_arrays.as_1d_float64_array(
            array_like=self.shell_edges,
            param_name="<shell_edges>",
            check_finite=True,
        ).copy()
        if shell_edges.size < 2:
            raise ValueError(f"`<shell_edges>` must hold at least two values; got {shell_edges.size}.")
        validate_arrays.ensure_strictly_increasing_array(
            array=shell_edges,
            param_name="<shell_edges>",
        )
        ## `frozen` stops reassignment, but not edits to the array
        shell_edges.setflags(write=False)
        object.__setattr__(self, "shell_edges", shell_edges)

    @property
    def num_shells(
        self,
    ) -> int:
        return int(self.shell_edges.size - 1)

    @property
    def interior_edges(
        self,
    ) -> NDArray[Any]:
        """The edges that separate one shell from the next."""
        return self.shell_edges[1:-1]

    def get_shell_indices(
        self,
        k_magnitudes: NDArray[Any],
    ) -> NDArray[numpy.int64]:
        """Return the shell index of each magnitude; `-1` below the first shell and `num_shells` above the last."""
        return numpy.searchsorted(self.shell_edges, k_magnitudes, side="left") - 1


##
## === CONSTRUCTION
##


def _ensure_enough_cells(
    *,
    num_cells: int,
    min_num_cells: int,
) -> None:
    validate_types.ensure_finite_int(
        param=num_cells,
        param_name="<num_cells>",
        require_positive=True,
        allow_zero=False,
    )
    if num_cells < min_num_cells:
        raise ValueError(f"`<num_cells>` must be at least {min_num_cells}; got `{num_cells}`.")


def create_log_shells(
    num_cells: int,
) -> Shells:
    """
    Create the logarithmic shells of Grete et al. (2017), with edges at `0` and `2^(n/4 + 2)` for `n = -1, 0, 1, ...`.

    The last edge is `num_cells / 2`, so modes in the corners of the spectral cube are left out. When `num_cells`
    is not a power of two, this makes the last shell narrower than the others.
    """
    _ensure_enough_cells(
        num_cells=num_cells,
        min_num_cells=8,
    )
    k_max = num_cells / 2
    max_index = int(numpy.ceil(4.0 * numpy.log2(k_max / 4.0)))
    log_edges = 4.0 * 2.0**(numpy.arange(-1, max_index + 1) / 4.0)
    return Shells(
        shell_edges=numpy.concatenate([
            [0.0],
            log_edges[log_edges < k_max],
            [k_max],
        ]),
    )


def create_linear_shells(
    num_cells: int,
) -> Shells:
    """
    Create shells of unit width centred on `|k| = 1, 2, ...`, up to `num_cells / 2`.

    Modes in the corners of the spectral cube are left out.
    """
    _ensure_enough_cells(
        num_cells=num_cells,
        min_num_cells=2,
    )
    return Shells(
        shell_edges=0.5 + numpy.arange(num_cells // 2 + 1),
    )


## } MODULE
