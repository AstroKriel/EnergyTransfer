## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from dataclasses import dataclass
from enum import Enum
from typing import Any

## third-party
import numpy
from numpy.typing import NDArray

## local
from sleipnir import shell_types

## personal (local)
from jormi.ww_validation import validate_arrays

##
## === DATA TYPES
##


class TransferTerm(str, Enum):
    """
    The terms that exchange energy between shells; each value is the label of the term in Grete et al. (2023).

    `<SOURCE>_TO_<SINK>` names the energy budget that the source shell and the sink shell belong to.
    """

    KINETIC_TO_KINETIC = "UU"
    MAGNETIC_TO_MAGNETIC = "BB"
    MAGNETIC_TO_KINETIC_BY_TENSION = "BUT"
    KINETIC_TO_MAGNETIC_BY_TENSION = "UBT"
    MAGNETIC_TO_KINETIC_BY_PRESSURE = "BUP"
    KINETIC_TO_MAGNETIC_BY_PRESSURE = "UBP"
    INTERNAL_TO_KINETIC = "PU"
    FORCING_TO_KINETIC = "FU"
    VISCOUS_DISSIPATION = "nuU"
    RESISTIVE_DISSIPATION = "etaB"

    @property
    def has_magnetic_sink(
        self,
    ) -> bool:
        """`True` iff the energy arrives in the magnetic budget, not the kinetic one."""
        return self in (
            TransferTerm.MAGNETIC_TO_MAGNETIC,
            TransferTerm.KINETIC_TO_MAGNETIC_BY_TENSION,
            TransferTerm.KINETIC_TO_MAGNETIC_BY_PRESSURE,
            TransferTerm.RESISTIVE_DISSIPATION,
        )


@dataclass(frozen=True)
class ShellTransfers:
    """
    Energy transfer rates of one term, from every source shell into every sink shell.

    Fields
    ---
    - `rates`:
        `rates[q, k]` is the rate at which the energy density of sink shell `k` grows because of source shell `q`,
        averaged over the volume. Shape is `(num_shells, num_shells)`.
    """

    term: TransferTerm
    shells: shell_types.Shells
    rates: NDArray[Any]

    def __post_init__(
        self,
    ) -> None:
        validate_arrays.ensure_shape(
            array=self.rates,
            expected_shape=(self.shells.num_shells, self.shells.num_shells),
            param_name="<rates>",
        )
        validate_arrays.ensure_finite_array(
            array=self.rates,
            param_name="<rates>",
        )

    def compute_net_rates(
        self,
    ) -> NDArray[Any]:
        """Compute the rate at which each sink shell gains energy, summed over every source shell."""
        return numpy.sum(self.rates, axis=0)

    def compute_cross_scale_fluxes(
        self,
    ) -> NDArray[Any]:
        """
        Compute the rate at which energy moves from all shells below each interior edge to all shells above it.

        The values line up with `shells.interior_edges`.
        """
        return numpy.array(
            [
                float(numpy.sum(self.rates[:_edge_index, _edge_index:]))
                for _edge_index in range(1, self.shells.num_shells)
            ],
        )


##
## === CONSTRUCTION
##


def create_transfers_by_term(
    rates_by_term: dict[TransferTerm, NDArray[Any]],
    *,
    shells: shell_types.Shells,
) -> dict[TransferTerm, ShellTransfers]:
    """Attach the term and the shells to each array of rates."""
    return {
        _term: ShellTransfers(
            term=_term,
            shells=shells,
            rates=_rates,
        )
        for _term, _rates in rates_by_term.items()
    }


## } MODULE
