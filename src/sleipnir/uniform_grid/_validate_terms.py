## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from collections.abc import Sequence

## local
from sleipnir import transfer_types

## personal (local)
from jormi.ww_validation import validate_types

##
## === VALIDATION
##


def as_available_terms(
    terms: Sequence[transfer_types.TransferTerm] | None,
    *,
    available_terms: list[transfer_types.TransferTerm],
) -> list[transfer_types.TransferTerm]:
    """Return the terms as a list; `None` gives every available term, and a term that is not available raises."""
    if terms is None:
        return available_terms
    if len(terms) == 0:
        raise ValueError("`<terms>` must hold at least one term.")
    for term in terms:
        validate_types.ensure_type(
            param=term,
            param_name="<terms>",
            valid_types=transfer_types.TransferTerm,
        )
        if term not in available_terms:
            raise ValueError(f"`<terms>` includes `{term.name}`, but the flow lacks a field that it needs.")
    return list(terms)


## } MODULE
