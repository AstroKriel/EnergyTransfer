## { MODULE

##
## === DEPENDENCIES
##

## stdlib
import os

from collections.abc import Callable, Iterable
from concurrent import futures
from types import TracebackType
from typing import TypeVar

## personal (local)
from heimdall import validate_types

##
## === TYPE ALIASES
##

_Item = TypeVar("_Item")
_Result = TypeVar("_Result")

##
## === THREADS
##


def resolve_num_threads(
    num_threads: int | None,
) -> int:
    """Return `num_threads`, or the number of cores this process may use when it is `None`."""
    if num_threads is None:
        if hasattr(os, "sched_getaffinity"):
            ## a scheduler may give the job fewer cores than the node has
            return len(os.sched_getaffinity(0))
        else:
            return os.cpu_count() or 1
    validate_types.ensure_finite_int(
        param=num_threads,
        param_name="<num_threads>",
        require_positive=True,
        allow_zero=False,
    )
    return num_threads


class ThreadTeam:
    """Threads that share the arrays of one process; `numpy` and `scipy` release the interpreter lock on them."""

    def __init__(
        self,
        num_threads: int,
    ) -> None:
        self.num_threads = num_threads
        self._executor = futures.ThreadPoolExecutor(max_workers=num_threads)

    def __enter__(
        self,
    ) -> "ThreadTeam":
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self._executor.shutdown(cancel_futures=True)

    def run(
        self,
        task_fn: Callable[[_Item], _Result],
        *,
        items: Iterable[_Item],
    ) -> list[_Result]:
        """Call `task_fn` on every item; return the results in the order of the items."""
        if self.num_threads == 1:
            return [task_fn(_item) for _item in items]
        else:
            return list(
                self._executor.map(
                    task_fn,
                    items,
                ),
            )

    def split_range(
        self,
        num_items: int,
    ) -> list[slice]:
        """Split `range(num_items)` into a few slices per thread, so that uneven slices still balance."""
        num_slices = max(1, min(num_items, 4 * self.num_threads))
        return [
            slice(
                _index * num_items // num_slices,
                (_index + 1) * num_items // num_slices,
            ) for _index in range(num_slices)
        ]


## } MODULE
