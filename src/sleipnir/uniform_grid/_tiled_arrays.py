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

## local
from sleipnir.uniform_grid import _subdomain_communicators

##
## === DATA TYPES
##


@dataclass(frozen=True)
class Tile:
    """Some planes and rows of a subdomain, and the whole of the third axis."""

    planes: slice
    rows: slice


@dataclass(frozen=True)
class GhostedSubdomain:
    """
    One subdomain of a real field, with the neighbouring planes that derivatives reach into.

    Fields
    ---
    - `farray_3d`:
        Shape is `(num_comps, num_planes, num_cells, num_cells)`; a scalar has one component.

    - `lower_ghosts`, `upper_ghosts`:
        The planes just below and just above the subdomain. Each holds as many as the widest derivative needs.
    """

    farray_3d: NDArray[Any]
    lower_ghosts: NDArray[Any]
    upper_ghosts: NDArray[Any]

    @property
    def num_ghosts(
        self,
    ) -> int:
        return self.lower_ghosts.shape[1]

    def extract_tile(
        self,
        tile: Tile,
    ) -> NDArray[Any]:
        """
        Return the tile in double precision, with `num_ghosts` neighbouring cells on each side of its planes and rows.
        """
        num_planes, num_rows = self.farray_3d.shape[1:3]
        first_plane = tile.planes.start - self.num_ghosts
        last_plane = tile.planes.stop + self.num_ghosts
        rows = numpy.arange(tile.rows.start - self.num_ghosts, tile.rows.stop + self.num_ghosts) % num_rows
        rows_are_contiguous = bool(rows[-1] - rows[0] == len(rows) - 1)
        if rows_are_contiguous:
            row_selection = slice(int(rows[0]), int(rows[-1]) + 1)
        else:
            row_selection = rows
        parts = [self.farray_3d[:, max(first_plane, 0):min(last_plane, num_planes)][:, :, row_selection]]
        if first_plane < 0:
            parts.insert(0, self.lower_ghosts[:, first_plane:][:, :, row_selection])
        if last_plane > num_planes:
            parts.append(self.upper_ghosts[:, :last_plane - num_planes][:, :, row_selection])
        if len(parts) == 1:
            tile_farray_3d = parts[0]
        else:
            tile_farray_3d = numpy.concatenate(parts, axis=1)
        return tile_farray_3d.astype(numpy.float64, copy=False)

    @classmethod
    def from_subdomain(
        cls,
        farray_3d: NDArray[Any],
        *,
        subdomain_communicator: _subdomain_communicators.SubdomainCommunicator,
        num_ghosts: int,
    ) -> "GhostedSubdomain":
        """Fetch the ghost planes from the neighbouring subdomains."""
        lower_ghosts, upper_ghosts = subdomain_communicator.exchange_ghost_planes(
            farray_3d,
            num_ghosts=num_ghosts,
        )
        return cls(
            farray_3d=farray_3d,
            lower_ghosts=lower_ghosts,
            upper_ghosts=upper_ghosts,
        )


##
## === TILES
##


def create_tiles(
    *,
    num_planes: int,
    num_rows: int,
    max_tile_width: int,
) -> list[Tile]:
    """Split a subdomain into tiles of at most `max_tile_width` planes and rows."""
    return [
        Tile(
            planes=slice(_plane, min(_plane + max_tile_width, num_planes)),
            rows=slice(_row, min(_row + max_tile_width, num_rows)),
        ) for _plane in range(0, num_planes, max_tile_width) for _row in range(0, num_rows, max_tile_width)
    ]


## } MODULE
