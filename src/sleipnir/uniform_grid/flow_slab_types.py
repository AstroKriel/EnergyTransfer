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
from sleipnir import transfer_types
from sleipnir.uniform_grid import flow_field_types

## personal (local)
from jormi.ww_validation import validate_arrays, validate_types

##
## === DATA TYPES
##


@dataclass(frozen=True)
class FlowSlab_3D:
    """
    The part of one snapshot that one process holds, on a cubic and periodic 3D uniform grid.

    Slabs are split along the first axis; `compute_mpi_transfers.get_own_planes` gives the planes of each process.
    The fields mean the same as in `FlowFields_3D`.

    Fields
    ---
    - `num_cells`:
        Number of cells along each side of the whole grid.

    - `domain_length`:
        Length of each side of the whole grid.

    - `density_sarray_3d`, `pressure_sarray_3d`:
        Shape is `(num_planes, num_cells, num_cells)`.

    - `velocity_varray_3d`, `magnetic_varray_3d`, `acceleration_varray_3d`:
        Shape is `(3, num_planes, num_cells, num_cells)`.
    """

    num_cells: int
    domain_length: float
    density_sarray_3d: NDArray[Any]
    velocity_varray_3d: NDArray[Any]
    magnetic_varray_3d: NDArray[Any] | None = None
    pressure_sarray_3d: NDArray[Any] | None = None
    acceleration_varray_3d: NDArray[Any] | None = None

    def __post_init__(
        self,
    ) -> None:
        validate_types.ensure_finite_int(
            param=self.num_cells,
            param_name="<num_cells>",
            require_positive=True,
            allow_zero=False,
        )
        validate_types.ensure_finite_float(
            param=self.domain_length,
            param_name="<domain_length>",
            allow_none=False,
            require_positive=True,
        )
        self._ensure_shapes()
        self._ensure_positive_density()

    def _ensure_shapes(
        self,
    ) -> None:
        validate_arrays.ensure_dims(
            array=self.density_sarray_3d,
            param_name="<density_sarray_3d>",
            num_dims=3,
        )
        sarray_shape = (self.num_planes, self.num_cells, self.num_cells)
        for param_name, farray_3d, expected_shape in (
            ("<density_sarray_3d>", self.density_sarray_3d, sarray_shape),
            ("<velocity_varray_3d>", self.velocity_varray_3d, (3, *sarray_shape)),
            ("<magnetic_varray_3d>", self.magnetic_varray_3d, (3, *sarray_shape)),
            ("<pressure_sarray_3d>", self.pressure_sarray_3d, sarray_shape),
            ("<acceleration_varray_3d>", self.acceleration_varray_3d, (3, *sarray_shape)),
        ):
            if farray_3d is not None:
                validate_arrays.ensure_shape(
                    array=farray_3d,
                    expected_shape=expected_shape,
                    param_name=param_name,
                )

    def _ensure_positive_density(
        self,
    ) -> None:
        min_density = float(numpy.min(self.density_sarray_3d))
        ## written so that NaN fails too
        if not (min_density > 0.0):
            raise ValueError(
                f"`<density_sarray_3d>` must be positive everywhere; got a minimum of `{min_density}`.",
            )

    @property
    def num_planes(
        self,
    ) -> int:
        return self.density_sarray_3d.shape[0]

    def get_available_terms(
        self,
    ) -> list[transfer_types.TransferTerm]:
        """Return every term that can be computed from the fields that are present."""
        return flow_field_types.get_available_terms(
            has_magnetic_field=self.magnetic_varray_3d is not None,
            has_pressure=self.pressure_sarray_3d is not None,
            has_acceleration=self.acceleration_varray_3d is not None,
        )


## } MODULE
