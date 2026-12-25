## { MODULE

##
## === DEPENDENCIES
##

## stdlib
from dataclasses import dataclass

## third-party
import numpy

## local
from sleipnir import transfer_types

## personal (local)
from jormi.ww_fields.uniform_grid.fields_3d import domain_models, field_models

##
## === TERMS THAT THE FIELDS ALLOW
##


def get_available_terms(
    *,
    has_magnetic_field: bool,
    has_pressure: bool,
    has_acceleration: bool,
) -> list[transfer_types.TransferTerm]:
    """Return every term that can be computed from a density, a velocity, and the fields that are present."""
    terms = [
        transfer_types.TransferTerm.KINETIC_TO_KINETIC,
        transfer_types.TransferTerm.VISCOUS_DISSIPATION,
    ]
    if has_magnetic_field:
        terms += [
            transfer_types.TransferTerm.MAGNETIC_TO_MAGNETIC,
            transfer_types.TransferTerm.MAGNETIC_TO_KINETIC_BY_TENSION,
            transfer_types.TransferTerm.KINETIC_TO_MAGNETIC_BY_TENSION,
            transfer_types.TransferTerm.MAGNETIC_TO_KINETIC_BY_PRESSURE,
            transfer_types.TransferTerm.KINETIC_TO_MAGNETIC_BY_PRESSURE,
            transfer_types.TransferTerm.RESISTIVE_DISSIPATION,
        ]
    if has_pressure:
        terms.append(transfer_types.TransferTerm.INTERNAL_TO_KINETIC)
    if has_acceleration:
        terms.append(transfer_types.TransferTerm.FORCING_TO_KINETIC)
    return terms


##
## === DATA TYPES
##


@dataclass(frozen=True)
class FlowFields_3D:
    """
    The fields of one snapshot, on a cubic and periodic 3D uniform grid, or on a `Subdomain_3D` of one.

    Fields
    ---
    - `density_sfield_3d`:
        Positive everywhere.

    - `magnetic_vfield_3d`:
        In units where the magnetic energy density is `b^2 / 2`; `None` for a hydrodynamic flow.

    - `pressure_sfield_3d`:
        Thermal pressure; only needed for `INTERNAL_TO_KINETIC`.

    - `acceleration_vfield_3d`:
        Acceleration by the external forcing; only needed for `FORCING_TO_KINETIC`.
    """

    density_sfield_3d: field_models.ScalarField_3D
    velocity_vfield_3d: field_models.VectorField_3D
    magnetic_vfield_3d: field_models.VectorField_3D | None = None
    pressure_sfield_3d: field_models.ScalarField_3D | None = None
    acceleration_vfield_3d: field_models.VectorField_3D | None = None

    def __post_init__(
        self,
    ) -> None:
        self._ensure_positive_density()
        self._ensure_field_types()
        self._ensure_same_domains()
        self._ensure_cubic_periodic_domain()

    def _ensure_positive_density(
        self,
    ) -> None:
        density_sarray_3d = field_models.extract_3d_sarray(
            self.density_sfield_3d,
            param_name="<density_sfield_3d>",
        )
        min_density = float(numpy.min(density_sarray_3d))
        ## written so that NaN fails too
        if not (min_density > 0.0):
            raise ValueError(
                f"`<density_sfield_3d>` must be positive everywhere; got a minimum of `{min_density}`.",
            )

    def _ensure_field_types(
        self,
    ) -> None:
        field_models.ensure_3d_vfield(
            vfield_3d=self.velocity_vfield_3d,
            param_name="<velocity_vfield_3d>",
        )
        if self.magnetic_vfield_3d is not None:
            field_models.ensure_3d_vfield(
                vfield_3d=self.magnetic_vfield_3d,
                param_name="<magnetic_vfield_3d>",
            )
        if self.pressure_sfield_3d is not None:
            field_models.ensure_3d_sfield(
                sfield_3d=self.pressure_sfield_3d,
                param_name="<pressure_sfield_3d>",
            )
        if self.acceleration_vfield_3d is not None:
            field_models.ensure_3d_vfield(
                vfield_3d=self.acceleration_vfield_3d,
                param_name="<acceleration_vfield_3d>",
            )

    def _ensure_same_domains(
        self,
    ) -> None:
        other_fields = {
            "<velocity_vfield_3d>": self.velocity_vfield_3d,
            "<magnetic_vfield_3d>": self.magnetic_vfield_3d,
            "<pressure_sfield_3d>": self.pressure_sfield_3d,
            "<acceleration_vfield_3d>": self.acceleration_vfield_3d,
        }
        for field_name, field_3d in other_fields.items():
            if field_3d is not None:
                field_models.ensure_same_3d_field_domains(
                    field_3d_a=self.density_sfield_3d,
                    field_3d_b=field_3d,
                    field_name_a="<density_sfield_3d>",
                    field_name_b=field_name,
                )

    def _ensure_cubic_periodic_domain(
        self,
    ) -> None:
        domain_models.ensure_3d_periodic_uniform_grid_domain(
            self.full_domain,
            param_name="<density_sfield_3d.domain>",
        )
        has_equal_resolution = len(set(self.full_domain.resolution)) == 1
        has_equal_lengths = numpy.allclose(
            self.full_domain.domain_lengths,
            self.full_domain.domain_lengths[0],
        )
        if not (has_equal_resolution and has_equal_lengths):
            raise ValueError(
                "`<density_sfield_3d.domain>` must be cubic;"
                f" got resolution={self.full_domain.resolution} and domain_lengths={self.full_domain.domain_lengths}.",
            )

    @property
    def domain(
        self,
    ) -> domain_models.UniformGridDomain_3D:
        return self.density_sfield_3d.domain

    @property
    def full_domain(
        self,
    ) -> domain_models.UniformGridDomain_3D:
        """The whole grid, which is `domain` itself unless that is a subdomain."""
        if isinstance(self.domain, domain_models.Subdomain_3D):
            return self.domain.full_domain
        return self.domain

    def get_available_terms(
        self,
    ) -> list[transfer_types.TransferTerm]:
        """Return every term that can be computed from the fields that are present."""
        return get_available_terms(
            has_magnetic_field=self.magnetic_vfield_3d is not None,
            has_pressure=self.pressure_sfield_3d is not None,
            has_acceleration=self.acceleration_vfield_3d is not None,
        )


## } MODULE
