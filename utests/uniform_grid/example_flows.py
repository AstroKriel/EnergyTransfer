## { MODULE

##
## === DEPENDENCIES
##

## third-party
import numpy

## local
from sleipnir.uniform_grid import flow_field_types

## personal (local)
from jormi.ww_fields.uniform_grid.fields_3d import domain_models, field_models
from jormi.ww_types import bounds_types

##
## === EXAMPLE FLOWS
##


def create_domain(
    *,
    resolution: tuple[int, int, int] = (12, 12, 12),
    domain_lengths: tuple[float, float, float] = (1.0, 1.0, 1.0),
    periodicity: tuple[bool, bool, bool] = (True, True, True),
) -> domain_models.UniformGridDomain_3D:
    bounds_0, bounds_1, bounds_2 = (
        bounds_types.StrictlyIncreasingBounds(
            lower=0.0,
            upper=_domain_length,
        ) for _domain_length in domain_lengths
    )
    return domain_models.UniformGridDomain_3D(
        periodicity=periodicity,
        resolution=resolution,
        domain_bounds=(bounds_0, bounds_1, bounds_2),
    )


def create_sfield(
    *,
    sarray_3d: numpy.ndarray,
    domain: domain_models.UniformGridDomain_3D,
) -> field_models.ScalarField_3D:
    return field_models.ScalarField_3D.from_3d_sarray(
        sarray_3d=sarray_3d,
        uniform_grid_domain_3d=domain,
        field_name="q",
        latex_label="q",
    )


def create_vfield(
    *,
    varray_3d: numpy.ndarray,
    domain: domain_models.UniformGridDomain_3D,
) -> field_models.VectorField_3D:
    return field_models.VectorField_3D.from_3d_varray(
        varray_3d=varray_3d,
        uniform_grid_domain_3d=domain,
        field_name="q",
        latex_label="q",
    )


def create_random_flow_fields(
    domain: domain_models.UniformGridDomain_3D,
) -> flow_field_types.FlowFields_3D:
    """Create fields of white noise, which the exact identities must survive too."""
    random_generator = numpy.random.default_rng(1)
    vector_shape = (3, *domain.resolution)
    return flow_field_types.FlowFields_3D(
        density_sfield_3d=create_sfield(
            sarray_3d=random_generator.uniform(0.5, 2.0, size=domain.resolution),
            domain=domain,
        ),
        velocity_vfield_3d=create_vfield(
            varray_3d=random_generator.normal(size=vector_shape),
            domain=domain,
        ),
        magnetic_vfield_3d=create_vfield(
            varray_3d=random_generator.normal(size=vector_shape),
            domain=domain,
        ),
        pressure_sfield_3d=create_sfield(
            sarray_3d=random_generator.uniform(0.5, 2.0, size=domain.resolution),
            domain=domain,
        ),
        acceleration_vfield_3d=create_vfield(
            varray_3d=random_generator.normal(size=vector_shape),
            domain=domain,
        ),
    )


def cut_flow_fields(
    flow_fields_3d: flow_field_types.FlowFields_3D,
    *,
    subdomain_3d: domain_models.Subdomain_3D,
) -> flow_field_types.FlowFields_3D:
    """Keep only the cells of `subdomain_3d`; every field must be present."""
    assert flow_fields_3d.magnetic_vfield_3d is not None
    assert flow_fields_3d.pressure_sfield_3d is not None
    assert flow_fields_3d.acceleration_vfield_3d is not None
    cell_range = subdomain_3d.cell_range
    return flow_field_types.FlowFields_3D(
        density_sfield_3d=create_sfield(
            sarray_3d=flow_fields_3d.density_sfield_3d.fdata.farray[cell_range],
            domain=subdomain_3d,
        ),
        velocity_vfield_3d=create_vfield(
            varray_3d=flow_fields_3d.velocity_vfield_3d.fdata.farray[:, *cell_range],
            domain=subdomain_3d,
        ),
        magnetic_vfield_3d=create_vfield(
            varray_3d=flow_fields_3d.magnetic_vfield_3d.fdata.farray[:, *cell_range],
            domain=subdomain_3d,
        ),
        pressure_sfield_3d=create_sfield(
            sarray_3d=flow_fields_3d.pressure_sfield_3d.fdata.farray[cell_range],
            domain=subdomain_3d,
        ),
        acceleration_vfield_3d=create_vfield(
            varray_3d=flow_fields_3d.acceleration_vfield_3d.fdata.farray[:, *cell_range],
            domain=subdomain_3d,
        ),
    )


## } MODULE
