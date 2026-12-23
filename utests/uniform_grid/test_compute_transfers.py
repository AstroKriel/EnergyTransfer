## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import unittest

## third-party
import numpy

## local
from sleipnir import shell_types
from sleipnir.transfer_types import TransferTerm
from sleipnir.uniform_grid import compute_transfers, flow_field_types

## personal (local)
from jormi.ww_fields.uniform_grid.fields_3d import domain_models, field_models
from jormi.ww_types import bounds_types

##
## === HELPER FUNCTIONS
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


##
## === TEST SUITE
##


class TestShellTransfers_Identities(unittest.TestCase):

    def test_tension_and_pressure_pairs_are_antisymmetric(
        self,
    ):
        """What one budget gains from a shell of the other, the other loses, to rounding error at any order."""
        for num_cells in (12, 13):
            flow_fields_3d = create_random_flow_fields(
                create_domain(resolution=(num_cells, num_cells, num_cells)),
            )
            for grad_order in (2, 4, 6):
                transfers = compute_transfers.compute_shell_transfers(
                    flow_fields_3d,
                    shells=shell_types.create_linear_shells(num_cells),
                    grad_order=grad_order,
                )
                for to_kinetic, to_magnetic in (
                    (
                        TransferTerm.MAGNETIC_TO_KINETIC_BY_TENSION,
                        TransferTerm.KINETIC_TO_MAGNETIC_BY_TENSION,
                    ),
                    (
                        TransferTerm.MAGNETIC_TO_KINETIC_BY_PRESSURE,
                        TransferTerm.KINETIC_TO_MAGNETIC_BY_PRESSURE,
                    ),
                ):
                    with self.subTest(
                            num_cells=num_cells,
                            grad_order=grad_order,
                            term=to_kinetic.name,
                    ):
                        rates = transfers[to_kinetic].rates
                        self.assertGreater(numpy.max(numpy.abs(rates)), 0.0)
                        numpy.testing.assert_allclose(
                            transfers[to_magnetic].rates,
                            -rates.T,
                            atol=1e-12 * numpy.max(numpy.abs(rates)),
                        )

    def test_splitting_shells_does_not_change_their_sum(
        self,
    ):
        flow_fields_3d = create_random_flow_fields(create_domain())
        coarse_transfers = compute_transfers.compute_shell_transfers(
            flow_fields_3d,
            shells=shell_types.Shells(shell_edges=numpy.array([0.0, 3.0, 6.0])),
        )
        fine_transfers = compute_transfers.compute_shell_transfers(
            flow_fields_3d,
            shells=shell_types.Shells(shell_edges=numpy.array([0.0, 1.5, 3.0, 4.5, 6.0])),
        )
        self.assertEqual(set(coarse_transfers), set(TransferTerm))
        for term in TransferTerm:
            with self.subTest(term=term.name):
                summed_rates = fine_transfers[term].rates.reshape(2, 2, 2, 2).sum(axis=(1, 3))
                coarse_rates = coarse_transfers[term].rates
                numpy.testing.assert_allclose(
                    summed_rates,
                    coarse_rates,
                    atol=1e-12 * numpy.max(numpy.abs(coarse_rates)),
                )


class TestShellTransfers_ExactSolutions(unittest.TestCase):

    def setUp(
        self,
    ):
        self.num_cells = 16
        self.domain_length = 2.0
        self.domain = create_domain(
            resolution=(self.num_cells, self.num_cells, self.num_cells),
            domain_lengths=(self.domain_length, self.domain_length, self.domain_length),
        )
        self.shells = shell_types.create_linear_shells(self.num_cells)
        ## transverse and longitudinal waves with mode number 3 and unit amplitude, at a density of 4
        self.wavenumber = 2.0 * numpy.pi * 3.0 / self.domain_length
        self.shell_index = 2
        self.density = 4.0
        self.wave_sarray_3d = numpy.broadcast_to(
            numpy.sin(self.wavenumber * self.domain.cell_centers[0])[:, None, None],
            self.domain.resolution,
        )

    def _create_wave_vfield(
        self,
        comp_index: int,
    ) -> field_models.VectorField_3D:
        varray_3d = numpy.zeros((3, *self.domain.resolution))
        varray_3d[comp_index] = self.wave_sarray_3d
        return create_vfield(
            varray_3d=varray_3d,
            domain=self.domain,
        )

    def _assert_only_wave_shell_has_rate(
        self,
        *,
        rates: numpy.ndarray,
        expected_rate: float,
    ) -> None:
        expected_rates = numpy.zeros((self.shells.num_shells, self.shells.num_shells))
        expected_rates[self.shell_index, self.shell_index] = expected_rate
        numpy.testing.assert_allclose(rates, expected_rates, atol=1e-10)

    def test_dissipation_and_forcing_of_one_wave(
        self,
    ):
        for name, comp_index, viscous_factor in (
            ("transverse", 1, 1.0),
            ("longitudinal", 0, 4.0 / 3.0),
        ):
            with self.subTest(name=name):
                wave_vfield_3d = self._create_wave_vfield(comp_index)
                transfers = compute_transfers.compute_shell_transfers(
                    flow_field_types.FlowFields_3D(
                        density_sfield_3d=create_sfield(
                            sarray_3d=numpy.full(self.domain.resolution, self.density),
                            domain=self.domain,
                        ),
                        velocity_vfield_3d=wave_vfield_3d,
                        magnetic_vfield_3d=wave_vfield_3d,
                        acceleration_vfield_3d=wave_vfield_3d,
                    ),
                    shells=self.shells,
                    terms=[
                        TransferTerm.VISCOUS_DISSIPATION,
                        TransferTerm.RESISTIVE_DISSIPATION,
                        TransferTerm.FORCING_TO_KINETIC,
                    ],
                )
                ## the average of sin^2 is 1/2
                self._assert_only_wave_shell_has_rate(
                    rates=transfers[TransferTerm.VISCOUS_DISSIPATION].rates,
                    expected_rate=-0.5 * viscous_factor * self.density * self.wavenumber**2,
                )
                self._assert_only_wave_shell_has_rate(
                    rates=transfers[TransferTerm.RESISTIVE_DISSIPATION].rates,
                    expected_rate=-0.5 * self.wavenumber**2,
                )
                self._assert_only_wave_shell_has_rate(
                    rates=transfers[TransferTerm.FORCING_TO_KINETIC].rates,
                    expected_rate=0.5 * self.density,
                )

    def test_uniform_flow_moves_no_energy_between_shells(
        self,
    ):
        varray_3d = numpy.zeros((3, *self.domain.resolution))
        varray_3d[0] = 5.0
        varray_3d[1] = self.wave_sarray_3d
        transfers = compute_transfers.compute_shell_transfers(
            flow_field_types.FlowFields_3D(
                density_sfield_3d=create_sfield(
                    sarray_3d=numpy.full(self.domain.resolution, self.density),
                    domain=self.domain,
                ),
                velocity_vfield_3d=create_vfield(
                    varray_3d=varray_3d,
                    domain=self.domain,
                ),
            ),
            shells=self.shells,
            terms=[TransferTerm.KINETIC_TO_KINETIC],
        )
        self._assert_only_wave_shell_has_rate(
            rates=transfers[TransferTerm.KINETIC_TO_KINETIC].rates,
            expected_rate=0.0,
        )


class TestComputeShellTransfers_Terms(unittest.TestCase):

    def test_hydrodynamic_flow_gives_only_kinetic_terms(
        self,
    ):
        flow_fields_3d = create_random_flow_fields(create_domain())
        transfers = compute_transfers.compute_shell_transfers(
            flow_field_types.FlowFields_3D(
                density_sfield_3d=flow_fields_3d.density_sfield_3d,
                velocity_vfield_3d=flow_fields_3d.velocity_vfield_3d,
            ),
            shells=shell_types.create_linear_shells(12),
        )
        self.assertEqual(
            set(transfers),
            {TransferTerm.KINETIC_TO_KINETIC, TransferTerm.VISCOUS_DISSIPATION},
        )

    def test_rejects_terms_without_their_field(
        self,
    ):
        flow_fields_3d = create_random_flow_fields(create_domain())
        hydro_flow_fields_3d = flow_field_types.FlowFields_3D(
            density_sfield_3d=flow_fields_3d.density_sfield_3d,
            velocity_vfield_3d=flow_fields_3d.velocity_vfield_3d,
        )
        for terms in (
            [TransferTerm.MAGNETIC_TO_MAGNETIC],
            [TransferTerm.INTERNAL_TO_KINETIC],
            [TransferTerm.FORCING_TO_KINETIC],
            [],
        ):
            with self.subTest(terms=terms), self.assertRaises(ValueError):
                compute_transfers.compute_shell_transfers(
                    hydro_flow_fields_3d,
                    shells=shell_types.create_linear_shells(12),
                    terms=terms,
                )


class TestFlowFields_Validation(unittest.TestCase):

    def test_rejects_unsupported_domains(
        self,
    ):
        for name, domain in (
            ("unequal resolution", create_domain(resolution=(12, 12, 8))),
            ("unequal lengths", create_domain(domain_lengths=(1.0, 1.0, 2.0))),
            ("not periodic", create_domain(periodicity=(True, True, False))),
        ):
            with self.subTest(name=name), self.assertRaises(ValueError):
                create_random_flow_fields(domain)

    def test_rejects_density_that_is_not_positive(
        self,
    ):
        domain = create_domain()
        velocity_vfield_3d = create_vfield(
            varray_3d=numpy.zeros((3, *domain.resolution)),
            domain=domain,
        )
        with self.assertRaises(ValueError):
            flow_field_types.FlowFields_3D(
                density_sfield_3d=create_sfield(
                    sarray_3d=numpy.zeros(domain.resolution),
                    domain=domain,
                ),
                velocity_vfield_3d=velocity_vfield_3d,
            )

    def test_rejects_fields_on_different_domains(
        self,
    ):
        domain = create_domain()
        other_domain = create_domain(resolution=(8, 8, 8))
        with self.assertRaises(ValueError):
            flow_field_types.FlowFields_3D(
                density_sfield_3d=create_sfield(
                    sarray_3d=numpy.ones(domain.resolution),
                    domain=domain,
                ),
                velocity_vfield_3d=create_vfield(
                    varray_3d=numpy.zeros((3, *other_domain.resolution)),
                    domain=other_domain,
                ),
            )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
