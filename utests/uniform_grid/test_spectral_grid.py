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
from sleipnir.uniform_grid import _spectral_grid

##
## === HELPER FUNCTIONS
##


def create_spectral_grid(
    *,
    num_cells: int,
    shell_edges: list[float],
    domain_length: float = 1.0,
) -> _spectral_grid.SpectralGrid:
    return _spectral_grid.SpectralGrid(
        num_cells=num_cells,
        domain_length=domain_length,
        shells=shell_types.Shells(shell_edges=numpy.array(shell_edges)),
    )


def create_random_varray(
    *,
    num_cells: int,
    seed: int,
) -> numpy.ndarray:
    return numpy.random.default_rng(seed).normal(size=(3, num_cells, num_cells, num_cells))


##
## === TEST SUITE
##


class TestSpectralGrid_Shells(unittest.TestCase):

    def test_shells_that_cover_every_mode_sum_to_the_field(
        self,
    ):
        for num_cells in (8, 9):
            with self.subTest(num_cells=num_cells):
                spectral_grid = create_spectral_grid(
                    num_cells=num_cells,
                    shell_edges=[-0.5, 0.0, 1.0, 2.0, 4.0, 10.0],
                )
                varray_3d = create_random_varray(
                    num_cells=num_cells,
                    seed=1,
                )
                spectral_varray = spectral_grid.transform_to_spectral(varray_3d)
                summed_varray_3d = numpy.zeros_like(varray_3d)
                for shell_index in range(spectral_grid.shells.num_shells):
                    summed_varray_3d += spectral_grid.transform_to_real(
                        spectral_grid.extract_shell(
                            spectral_varray,
                            shell_index=shell_index,
                        ),
                    )
                numpy.testing.assert_allclose(summed_varray_3d, varray_3d, atol=1e-13)

    def test_shell_averages_match_filtering_the_field(
        self,
    ):
        ## odd and even grids store the conjugate modes differently
        for num_cells in (8, 9):
            with self.subTest(num_cells=num_cells):
                spectral_grid = create_spectral_grid(
                    num_cells=num_cells,
                    shell_edges=[0.0, 1.0, 2.0, 4.0, 10.0],
                )
                f_varray_3d = create_random_varray(
                    num_cells=num_cells,
                    seed=1,
                )
                g_varray_3d = create_random_varray(
                    num_cells=num_cells,
                    seed=2,
                )
                spectral_f_varray = spectral_grid.transform_to_spectral(f_varray_3d)
                shell_averages = spectral_grid.compute_shell_averages_of_product(
                    spectral_f_varray=spectral_f_varray,
                    spectral_g_varray=spectral_grid.transform_to_spectral(g_varray_3d),
                )
                expected_averages: list[float] = []
                for shell_index in range(spectral_grid.shells.num_shells):
                    filtered_f_varray_3d = spectral_grid.transform_to_real(
                        spectral_grid.extract_shell(
                            spectral_f_varray,
                            shell_index=shell_index,
                        ),
                    )
                    product_sarray_3d = numpy.sum(filtered_f_varray_3d * g_varray_3d, axis=0)
                    expected_averages.append(float(numpy.mean(product_sarray_3d)))
                numpy.testing.assert_allclose(shell_averages, expected_averages, atol=1e-13)


class TestSpectralGrid_Derivatives(unittest.TestCase):

    def test_derivatives_of_one_wave(
        self,
    ):
        num_cells = 16
        domain_length = 2.0
        spectral_grid = create_spectral_grid(
            num_cells=num_cells,
            shell_edges=[0.0, 8.0],
            domain_length=domain_length,
        )
        x_values = domain_length * numpy.arange(num_cells) / num_cells
        k_0 = 2.0 * numpy.pi / domain_length
        k_1 = 2.0 * k_0
        phases = k_0 * x_values[:, None, None] + k_1 * x_values[None, :, None]
        wave_sarray_3d = numpy.broadcast_to(numpy.sin(phases), (num_cells, num_cells, num_cells))
        varray_3d = numpy.stack(
            [
                wave_sarray_3d,
                numpy.zeros_like(wave_sarray_3d),
                numpy.zeros_like(wave_sarray_3d),
            ],
        )
        spectral_varray = spectral_grid.transform_to_spectral(varray_3d)
        laplacian_varray_3d = spectral_grid.transform_to_real(
            spectral_grid.mode_grid.compute_spectral_laplacian(spectral_varray),
        )
        numpy.testing.assert_allclose(laplacian_varray_3d, -(k_0**2 + k_1**2) * varray_3d, atol=1e-11)
        grad_of_divergence_varray_3d = spectral_grid.transform_to_real(
            spectral_grid.mode_grid.compute_spectral_grad_of_divergence(spectral_varray),
        )
        numpy.testing.assert_allclose(
            grad_of_divergence_varray_3d,
            numpy.stack(
                [
                    -k_0 * k_0 * wave_sarray_3d,
                    -k_0 * k_1 * wave_sarray_3d,
                    numpy.zeros_like(wave_sarray_3d),
                ],
            ),
            atol=1e-11,
        )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
