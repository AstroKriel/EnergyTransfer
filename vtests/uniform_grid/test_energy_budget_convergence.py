## { V-TEST

##
## === DEPENDENCIES
##

## stdlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

## third-party
import numpy
from matplotlib import ticker as mpl_ticker
from numpy.typing import NDArray

## personal (remote)
from huginn import manage_log

## local
from sleipnir import shell_types
from sleipnir.transfer_types import TransferTerm
from sleipnir.uniform_grid import compute_transfers, flow_field_types

## personal (local)
from jormi.ww_fields.uniform_grid.fields_3d import domain_models, field_models
from jormi.ww_plots import manage_figure, style_figure
from jormi.ww_types import bounds_types

##
## === DATA TYPES
##


@dataclass(frozen=True)
class SmoothFlow:
    """A compressible MHD flow made of a few long waves, sampled on a grid."""

    domain: domain_models.UniformGridDomain_3D
    rho_sarray_3d: NDArray[Any]
    v_varray_3d: NDArray[Any]
    b_varray_3d: NDArray[Any]
    p_sarray_3d: NDArray[Any]
    a_varray_3d: NDArray[Any]


@dataclass(frozen=True)
class ShellBudgets:
    """Rates at which the kinetic and the magnetic energy density of each shell grow."""

    kinetic_rates: NDArray[Any]
    magnetic_rates: NDArray[Any]


##
## === EXACT SOLUTION
##


def create_smooth_flow(
    num_cells: int,
) -> SmoothFlow:
    bounds = bounds_types.StrictlyIncreasingBounds(
        lower=0.0,
        upper=1.0,
    )
    domain = domain_models.UniformGridDomain_3D(
        periodicity=(True, True, True),
        resolution=(num_cells, num_cells, num_cells),
        domain_bounds=(bounds, bounds, bounds),
    )
    x_0, x_1, x_2 = numpy.meshgrid(
        *(2.0 * numpy.pi * _cell_centers for _cell_centers in domain.cell_centers),
        indexing="ij",
    )
    rho_sarray_3d = 1.0 + 0.3 * numpy.sin(x_0 + x_1) + 0.2 * numpy.cos(x_2)
    return SmoothFlow(
        domain=domain,
        rho_sarray_3d=rho_sarray_3d,
        v_varray_3d=numpy.stack(
            [
                numpy.sin(x_1) + 0.5 * numpy.cos(x_0 + x_2),
                numpy.cos(x_2) + 0.4 * numpy.sin(x_1 - x_0),
                numpy.sin(x_0) + 0.3 * numpy.cos(2.0 * x_2),
            ],
        ),
        ## divergence-free, with a guide field along x_2
        b_varray_3d=numpy.stack(
            [
                numpy.cos(x_1) + 0.6 * numpy.sin(x_1 + x_2),
                numpy.sin(x_2) + 0.5 * numpy.cos(2.0 * x_0),
                0.5 + numpy.cos(x_0 + x_1),
            ],
        ),
        p_sarray_3d=0.7 * rho_sarray_3d**2,
        a_varray_3d=numpy.stack([
            numpy.cos(x_2),
            numpy.sin(x_0),
            numpy.cos(x_1),
        ]),
    )


def compute_spectral_derivative(
    sarray_3d: NDArray[Any],
    *,
    grad_axis: int,
) -> NDArray[Any]:
    num_cells = sarray_3d.shape[grad_axis]
    mode_numbers = numpy.fft.fftfreq(num_cells) * num_cells
    mode_numbers[num_cells // 2] = 0.0
    axis_shape = [1, 1, 1]
    axis_shape[grad_axis] = num_cells
    spectral_sarray = numpy.fft.fft(sarray_3d, axis=grad_axis)
    spectral_sarray *= 2.0j * numpy.pi * mode_numbers.reshape(axis_shape)
    return numpy.real(
        numpy.fft.ifft(
            spectral_sarray,
            axis=grad_axis,
        ),
    )


def compute_spectral_gradient_tensor(
    varray_3d: NDArray[Any],
) -> NDArray[Any]:
    """Compute `d_j f_i`, with shape `(j, i, ...)`."""
    return numpy.stack(
        [
            numpy.stack(
                [compute_spectral_derivative(
                    _sarray_3d,
                    grad_axis=_grad_axis,
                ) for _sarray_3d in varray_3d],
            ) for _grad_axis in range(3)
        ],
    )


def compute_direct_shell_rates(
    *,
    f_varray_3d: NDArray[Any],
    df_dt_varray_3d: NDArray[Any],
    shells: shell_types.Shells,
) -> NDArray[Any]:
    """Compute the volume average of `f^K_i df_i/dt`, by filtering `f` to one shell `K` at a time."""
    num_cells = f_varray_3d.shape[-1]
    mode_numbers = numpy.fft.fftfreq(num_cells) * num_cells
    k_0, k_1, k_2 = numpy.meshgrid(mode_numbers, mode_numbers, mode_numbers, indexing="ij")
    k_magnitudes = numpy.sqrt(k_0**2 + k_1**2 + k_2**2)
    spectral_f_varray = numpy.fft.fftn(f_varray_3d, axes=(1, 2, 3))
    shell_rates: list[float] = []
    for shell_index in range(shells.num_shells):
        is_in_shell = (
            (k_magnitudes > shells.shell_edges[shell_index])
            & (k_magnitudes <= shells.shell_edges[shell_index + 1])
        )
        filtered_f_varray_3d = numpy.real(
            numpy.fft.ifftn(
                spectral_f_varray * is_in_shell,
                axes=(1, 2, 3),
            ),
        )
        shell_rates.append(
            float(
                numpy.mean(
                    numpy.sum(
                        filtered_f_varray_3d * df_dt_varray_3d,
                        axis=0,
                    ),
                ),
            ),
        )
    return numpy.array(shell_rates)


def compute_exact_budgets(
    *,
    smooth_flow: SmoothFlow,
    shells: shell_types.Shells,
    viscosity: float,
    resistivity: float,
) -> ShellBudgets:
    """Evaluate the MHD equations for the density, velocity, and magnetic field; no shell-to-shell term is used."""
    rho_sarray_3d = smooth_flow.rho_sarray_3d
    v_varray_3d = smooth_flow.v_varray_3d
    b_varray_3d = smooth_flow.b_varray_3d
    drho_dt_sarray_3d = -numpy.trace(compute_spectral_gradient_tensor(rho_sarray_3d * v_varray_3d))
    grad_v_tensor = compute_spectral_gradient_tensor(v_varray_3d)
    grad_b_tensor = compute_spectral_gradient_tensor(b_varray_3d)
    div_v_sarray_3d = numpy.trace(grad_v_tensor)
    grad_p_varray_3d = compute_spectral_gradient_tensor(smooth_flow.p_sarray_3d[None])[:, 0]
    current_varray_3d = numpy.stack(
        [
            grad_b_tensor[1, 2] - grad_b_tensor[2, 1],
            grad_b_tensor[2, 0] - grad_b_tensor[0, 2],
            grad_b_tensor[0, 1] - grad_b_tensor[1, 0],
        ],
    )
    lorentz_force_varray_3d = numpy.cross(current_varray_3d, b_varray_3d, axis=0)
    laplacian_v_varray_3d = sum(
        compute_spectral_gradient_tensor(grad_v_tensor[_grad_axis])[_grad_axis] for _grad_axis in range(3)
    )
    laplacian_b_varray_3d = sum(
        compute_spectral_gradient_tensor(grad_b_tensor[_grad_axis])[_grad_axis] for _grad_axis in range(3)
    )
    grad_div_v_varray_3d = compute_spectral_gradient_tensor(div_v_sarray_3d[None])[:, 0]
    dv_dt_varray_3d = (
        -numpy.einsum("jxyz,jixyz->ixyz", v_varray_3d, grad_v_tensor) +
        (lorentz_force_varray_3d - grad_p_varray_3d) / rho_sarray_3d + smooth_flow.a_varray_3d + viscosity *
        (laplacian_v_varray_3d + grad_div_v_varray_3d / 3.0)
    )
    sqrt_rho_sarray_3d = numpy.sqrt(rho_sarray_3d)
    dw_dt_varray_3d = (
        sqrt_rho_sarray_3d * dv_dt_varray_3d + 0.5 * v_varray_3d * drho_dt_sarray_3d / sqrt_rho_sarray_3d
    )
    electromotive_tensor = compute_spectral_gradient_tensor(
        numpy.cross(
            v_varray_3d,
            b_varray_3d,
            axis=0,
        ),
    )
    db_dt_varray_3d = numpy.stack(
        [
            electromotive_tensor[1, 2] - electromotive_tensor[2, 1],
            electromotive_tensor[2, 0] - electromotive_tensor[0, 2],
            electromotive_tensor[0, 1] - electromotive_tensor[1, 0],
        ],
    ) + resistivity * laplacian_b_varray_3d
    return ShellBudgets(
        kinetic_rates=compute_direct_shell_rates(
            f_varray_3d=sqrt_rho_sarray_3d * v_varray_3d,
            df_dt_varray_3d=dw_dt_varray_3d,
            shells=shells,
        ),
        magnetic_rates=compute_direct_shell_rates(
            f_varray_3d=b_varray_3d,
            df_dt_varray_3d=db_dt_varray_3d,
            shells=shells,
        ),
    )


##
## === ENERGY BUDGET TEST
##


class TestEnergyBudgetConvergence:

    def __init__(
        self,
    ):
        self.num_cells_to_test: list[int] = [32, 48, 64]
        self.colors_by_grad_order: dict[int, str] = {2: "red", 4: "forestgreen", 6: "royalblue"}
        self.viscosity: float = 0.01
        self.resistivity: float = 0.02
        self.max_scaling_error: float = 0.2
        ## the first shell holds only the mean field; the last holds every mode past the others
        self.shells: shell_types.Shells = shell_types.Shells(
            shell_edges=numpy.array([-0.5, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 100.0]),
        )

    def run(
        self,
    ) -> None:
        figure, panel_grid = manage_figure.create_figure(
            num_panel_rows=1,
            num_panel_cols=2,
            panel_col_gap_pt=65.0,
            figure_layout=style_figure.FigureLayout(
                figure_width=style_figure.FigureWidth(max_width_cm=20.0),
            ),
        )
        errors_by_grad_order: dict[int, list[float]] = {
            _grad_order: []
            for _grad_order in self.colors_by_grad_order
        }
        for num_cells in self.num_cells_to_test:
            smooth_flow = create_smooth_flow(num_cells)
            exact_budgets = compute_exact_budgets(
                smooth_flow=smooth_flow,
                shells=self.shells,
                viscosity=self.viscosity,
                resistivity=self.resistivity,
            )
            for grad_order, errors in errors_by_grad_order.items():
                shell_budgets = self._compute_shell_budgets(
                    smooth_flow=smooth_flow,
                    grad_order=grad_order,
                )
                errors.append(
                    max(
                        float(
                            numpy.max(numpy.abs(shell_budgets.kinetic_rates - exact_budgets.kinetic_rates)),
                        ),
                        float(
                            numpy.max(numpy.abs(shell_budgets.magnetic_rates - exact_budgets.magnetic_rates)),
                        ),
                    ),
                )
                if (num_cells == self.num_cells_to_test[0]) and (grad_order == 2):
                    self._plot_budgets(
                        panel=panel_grid[0, 0],
                        shell_budgets=shell_budgets,
                        exact_budgets=exact_budgets,
                    )
        failed = self._check_convergence(
            panel=panel_grid[0, 1],
            errors_by_grad_order=errors_by_grad_order,
        )
        manage_figure.save_and_close_figure(
            figure=figure,
            figure_path=Path(__file__).parent / "energy_budget_convergence.png",
        )
        assert not failed, f"failed: {failed}"
        manage_log.log_outcome(
            "Energy budget convergence: all checks passed.",
            status=manage_log.OutcomeStatus.SUCCESS,
        )

    def _compute_shell_budgets(
        self,
        *,
        smooth_flow: SmoothFlow,
        grad_order: int,
    ) -> ShellBudgets:
        """Sum every term over every source shell."""
        transfers = compute_transfers.compute_shell_transfers(
            flow_field_types.FlowFields_3D(
                density_sfield_3d=self._create_sfield(
                    sarray_3d=smooth_flow.rho_sarray_3d,
                    domain=smooth_flow.domain,
                ),
                velocity_vfield_3d=self._create_vfield(
                    varray_3d=smooth_flow.v_varray_3d,
                    domain=smooth_flow.domain,
                ),
                magnetic_vfield_3d=self._create_vfield(
                    varray_3d=smooth_flow.b_varray_3d,
                    domain=smooth_flow.domain,
                ),
                pressure_sfield_3d=self._create_sfield(
                    sarray_3d=smooth_flow.p_sarray_3d,
                    domain=smooth_flow.domain,
                ),
                acceleration_vfield_3d=self._create_vfield(
                    varray_3d=smooth_flow.a_varray_3d,
                    domain=smooth_flow.domain,
                ),
            ),
            shells=self.shells,
            grad_order=grad_order,
        )
        coefficients = {
            TransferTerm.VISCOUS_DISSIPATION: self.viscosity,
            TransferTerm.RESISTIVE_DISSIPATION: self.resistivity,
        }
        kinetic_rates = numpy.zeros(self.shells.num_shells)
        magnetic_rates = numpy.zeros(self.shells.num_shells)
        for term, shell_transfers in transfers.items():
            net_rates = coefficients.get(term, 1.0) * shell_transfers.compute_net_rates()
            if term.has_magnetic_sink:
                magnetic_rates += net_rates
            else:
                kinetic_rates += net_rates
        return ShellBudgets(
            kinetic_rates=kinetic_rates,
            magnetic_rates=magnetic_rates,
        )

    def _create_sfield(
        self,
        *,
        sarray_3d: NDArray[Any],
        domain: domain_models.UniformGridDomain_3D,
    ) -> field_models.ScalarField_3D:
        return field_models.ScalarField_3D.from_3d_sarray(
            sarray_3d=sarray_3d,
            uniform_grid_domain_3d=domain,
            field_name="smooth",
            latex_label="q",
        )

    def _create_vfield(
        self,
        *,
        varray_3d: NDArray[Any],
        domain: domain_models.UniformGridDomain_3D,
    ) -> field_models.VectorField_3D:
        return field_models.VectorField_3D.from_3d_varray(
            varray_3d=varray_3d,
            uniform_grid_domain_3d=domain,
            field_name="smooth",
            latex_label=r"\vec{q}",
        )

    def _plot_budgets(
        self,
        *,
        panel: manage_figure.Panel,
        shell_budgets: ShellBudgets,
        exact_budgets: ShellBudgets,
    ) -> None:
        shell_indices = numpy.arange(self.shells.num_shells)
        for label, color, rates, exact_rates in (
            ("kinetic", "black", shell_budgets.kinetic_rates, exact_budgets.kinetic_rates),
            ("magnetic", "darkorange", shell_budgets.magnetic_rates, exact_budgets.magnetic_rates),
        ):
            panel.plot(
                shell_indices,
                exact_rates,
                color=color,
                ls="-",
            )
            panel.plot(
                shell_indices,
                rates,
                color=color,
                marker="o",
                ls="",
                label=label,
            )
        panel.set_xlabel("sink shell index")
        panel.set_ylabel(r"${\rm d}E(K) / {\rm d}t$")
        panel.set_title(rf"$N = {self.num_cells_to_test[0]}$, 2nd order; lines are exact")
        panel.legend(loc="best")

    def _check_convergence(
        self,
        *,
        panel: manage_figure.Panel,
        errors_by_grad_order: dict[int, list[float]],
    ) -> list[str]:
        failed: list[str] = []
        num_cells_values = numpy.array(self.num_cells_to_test, dtype=float)
        for grad_order, errors in errors_by_grad_order.items():
            color = self.colors_by_grad_order[grad_order]
            panel.plot(
                num_cells_values,
                errors,
                color=color,
                marker="o",
                ls="",
                label=f"order {grad_order}",
            )
            panel.plot(
                num_cells_values,
                errors[-1] * (num_cells_values / num_cells_values[-1])**(-grad_order),
                color=color,
                ls="--",
            )
            ## measured between the two finest grids, where the leading error term dominates
            scaling = float(
                numpy.log(errors[-1] / errors[-2]) / numpy.log(num_cells_values[-1] / num_cells_values[-2]),
            )
            if abs(scaling + grad_order) > self.max_scaling_error:
                failed.append(f"order {grad_order}: error scales as N^{scaling:.2f}")
                outcome_status = manage_log.OutcomeStatus.FAILURE
            else:
                outcome_status = manage_log.OutcomeStatus.SUCCESS
            manage_log.log_outcome(
                f"order {grad_order}: largest error is {errors[-1]:.1e}, and scales as N^{scaling:.2f}",
                status=outcome_status,
            )
        panel.set_xscale("log")
        panel.set_yscale("log")
        ## leave room for the legend below the data
        panel.set_ylim(bottom=1e-11)
        panel.set_xticks(self.num_cells_to_test)
        panel.xaxis.set_major_formatter(mpl_ticker.ScalarFormatter())
        panel.xaxis.set_minor_formatter(mpl_ticker.NullFormatter())
        panel.set_xlabel(r"$N$")
        panel.set_ylabel(r"largest error in ${\rm d}E(K) / {\rm d}t$")
        panel.legend(loc="lower left")
        return failed


##
## === ENTRY POINT
##

if __name__ == "__main__":
    style_figure.set_figure_params()
    test = TestEnergyBudgetConvergence()
    test.run()

## } V-TEST
