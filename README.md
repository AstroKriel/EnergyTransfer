# EnergyTransfer (`sleipnir`; Odin's horse, who rides between the worlds)

`sleipnir` measures how energy is transferred between scales in compressible MHD turbulence. It takes [jormi](https://github.com/AstroKriel/PythonToolkit) fields on a periodic, cubic 3D uniform grid as input, and computes the shell-to-shell transfers of [Grete et al. (2017)](https://arxiv.org/abs/1706.06339): the rate at which energy moves from each shell of wavenumbers `Q` (the source) into each shell `K` (the sink), split by the term of the MHD equations that moves it.

## Getting set up

`sleipnir` is developed as a submodule of [sindri](https://github.com/AstroKriel/PythonRoutines), but also installs on its own. `uv` fetches `jormi` and the other tools from GitHub, at the commits pinned in `pyproject.toml`:

```bash
git clone https://github.com/AstroKriel/EnergyTransfer.git
cd EnergyTransfer
uv sync
```

## Quick start

This computes every transfer term that the fields of one snapshot allow:

```python
from sleipnir import shell_types
from sleipnir.transfer_types import TransferTerm
from sleipnir.uniform_grid import compute_transfers, flow_field_types

flow_fields_3d = flow_field_types.FlowFields_3D(
    density_sfield_3d=density_sfield_3d,
    velocity_vfield_3d=velocity_vfield_3d,
    magnetic_vfield_3d=magnetic_vfield_3d,
    pressure_sfield_3d=pressure_sfield_3d,
    acceleration_vfield_3d=acceleration_vfield_3d,
)
transfers = compute_transfers.compute_shell_transfers(
    flow_fields_3d,
    shells=shell_types.create_log_shells(num_cells=128),
)
kinetic_transfers = transfers[TransferTerm.KINETIC_TO_KINETIC]
print(kinetic_transfers.rates)  # rates[q, k]: from source shell q into sink shell k
print(kinetic_transfers.compute_net_rates())
print(kinetic_transfers.compute_cross_scale_fluxes())
```

Only the density and the velocity are required. Pass `terms=[...]` to compute some of the terms. With 18 shells, all ten terms of a `128^3` snapshot take about a minute on one core.

## Running on more cores

Every way of running the calculation gives the same rates, to rounding error.

| Where | How | Notes |
|---|---|---|
| one core | `compute_shell_transfers(...)` | the default, `backend="numpy-serial"`; the reference that the others are checked against |
| one machine | `compute_shell_transfers(..., backend="scipy-threads")` | uses every core that the job may use; set `num_threads` to limit it |
| many processes | `compute_mpi_transfers.compute_shell_transfers(...)` | each process holds one subdomain of the grid, so the grid can be larger than the memory of one machine |

With MPI, the grid is split along its first axis (a slab decomposition). Each process loads only its own planes, as `jormi` fields on a `Subdomain_3D`. This reads them from a Quokka snapshot, with [`ww-quokka-sims`](https://github.com/AstroKriel/WWQuokkaSims):

```python
from mpi4py import MPI

from sleipnir import shell_types
from sleipnir.uniform_grid import compute_mpi_transfers, flow_field_types
from ww_quokka_sims.sim_io.snapshots import load_snapshot

with load_snapshot.QuokkaSnapshot(snapshot_dir="<path/to/plt>") as snapshot:
    own_subdomain = compute_mpi_transfers.create_own_subdomain(
        snapshot.load_3d_uniform_grid_domain(),
        mpi_communicator=MPI.COMM_WORLD,
    )
    loaded_fields = snapshot.load_subdomain_fields(
        subdomain_3d=own_subdomain,
        gamma=5.0 / 3.0,
    )

transfers = compute_mpi_transfers.compute_shell_transfers(
    flow_field_types.FlowFields_3D(
        density_sfield_3d=loaded_fields.density_sfield_3d,
        velocity_vfield_3d=loaded_fields.velocity_vfield_3d,
        magnetic_vfield_3d=loaded_fields.magnetic_vfield_3d,
        pressure_sfield_3d=loaded_fields.pressure_sfield_3d,
    ),
    mpi_communicator=MPI.COMM_WORLD,
    shells=shell_types.create_log_shells(own_subdomain.full_domain.resolution[0]),
)
```

For other codes, build the fields on `own_subdomain` from the planes in `own_subdomain.cell_range`.

Every process returns all of the rates. Pass `use_single_precision=True` to store and transform the fields in single precision, and `num_threads` to give each process more than one thread. Launch the script through `mpi4py`, so that an error in one process stops the others:

```bash
uv sync --extra mpi
mpiexec -n 4 uv run --no-sync python -m mpi4py <script>.py
```

## What is computed

The kinetic energy density is `|w|^2 / 2`, with `w = sqrt(rho) v`, so it stays quadratic when the density varies. The magnetic energy density is `|b|^2 / 2`. Below, `c = b / sqrt(rho)`, `^K` and `^Q` mark a field filtered to one shell, and `< >` is the volume average.

| `TransferTerm` | label | rate |
|---|---|---|
| `KINETIC_TO_KINETIC` | `UU` | `-< w^K . (v . grad) w^Q + w^K . w^Q div(v) / 2 >` |
| `MAGNETIC_TO_MAGNETIC` | `BB` | `-< b^K . (v . grad) b^Q + b^K . b^Q div(v) / 2 >` |
| `MAGNETIC_TO_KINETIC_BY_TENSION` | `BUT` | `< w^K . (c . grad) b^Q >` |
| `KINETIC_TO_MAGNETIC_BY_TENSION` | `UBT` | `< b^K . div(c w^Q) >` |
| `MAGNETIC_TO_KINETIC_BY_PRESSURE` | `BUP` | `-< w^K . grad(b . b^Q) / (2 sqrt(rho)) >` |
| `KINETIC_TO_MAGNETIC_BY_PRESSURE` | `UBP` | `-< b^K . b div(w^Q / (2 sqrt(rho))) >` |
| `INTERNAL_TO_KINETIC` | `PU` | `-< w^K . grad(p^Q) / sqrt(rho) >` |
| `FORCING_TO_KINETIC` | `FU` | `< sqrt(rho) w^K . a^Q >` |
| `VISCOUS_DISSIPATION` | `nuU` | `< sqrt(rho) w^K . (lap(v^Q) + grad(div(v^Q)) / 3) >` |
| `RESISTIVE_DISSIPATION` | `etaB` | `< b^K . lap(b^Q) >` |

A positive rate always means that the sink shell gains energy.

> **Note:** the two dissipation terms are per unit viscosity and per unit resistivity; multiply them by yours.

> **Note:** `create_log_shells` leaves out the mean of each field, as Grete et al. do. With a mean magnetic field, start the edges below zero, such as at `-0.5`, to count it as a source.

## Differences from the code of Grete et al.

The first eight terms agree with the [authors' code](https://github.com/pgrete/energy-transfer-analysis) to rounding error, apart from these choices:

- Rates are averages over the volume; the authors' code sums over cells, so its values are larger by the number of cells.
- `FU` is positive when the forcing adds energy, as in the authors' code; the paper writes it with a minus sign.
- The dissipation terms take their derivatives in Fourier space. The authors' code uses second-order differences, which underestimate dissipation near the grid scale.

First derivatives are second-order centred differences by default, as in the authors' code; `grad_order=4` or `grad_order=6` is more accurate for smooth fields. At every order, `BUT` and `UBT` are exactly antisymmetric, and so are `BUP` and `UBP`; `UU` and `BB` are antisymmetric only up to the error of the derivatives.

## Running the tests

```bash
uv run pytest
uv run vtests/run_all.py
```

The MPI tests are skipped unless `mpi4py` and `mpiexec` are installed. `uv sync --group mpi-tests` installs both on a machine without its own MPI.

The validation test checks that the terms add up to the growth rate of the energy in each shell, evaluated directly from the MHD equations.

## References

- Grete et al. (2017), [Energy transfer in compressible magnetohydrodynamic turbulence](https://arxiv.org/abs/1706.06339)
- Grete et al. (2023), [As a matter of dynamical range: scale dependent energy dynamics in MHD turbulence](https://arxiv.org/abs/2211.09750); the source of the labels

## License

This project is licensed under the MIT License; see the [LICENSE](./LICENSE) file for details.
