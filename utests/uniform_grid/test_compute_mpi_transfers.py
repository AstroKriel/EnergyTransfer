## { U-TEST

##
## === DEPENDENCIES
##

## stdlib
import importlib.util
import os
import shutil
import subprocess
import sys
import unittest

from pathlib import Path

## local
from sleipnir import shell_types
from sleipnir.uniform_grid import compute_mpi_transfers, compute_transfers
from utests.uniform_grid import example_flows

## personal (local)
from jormi.ww_fields.uniform_grid.fields_3d import domain_models

##
## === CONSTANTS
##

_REPO_ROOT = Path(__file__).parents[2]
_SCRIPT_PATH = Path(__file__).parent / "compare_mpi_transfers.py"
_TIMEOUT_SECONDS = 120

##
## === HELPER FUNCTIONS
##


def find_mpiexec() -> str | None:
    """Find the launcher of this environment first, so that it matches the MPI library that `mpi4py` loads."""
    search_path = os.pathsep.join([str(Path(sys.executable).parent), os.environ.get("PATH", "")])
    return shutil.which("mpiexec", path=search_path)


class LoneCommunicator:
    """The parts of an `mpi4py` communicator that are read before any data is exchanged."""

    def __init__(
        self,
        *,
        num_ranks: int,
        rank_index: int,
    ):
        self.num_ranks = num_ranks
        self.rank_index = rank_index

    def Get_size(
        self,
    ) -> int:
        return self.num_ranks

    def Get_rank(
        self,
    ) -> int:
        return self.rank_index


##
## === TEST SUITE
##


class TestMpiTransfers_AgainstReference(unittest.TestCase):

    @unittest.skipIf(
        importlib.util.find_spec("mpi4py") is None or find_mpiexec() is None,
        "needs `mpi4py` and `mpiexec`; run `uv sync --group mpi-tests`.",
    )
    def test_rates_match_for_several_processes(
        self,
    ):
        ## three processes split 13 planes unevenly; four hold as few planes as sixth-order derivatives allow
        for num_ranks in (1, 3, 4):
            with self.subTest(num_ranks=num_ranks):
                completed_process = subprocess.run(
                    args=[
                        str(find_mpiexec()),
                        "-n",
                        str(num_ranks),
                        sys.executable,
                        "-m",
                        "mpi4py",
                        str(_SCRIPT_PATH),
                    ],
                    capture_output=True,
                    text=True,
                    cwd=_REPO_ROOT,
                    env={
                        **os.environ,
                        "PYTHONPATH": f"{_REPO_ROOT}{os.pathsep}{_REPO_ROOT / 'src'}",
                    },
                    timeout=_TIMEOUT_SECONDS,
                )
                self.assertEqual(
                    completed_process.returncode,
                    0,
                    msg=completed_process.stdout + completed_process.stderr,
                )


class TestMpiTransfers_Subdomains(unittest.TestCase):

    def test_planes_of_every_process_cover_the_grid(
        self,
    ):
        plane_indices: list[int] = []
        for rank_index in range(5):
            own_subdomain = compute_mpi_transfers.create_own_subdomain(
                example_flows.create_domain(resolution=(13, 13, 13)),
                mpi_communicator=LoneCommunicator(
                    num_ranks=5,
                    rank_index=rank_index,
                ),
            )
            self.assertEqual(own_subdomain.resolution[1:], (13, 13))
            plane_indices.extend(range(13)[own_subdomain.cell_range[0]])
        self.assertEqual(plane_indices, list(range(13)))

    def test_rejects_subdomains_that_do_not_fit(
        self,
    ):
        for name, num_ranks, planes, grad_order in (
            ("wrong number of planes", 2, slice(0, 5), 2),
            ("planes of another process", 2, slice(6, 12), 2),
            ("fewer planes than the derivatives reach", 6, slice(0, 2), 6),
        ):
            flow_fields_3d = example_flows.create_random_flow_fields(
                domain_models.Subdomain_3D(
                    full_domain=example_flows.create_domain(),
                    cell_range=(planes, slice(0, 12), slice(0, 12)),
                ),
            )
            with self.subTest(name=name), self.assertRaises(ValueError):
                compute_mpi_transfers.compute_shell_transfers(
                    flow_fields_3d,
                    mpi_communicator=LoneCommunicator(
                        num_ranks=num_ranks,
                        rank_index=0,
                    ),
                    shells=shell_types.create_linear_shells(12),
                    grad_order=grad_order,
                )

    def test_other_versions_reject_part_of_the_grid(
        self,
    ):
        flow_fields_3d = example_flows.create_random_flow_fields(
            domain_models.Subdomain_3D(
                full_domain=example_flows.create_domain(),
                cell_range=(slice(0, 6), slice(0, 12), slice(0, 12)),
            ),
        )
        for backend in ("numpy-serial", "scipy-threads"):
            with self.subTest(backend=backend), self.assertRaisesRegex(ValueError, "whole grid"):
                compute_transfers.compute_shell_transfers(
                    flow_fields_3d,
                    shells=shell_types.create_linear_shells(12),
                    backend=backend,
                )


##
## === ENTRY POINT
##

if __name__ == "__main__":
    unittest.main()

## } U-TEST
