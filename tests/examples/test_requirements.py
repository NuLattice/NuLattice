"""examples/requirements.py lists the device counts that sharded CCSD can use.

On a q x q mesh, ccsd_solver needs both the particle and the hole states to be divisible by q.
The comparison with ccsd_solver runs in subprocesses with forced host devices.
"""

import importlib.util
import json
import textwrap

import pytest

from tests.helpers.devices import REPO_ROOT, run_on_host_devices


def _load_script():
    """Import examples/requirements.py, which is a script, not a package module."""
    spec = importlib.util.spec_from_file_location(
        "examples_requirements", REPO_ROOT / "examples" / "requirements.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


requirements = _load_script()


def _mesh_sizes(L, n_occ, max_nodes):
    """Mesh dimensions q of the listed configurations."""
    return sorted({round(total ** 0.5) for _, _, total, _ in requirements.compatible_configurations(L, n_occ, max_nodes)})


def test_configurations_and_shard_lengths():
    """He4 at L=4 (252 particle, 4 hole states) on up to 2 nodes: 1, 4 and 16 GPUs, shard length 252 / q."""
    assert requirements.compatible_configurations(4, 4, max_nodes=2) == [
        (1, 1, 1, 252),
        (1, 4, 4, 126),
        (2, 2, 4, 126),
        (2, 8, 16, 63),
    ]


@pytest.mark.parametrize(
    "L, n_occ, expected",
    [(4, 4, [1, 2, 4]), (4, 16, [1, 2, 4]), (3, 3, [1, 3]), (3, 2, [1, 2])],
    ids=["4He-L4", "16O-L4", "3He-L3", "2H-L3"],
)
def test_mesh_needs_particle_and_hole_states_divisible(L, n_occ, expected):
    """A q x q mesh is listed only if q divides the particle and the hole states (He4 and O16 at L=4: no 3 x 3)."""
    assert _mesh_sizes(L, n_occ, max_nodes=3) == expected


CCSD_CASE = textwrap.dedent(
    """
    import json, jax
    jax.config.update("jax_enable_x64", True)
    import NuLattice.lattice as lat
    import NuLattice.references as ref
    import NuLattice.CCM.coupled_cluster as ccm
    from NuLattice.utils._jax_types import (
        OneBodyOperator, TwoBodyOperator, ThreeBodyOperator, ShardingManager)
    L, q, holes = {L}, {q}, ref.{reference}
    lattice = lat.get_lattice(L)
    nstat = 4 * L**3
    ops = (OneBodyOperator.from_list(lat.Tkin(lattice, L), nstat),
           TwoBodyOperator.from_list(lat.contacts(-8.0, -8.0, lattice, L), nstat),
           ThreeBodyOperator.from_list(lat.NNNcontact(5.5, lattice, L), nstat))
    _, fock, two_body = ccm.get_norm_ordered_ham(L, holes, *ops, NO2B=True)
    try:
        ccm.ccsd_solver(fock, two_body, maxSteps=1, max_diis=4, sm=ShardingManager(q, q))
        print(json.dumps({{"ran": True}}))
    except ValueError as exc:
        print(json.dumps({{"ran": False, "msg": str(exc)}}))
    """
)


@pytest.mark.multidevice
@pytest.mark.parametrize(
    "reference, L, n_occ, q, runs",
    [
        ("ref_4He_gs", 4, 4, 3, False),
        ("ref_3He_gs", 3, 3, 3, True),
        ("ref_3He_gs", 3, 3, 2, False),
        ("ref_2H_gs", 3, 2, 2, True),
    ],
    ids=["4He-L4-3x3-holes", "3He-L3-3x3", "3He-L3-2x2-particles", "2H-L3-2x2"],
)
def test_listed_meshes_are_those_ccsd_accepts(reference, L, n_occ, q, runs):
    """ccsd_solver with ShardingManager(q, q) runs exactly when the script lists the q x q mesh
    (He4 at L=4 fails on the hole axis, He3 at L=3 on 2 x 2 on the particle axis)."""
    result = run_on_host_devices(CCSD_CASE.format(L=L, q=q, reference=reference), q * q)
    assert result.returncode == 0, result.stderr
    out = json.loads(result.stdout.strip().splitlines()[-1])
    assert out["ran"] is runs, out
    if not runs:
        assert "divisible" in out["msg"]
    assert (q in _mesh_sizes(L, n_occ, max_nodes=q * q)) is runs
