"""ShardingManager: clear ValueError for sizes that do not divide the mesh; HF needs a 1D mesh.

Runs in subprocesses with forced host devices (device count is fixed at jax start).
"""

import json
import textwrap

import pytest

from tests.helpers.devices import run_on_host_devices

pytestmark = pytest.mark.multidevice

PRELUDE = textwrap.dedent(
    """
    import json, numpy as np, jax
    jax.config.update("jax_enable_x64", True)
    from NuLattice.utils._jax_types import ShardingManager
    """
)


def _run(body, n_devices):
    result = run_on_host_devices(PRELUDE + textwrap.dedent(body), n_devices)
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize(
    "mesh, shape, rank",
    [((1, 4), (29, 29), None), ((2, 2), (29, 29, 3, 3), None), ((4, 1), (30,), None), ((2, 2), (28, 3, 3, 3), None)],
    ids=["1x4-pnum29", "2x2-pnum29", "4x1-len30", "2x2-hnum3"],
)
def test_prepare_rejects_non_divisible_axis(mesh, shape, rank):
    """A sharded axis whose length the mesh does not divide raises ValueError naming the shape, the CCSD
    quantities (particle and hole state axes) and the remedy (another ShardingManager mesh)."""
    out = _run(
        f"""
        sm = ShardingManager{mesh}
        try:
            sm.prepare(np.zeros({shape}))
            print(json.dumps({{"raised": False}}))
        except ValueError as exc:
            print(json.dumps({{"raised": True, "msg": str(exc)}}))
        """,
        4,
    )
    assert out["raised"], "no ValueError"
    assert str(shape) in out["msg"] and "divisible" in out["msg"]
    assert "particle and hole" in out["msg"] and "ShardingManager(" in out["msg"]


def test_prepare_accepts_divisible_and_replicated():
    """Divisible sharded axes and replicated arrays (rank=0) are placed without error."""
    out = _run(
        """
        sm = ShardingManager(2, 2)
        a = sm.prepare(np.ones((28, 28, 4, 4)))
        b = sm.prepare(np.ones((29, 29)), rank=0)
        print(json.dumps({"sum": float(a.sum() + b.sum())}))
        """,
        4,
    )
    assert out["sum"] == 28 * 28 * 16 + 29 * 29


def test_hf_rejects_2d_mesh():
    """solve_HF with a 2D mesh raises ValueError telling the user to use ShardingManager(1, N)."""
    out = _run(
        """
        from NuLattice.HF.hartree_fock import init_density, solve_HF
        from tests.helpers import hamiltonians, operators
        t, c, w = hamiltonians.contact_hamiltonian(2, -1.5, -1.0, 0.25)
        ops = operators.jax_operators(t, c, w, 32)
        try:
            solve_HF(*ops, init_density(32, hamiltonians.holes("ref_4He_gs", 2)), max_iter=2,
                     sm=ShardingManager(2, 2))
            print(json.dumps({"raised": False}))
        except ValueError as exc:
            print(json.dumps({"raised": True, "msg": str(exc)}))
        """,
        4,
    )
    assert out["raised"], "no ValueError"
    assert "ShardingManager(1, N)" in out["msg"]


HF_PROBE = """
from NuLattice.HF.hartree_fock import init_density, solve_HF
from tests.helpers import hamiltonians, operators
import jax.numpy as jnp
t, v, w = hamiltonians.random_complex_hamiltonian(8, seed=5)   # 784 two-body, 3136 three-body elements
ops = operators.jax_operators(t, v, w, 8)
dens = init_density(8, [0, 1, 2], dtype=jnp.complex128)
"""


def test_hf_sharded_equals_unsharded():
    """HF on a 1x4 mesh (element counts divisible by 4) equals the unsharded result (rel 1e-9: reduction order)."""
    out = _run(
        HF_PROBE
        + """
e0, _, c0 = solve_HF(*ops, dens, eps=1e-10, max_iter=500, diagonalizer="dense")
e1, _, c1 = solve_HF(*ops, dens, eps=1e-10, max_iter=500, diagonalizer="dense", sm=ShardingManager(1, 4))
print(json.dumps({"e0": float(e0), "e1": float(e1), "c": bool(c0 and c1)}))
""",
        4,
    )
    assert out["c"]
    assert out["e1"] == pytest.approx(out["e0"], rel=1e-9)


def test_hf_element_count_not_divisible_raises():
    """784 two-body elements on 3 devices: ValueError naming the shape, the HF quantity (operator matrix
    elements) and the remedy, not a crash elsewhere."""
    out = _run(
        HF_PROBE
        + """
try:
    solve_HF(*ops, dens, max_iter=2, sm=ShardingManager(1, 3))
    print(json.dumps({"raised": False}))
except ValueError as exc:
    print(json.dumps({"raised": True, "msg": str(exc)}))
""",
        3,
    )
    assert out["raised"], "no ValueError"
    assert "784" in out["msg"] and "divisible" in out["msg"]
    assert "matrix elements" in out["msg"] and "ShardingManager(" in out["msg"]
