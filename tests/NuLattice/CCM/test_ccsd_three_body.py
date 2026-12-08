"""Three-body sorting and NO2B contributions: JAX vs _reference on a synthetic dense operator.

Real-symmetric 3-body operator on 8 states with holes interleaved with particles, so every
3-body block and every hole/particle ordering occurs (on-site contact 3NFs on closed
shells hide sign errors because ket and bra have the same type).
"""

import itertools

import numpy as np
import pytest

from NuLattice.CCM import three_body_utils as jax_tbu
from NuLattice._reference.CCM import three_body_utils as reference_tbu
from NuLattice.utils._jax_types import ThreeBodyOperator

BLOCK_NAMES = ["w_ppp_pph", "w_ppp_phh", "w_pph_pph", "w_ppp_hhh", "w_pph_phh",
               "w_pph_hhh", "w_phh_phh", "w_phh_hhh", "w_hhh_hhh"]
NSTAT = 8
HOLES = [0, 2, 3, 6]
PARTICLES = [i for i in range(NSTAT) if i not in HOLES]
P, H = len(PARTICLES), len(HOLES)


def _shape(name):
    return tuple(P if t == "p" else H for t in name[2:5] + name[6:9])


def _dense(block, shape):
    out = np.zeros(shape)
    if isinstance(block, ThreeBodyOperator):
        idx = np.asarray(block.indices)
        if len(idx):
            np.add.at(out, tuple(idx.T), np.asarray(block.values))
        return out
    for *idx, value in block:
        out[tuple(int(i) for i in idx)] += value
    return out


def _as_operator(block, nstat):
    """Reference list (local indices) as a ThreeBodyOperator, the input format of the JAX functions."""
    if not block:
        return ThreeBodyOperator(np.zeros((0, 6), dtype=np.int32), np.zeros(0), nstat)
    return ThreeBodyOperator(np.array([r[:6] for r in block], dtype=np.int32), np.array([r[6] for r in block]), nstat)


@pytest.fixture(scope="module")
def synthetic():
    """Synthetic operator as a list and the reference get_3NF blocks."""
    rng = np.random.default_rng(3)
    trip = list(itertools.combinations(range(NSTAT), 3))
    m = rng.standard_normal((len(trip), len(trip)))
    m = 0.5 * (m + m.T)
    elements = [[*k, *b, m[i, j]] for i, k in enumerate(trip) for j, b in enumerate(trip)]
    return elements, reference_tbu.get_3NF(PARTICLES, HOLES, elements)


@pytest.mark.parametrize("block", range(9), ids=BLOCK_NAMES)
def test_get_3NF_blocks_match_reference(synthetic, block):
    """Each JAX get_3NF block equals the reference block (atol 1e-12: data movement and signs only)."""
    elements, expected = synthetic
    actual = jax_tbu.get_3NF(PARTICLES, HOLES, ThreeBodyOperator.from_list(elements, NSTAT))
    name = BLOCK_NAMES[block]
    np.testing.assert_allclose(_dense(actual[block], _shape(name)), _dense(expected[block], _shape(name)),
                               rtol=0, atol=1e-12)


def test_get_3NF_fock_and_eref_match_reference(synthetic):
    """NO2B one-body terms and reference energy from identical (reference) blocks (atol 1e-12)."""
    _, w = synthetic
    expected = reference_tbu.get_3NF_fock(H, P, w[6], w[7], w[8])
    actual = jax_tbu.get_3NF_fock(H, P, *(_as_operator(w[i], NSTAT) for i in (6, 7, 8)))
    for name, exp, act in zip(["f_pp", "f_ph", "f_hh"], expected, actual):
        np.testing.assert_allclose(np.asarray(act), exp, rtol=0, atol=1e-12, err_msg=name)
    assert float(jax_tbu.get_3NF_Eref(_as_operator(w[8], NSTAT))) == pytest.approx(
        float(reference_tbu.get_3NF_Eref(w[8])), abs=1e-12)


def test_get_3NF_tbme_matches_reference(synthetic):
    """NO2B two-body terms from identical (reference) blocks equal the reference dense path (atol 1e-12)."""
    _, w = synthetic
    expected = reference_tbu.get_3NF_tbme(w[2], w[4], w[5], w[6], w[7], w[8], P, H, False, False)
    actual = jax_tbu.get_3NF_tbme(*(_as_operator(w[i], NSTAT) for i in (2, 4, 5, 6, 7, 8)), P, H)
    shapes = [(P, P, P, P), (P, P, P, H), (P, P, H, H), (P, H, P, H), (P, H, H, H), (H, H, H, H)]
    for name, exp, act, shape in zip(["v_pppp", "v_ppph", "v_pphh", "v_phph", "v_phhh", "v_hhhh"], expected, actual, shapes):
        if hasattr(act, "indices"):
            dense = np.zeros(shape)
            idx = np.asarray(act.indices)
            if len(idx):
                np.add.at(dense, tuple(idx.T), np.asarray(act.values))
            act = dense
        np.testing.assert_allclose(np.asarray(act), exp, rtol=0, atol=1e-12, err_msg=name)
