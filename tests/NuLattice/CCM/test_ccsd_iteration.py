"""One CCSD amplitude iteration (t1Iter, t2Iter) from identical inputs: JAX vs _reference.

Random, properly symmetric blocks (P=6 particles, H=3 holes) are fed one block at a time,
so every diagram is isolated; the reference is evaluated on its dense and its sparse path.
Tolerance 1e-12 abs: one contraction pass over O(1) numbers.
"""

import numpy as np
import pytest

from NuLattice.CCM import coupled_cluster as jax_cc
from NuLattice._reference.CCM import ccDgrams as reference_dgrams
from NuLattice._reference.CCM import coupled_cluster as reference_cc
from tests.helpers import ccsd

P, H = 6, 3


def _random_inputs(seed=7, dtype=float):
    """Random antisymmetric/Hermitian blocks, Fock matrices with a gap, and amplitudes."""
    rng = np.random.default_rng(seed)

    def r(*shape):
        x = 0.3 * rng.standard_normal(shape)
        if dtype is complex:
            x = x + 0.3j * rng.standard_normal(shape)
        return x

    def herm(x, axes):
        return 0.5 * (x + np.conj(x.transpose(axes)))

    v_pppp = r(P, P, P, P); v_pppp -= v_pppp.transpose(1, 0, 2, 3); v_pppp -= v_pppp.transpose(0, 1, 3, 2)
    v_pppp = herm(v_pppp, (2, 3, 0, 1))
    v_ppph = r(P, P, P, H); v_ppph -= v_ppph.transpose(1, 0, 2, 3)
    v_pphh = r(P, P, H, H); v_pphh -= v_pphh.transpose(1, 0, 2, 3); v_pphh -= v_pphh.transpose(0, 1, 3, 2)
    v_phph = herm(r(P, H, P, H), (2, 3, 0, 1))
    v_phhh = r(P, H, H, H); v_phhh -= v_phhh.transpose(0, 1, 3, 2)
    v_hhhh = r(H, H, H, H); v_hhhh -= v_hhhh.transpose(1, 0, 2, 3); v_hhhh -= v_hhhh.transpose(0, 1, 3, 2)
    v_hhhh = herm(v_hhhh, (2, 3, 0, 1))
    f_pp = herm(r(P, P), (1, 0)) + np.diag(5.0 + np.arange(P))
    f_hh = herm(r(H, H), (1, 0)) - np.diag(5.0 + np.arange(H))
    f_ph = r(P, H)
    t1 = r(P, H)
    t2 = r(P, P, H, H); t2 -= t2.transpose(1, 0, 2, 3); t2 -= t2.transpose(0, 1, 3, 2)
    blocks = dict(zip(ccsd.BLOCKS, [v_pppp, v_ppph, v_pphh, v_phph, v_phhh, v_hhhh]))
    return blocks, (f_pp, f_ph, f_hh), t1, t2


VARIANTS = [(b, t1z) for b in ["all"] + ccsd.BLOCKS for t1z in (False, True)]
IDS = [f"{b}-{'t1=0' if z else 't1'}" for b, z in VARIANTS]


def _variant(blocks, t1, which, t1_zero):
    chosen = {k: (v if which in ("all", k) else np.zeros_like(v)) for k, v in blocks.items()}
    return chosen, (np.zeros_like(t1) if t1_zero else t1)


def _reference(chosen, fock, t1, t2):
    f_pp, f_ph, f_hh = fock
    b = chosen
    dense1 = reference_cc.t1Iter(t1.copy(), t2.copy(), f_ph.copy(), f_pp.copy(), f_hh.copy(), b["v_phph"], b["v_phhh"],
                                 b["v_pphh"], b["v_ppph"], sparse=False, dtype=t2.dtype)
    dense2 = reference_cc.t2Iter(t1.copy(), t2.copy(), f_ph.copy(), f_hh.copy(), f_pp.copy(), b["v_pppp"], b["v_phph"],
                                 b["v_phhh"], b["v_pphh"], b["v_ppph"], b["v_hhhh"], sparse=False, dtype=t2.dtype)
    v_ppph_results = reference_dgrams.v_ppph_dgrams(ccsd.dense_to_list(b["v_ppph"]), t1.copy(), t2.copy(), dtype=t2.dtype)
    sparse1 = reference_cc.t1Iter(t1.copy(), t2.copy(), f_ph.copy(), f_pp.copy(), f_hh.copy(), b["v_phph"], b["v_phhh"],
                                  b["v_pphh"], v_ppph_results, sparse=True, dtype=t2.dtype)
    sparse2 = reference_cc.t2Iter(t1.copy(), t2.copy(), f_ph.copy(), f_hh.copy(), f_pp.copy(),
                                  ccsd.dense_to_list(b["v_pppp"]), b["v_phph"], b["v_phhh"], b["v_pphh"], v_ppph_results,
                                  b["v_hhhh"], sparse=True, dtype=t2.dtype)
    return (dense1, dense2), (sparse1, sparse2)


def _jax(chosen, fock, t1, t2):
    f_pp, f_ph, f_hh = fock
    b = chosen
    new1 = jax_cc.t1Iter(t1, t2, f_ph, f_pp, f_hh, b["v_phph"], b["v_phhh"], b["v_pphh"], ccsd.coo(b["v_ppph"]))
    new2 = jax_cc.t2Iter(t1, t2, f_ph, f_hh, f_pp, ccsd.coo(b["v_pppp"]), b["v_phph"], b["v_phhh"], b["v_pphh"],
                         ccsd.coo(b["v_ppph"]), b["v_hhhh"])
    return np.asarray(new1), np.asarray(new2)


@pytest.fixture(scope="module")
def real_inputs():
    return _random_inputs()


def test_reference_dense_and_sparse_paths_agree(real_inputs):
    """Sanity check of the oracle: the reference dense and sparse paths agree (all blocks, atol 1e-12)."""
    blocks, fock, t1, t2 = real_inputs
    dense, sparse = _reference(blocks, fock, t1, t2)
    np.testing.assert_allclose(dense[0], sparse[0], rtol=0, atol=1e-12)
    np.testing.assert_allclose(dense[1], sparse[1], rtol=0, atol=1e-12)


@pytest.mark.parametrize("which, t1_zero", VARIANTS, ids=IDS)
def test_t1Iter_t2Iter_match_reference(real_inputs, which, t1_zero):
    """t1Iter and t2Iter equal the reference dense path for each block alone, with and without t1."""
    blocks, fock, t1, t2 = real_inputs
    chosen, t1v = _variant(blocks, t1, which, t1_zero)
    (exp1, exp2), _ = _reference(chosen, fock, t1v, t2)
    act1, act2 = _jax(chosen, fock, t1v, t2)
    np.testing.assert_allclose(act1, exp1, rtol=0, atol=1e-12, err_msg="t1")
    np.testing.assert_allclose(act2, exp2, rtol=0, atol=1e-12, err_msg="t2")


def test_t2Iter_keeps_antisymmetry(real_inputs):
    """The JAX t2 update is antisymmetric in (ab) and in (ij) (atol 1e-13)."""
    blocks, fock, t1, t2 = real_inputs
    _, new2 = _jax(blocks, fock, t1, t2)
    np.testing.assert_allclose(new2, -new2.transpose(1, 0, 2, 3), rtol=0, atol=1e-13)
    np.testing.assert_allclose(new2, -new2.transpose(0, 1, 3, 2), rtol=0, atol=1e-13)


def test_ccsd_energy_matches_reference(real_inputs):
    """ccsd_energy equals the reference for the same amplitudes (rel 1e-13)."""
    blocks, fock, t1, t2 = real_inputs
    expected = reference_cc.ccsd_energy(fock[1], blocks["v_pphh"], t2, t1)
    actual = jax_cc.ccsd_energy(fock[1], blocks["v_pphh"], t2, t1)
    assert complex(actual) == pytest.approx(complex(expected), rel=1e-13)


@pytest.mark.parametrize("which", ["all"] + ccsd.BLOCKS)
def test_t1Iter_t2Iter_match_reference_complex(which):
    """Complex Hermitian blocks: t1Iter and t2Iter equal the reference dense path (conjugate placement)."""
    blocks, fock, t1, t2 = _random_inputs(seed=11, dtype=complex)
    chosen, t1v = _variant(blocks, t1, which, False)
    (exp1, exp2), _ = _reference(chosen, fock, t1v, t2)
    act1, act2 = _jax(chosen, fock, t1v, t2)
    np.testing.assert_allclose(act1, exp1, rtol=0, atol=1e-12, err_msg="t1")
    np.testing.assert_allclose(act2, exp2, rtol=0, atol=1e-12, err_msg="t2")


def test_ccsd_energy_matches_reference_complex():
    """Complex Hermitian blocks: ccsd_energy equals the reference (conjugated f_ph, v_pphh; rel 1e-13)."""
    blocks, fock, t1, t2 = _random_inputs(seed=11, dtype=complex)
    expected = reference_cc.ccsd_energy(fock[1], blocks["v_pphh"], t2, t1)
    actual = jax_cc.ccsd_energy(fock[1], blocks["v_pphh"], t2, t1)
    assert complex(actual) == pytest.approx(complex(expected), rel=1e-13)
