import numpy as np
import pytest

from NuLattice._reference.CCM import coupled_cluster as ccm
from tests.helpers import hamiltonians as ham

L = 2


def _dense(block, shape):
    """Dense array from a dense block or from a sparse [a, b, c, d, value] list (duplicates summed)."""
    if isinstance(block, np.ndarray):
        return block
    out = np.zeros(shape)
    for a, b, c, d, value in block:
        out[a, b, c, d] += value
    return out


@pytest.fixture(scope="module")
def he4_contacts():
    """He4, L=2, contacts (-9,-9): reference-state list and normal-ordered Hamiltonian (sparse)."""
    ref = ham.reference_state("ref_4He_gs")
    tkin, contacts, _ = ham.contact_hamiltonian(L)
    return ccm.get_norm_ordered_ham(L, ref, tkin, contacts, None, sparse=True)


def test_ccsd_solver_returns_last_iterate_on_nan(he4_contacts):
    """A NaN start makes ccsd_solver stop with 'nan error'; it returns (energy, t1, t2), not None."""
    _, fock, two_body = he4_contacts
    t1 = ccm.t1Init(fock[1], fock[0], fock[2], 0)
    result = ccm.ccsd_solver(fock, two_body, t1initial=np.full_like(t1, np.nan), maxSteps=5)
    assert result is not None
    energy, t1_out, t2_out = result
    assert np.isnan(energy)
    assert t1_out.shape == t1.shape


def test_ccsd_solver_returns_last_iterate_on_divergence(he4_contacts):
    """A divergent run (t2 start 1e3, no DIIS) stops at |E| > 1e10 and returns its last iterate.

    The returned energy must be the CCSD energy of the returned amplitudes (rtol 1e-12:
    the same sum evaluated twice).
    """
    _, fock, two_body = he4_contacts
    t2 = ccm.t2Init(fock[0], fock[2], two_body[2], 0)
    result = ccm.ccsd_solver(fock, two_body, t2initial=np.full_like(t2, 1e3), max_diis=0, maxSteps=60)
    assert result is not None
    energy, t1_out, t2_out = result
    assert abs(energy) > 1e10
    np.testing.assert_allclose(ccm.ccsd_energy(fock[1], two_body[2], t2_out, t1_out), energy, rtol=1e-12)


@pytest.mark.parametrize("nucleus", ["ref_4He_gs", "ref_3H_gs"])
def test_get_norm_ordered_ham_dense_equals_sparse_with_3nf(nucleus):
    """get_norm_ordered_ham with a 3NF gives the same E0, Fock and blocks for sparse=False and True.

    Tolerance 1e-12 abs: the same matrix elements summed, possibly in a different order.
    """
    ref = ham.reference_state(nucleus)
    tkin, contacts, three_body = ham.contact_hamiltonian(L, w3=6.0)
    e_s, fock_s, v_s = ccm.get_norm_ordered_ham(L, ref, tkin, contacts, three_body, sparse=True)
    e_d, fock_d, v_d = ccm.get_norm_ordered_ham(L, ref, tkin, contacts, three_body, sparse=False)
    pnum, hnum = fock_s[1].shape
    shapes = [(pnum,) * 4, (pnum, pnum, pnum, hnum)] + [v.shape for v in v_s[2:]]
    assert e_d == pytest.approx(e_s, abs=1e-12)
    for f_s, f_d in zip(fock_s, fock_d):
        np.testing.assert_allclose(f_d, f_s, rtol=0, atol=1e-12)
    for block_s, block_d, shape in zip(v_s, v_d, shapes):
        np.testing.assert_allclose(_dense(block_d, shape), _dense(block_s, shape), rtol=0, atol=1e-12)


def test_get_norm_ord_int_dense_equals_sparse_with_3nf():
    """get_norm_ord_int with a 3NF gives the same E0, Fock and blocks for sparse=False and True (He4, L=2).

    Tolerance 1e-12 abs: the same matrix elements summed, possibly in a different order.
    """
    ref = ham.reference_state("ref_4He_gs")
    e_s, fock_s, v_s = ccm.get_norm_ord_int(L, ref, -9.0, -9.0, str_3NF=6.0, sparse=True)
    e_d, fock_d, v_d = ccm.get_norm_ord_int(L, ref, -9.0, -9.0, str_3NF=6.0, sparse=False)
    pnum, hnum = fock_s[1].shape
    shapes = [(pnum,) * 4, (pnum, pnum, pnum, hnum)] + [v.shape for v in v_s[2:]]
    assert e_d == pytest.approx(e_s, abs=1e-12)
    for f_s, f_d in zip(fock_s, fock_d):
        np.testing.assert_allclose(f_d, f_s, rtol=0, atol=1e-12)
    for block_s, block_d, shape in zip(v_s, v_d, shapes):
        np.testing.assert_allclose(_dense(block_d, shape), _dense(block_s, shape), rtol=0, atol=1e-12)
