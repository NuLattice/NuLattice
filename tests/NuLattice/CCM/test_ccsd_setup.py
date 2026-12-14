"""CCSD setup (interaction blocks, Fock matrices, reference energy, normal ordering): JAX vs _reference.

Both sides get identical legacy lists; the reference runs its dense path (sparse=False),
JAX sparse blocks are densified. Cases exercise every block: on-site contacts on closed
shells (only v_pppp, v_hhhh), partially filled references (mixed pairs on one site), and a
non-local smeared contact (all blocks nonzero).
"""

import numpy as np
import pytest

from NuLattice.CCM import coupled_cluster as jax_cc
from NuLattice._reference import lattice as ref_lat
from NuLattice._reference.CCM import coupled_cluster as reference_cc
from NuLattice.utils._jax_types import OneBodyOperator, TwoBodyOperator
from tests.helpers import ccsd, hamiltonians
from tests.helpers.operators import jax_operators

L = 2
NSTAT = hamiltonians.nstat(L)
SETUP_CASES = [
    ("contact", "ref_4He_gs"), ("contact", "ref_16O_gs"), ("contact", "ref_6Li_gs"), ("contact", "ref_3H_gs"),
    ("smeared", "ref_4He_gs"), ("smeared", "ref_16O_gs"), ("smeared", "ref_2H_gs"),
]
NO_CASES = [
    ("contact", "ref_4He_gs"), ("contact", "ref_16O_gs"),
    ("contact3nf", "ref_4He_gs"), ("contact3nf", "ref_16O_gs"), ("contact3nf", "ref_3H_gs"), ("contact3nf", "ref_6Li_gs"),
    ("smeared", "ref_4He_gs"), ("smeared", "ref_16O_gs"), ("smeared", "ref_2H_gs"),
    ("smeared_ope", "ref_4He_gs"),
]


def _ids(cases):
    return [f"{c}-{n}" for c, n in cases]


def _spaces(nucleus):
    hole, part = ref_lat.states2PHSpace(hamiltonians.reference_state(nucleus), L)
    return part, hole


@pytest.mark.parametrize("case, nucleus", SETUP_CASES, ids=_ids(SETUP_CASES))
def test_get_all_interactions_matches_reference(case, nucleus):
    """All six two-body blocks equal the reference elementwise (atol 1e-13: data movement and signs only)."""
    tkin, v, _ = ccsd.case_lists(case, L)
    part, hole = _spaces(nucleus)
    expected = reference_cc.get_all_interactions(part, hole, v, sparse=False)
    actual = jax_cc.get_all_interactions(part, hole, TwoBodyOperator.from_list(v, NSTAT))
    for name, exp, act, shape in zip(ccsd.BLOCKS, expected, actual, ccsd.block_shapes(len(part), len(hole))):
        np.testing.assert_allclose(ccsd.to_dense(act, shape), exp, rtol=0, atol=1e-13, err_msg=name)


@pytest.mark.parametrize("case, nucleus", SETUP_CASES, ids=_ids(SETUP_CASES))
def test_get_fock_matrices_and_ref_energy_match_reference(case, nucleus):
    """Fock blocks and reference energy from identical (reference) two-body blocks (atol 1e-12: short sums)."""
    tkin, v, _ = ccsd.case_lists(case, L)
    part, hole = _spaces(nucleus)
    blocks = reference_cc.get_all_interactions(part, hole, v, sparse=False)
    expected = reference_cc.get_fock_matrices(part, hole, tkin, blocks[3], blocks[4], blocks[5])
    actual = jax_cc.get_fock_matrices(part, hole, OneBodyOperator.from_list(tkin, NSTAT), blocks[3], blocks[4], blocks[5])
    for name, exp, act in zip(["f_pp", "f_ph", "f_hh"], expected, actual):
        np.testing.assert_allclose(np.asarray(act), exp, rtol=0, atol=1e-12, err_msg=name)
    e_ref = reference_cc.get_ref_energy(expected[2], blocks[5])
    assert float(np.real(jax_cc.get_ref_energy(expected[2], blocks[5]))) == pytest.approx(float(np.real(e_ref)), abs=1e-12)


@pytest.mark.parametrize("case, nucleus", NO_CASES, ids=_ids(NO_CASES))
def test_get_norm_ordered_ham_matches_reference(case, nucleus):
    """Normal-ordered Hamiltonian (E0, Fock, all blocks; NO2B with 3NF) equals the reference (atol 1e-12)."""
    tkin, v, w = ccsd.case_lists(case, L)
    ref = hamiltonians.reference_state(nucleus)
    dtype = complex if case == "smeared_ope" else None  # the reference needs dtype=complex for complex input
    e_exp, fock_exp, v_exp = reference_cc.get_norm_ordered_ham(L, ref, tkin, v, w, sparse=False, dtype=dtype)
    e_act, fock_act, v_act = jax_cc.get_norm_ordered_ham(L, ref, *jax_operators(tkin, v, w or [], NSTAT))
    pnum, hnum = fock_exp[1].shape
    assert complex(e_act) == pytest.approx(complex(e_exp), abs=1e-12)
    for name, exp, act in zip(["f_pp", "f_ph", "f_hh"], fock_exp, fock_act):
        np.testing.assert_allclose(np.asarray(act), exp, rtol=0, atol=1e-12, err_msg=name)
    for name, exp, act, shape in zip(ccsd.BLOCKS, v_exp, v_act, ccsd.block_shapes(pnum, hnum)):
        np.testing.assert_allclose(ccsd.to_dense(act, shape), ccsd.to_dense(exp, shape), rtol=0, atol=1e-12, err_msg=name)


def test_get_norm_ord_int_matches_reference():
    """get_norm_ord_int (lattice contacts + NNN 3NF, He4) equals the reference (atol 1e-12)."""
    ref = hamiltonians.reference_state("ref_4He_gs")
    e_exp, fock_exp, v_exp = reference_cc.get_norm_ord_int(L, ref, -9.0, -9.0, str_3NF=6.0, sparse=False)
    e_act, fock_act, v_act = jax_cc.get_norm_ord_int(L, ref, -9.0, -9.0, 6.0)
    pnum, hnum = fock_exp[1].shape
    assert float(np.real(e_act)) == pytest.approx(float(np.real(e_exp)), abs=1e-12)
    for exp, act in zip(fock_exp, fock_act):
        np.testing.assert_allclose(np.asarray(act), exp, rtol=0, atol=1e-12)
    for name, exp, act, shape in zip(ccsd.BLOCKS, v_exp, v_act, ccsd.block_shapes(pnum, hnum)):
        np.testing.assert_allclose(ccsd.to_dense(act, shape), ccsd.to_dense(exp, shape), rtol=0, atol=1e-12, err_msg=name)


@pytest.mark.parametrize("kind", ["highest_state_absent", "empty"])
def test_get_all_interactions_edge_cases_match_reference(kind):
    """Interactions that never touch the highest state, or are empty, give the reference blocks."""
    _, v, _ = ccsd.case_lists("contact", L)
    if kind == "highest_state_absent":
        v = [row for row in v if NSTAT - 1 not in row[:4]]
    else:
        v = []
    part, hole = _spaces("ref_4He_gs")
    expected = reference_cc.get_all_interactions(part, hole, v, sparse=False)
    actual = jax_cc.get_all_interactions(part, hole, TwoBodyOperator.from_list(v, NSTAT))
    for name, exp, act, shape in zip(ccsd.BLOCKS, expected, actual, ccsd.block_shapes(len(part), len(hole))):
        np.testing.assert_allclose(ccsd.to_dense(act, shape), exp, rtol=0, atol=1e-13, err_msg=name)
