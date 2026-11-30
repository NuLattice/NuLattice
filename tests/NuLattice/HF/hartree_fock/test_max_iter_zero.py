"""solve_HF with max_iter = 0 returns the initial state in the reference and in JAX: the energy of the
initial density, its natural orbitals (first A columns span the occupied space) and converged = False
(decided by Matthias, 2026-11-30; both codes raised UnboundLocalError before)."""

import numpy as np
import pytest

from NuLattice.HF.hartree_fock import init_density, solve_HF
from NuLattice._reference.HF import hartree_fock as reference_hf
from tests.helpers import hamiltonians, operators

L = 2


@pytest.fixture(scope="module")
def contact_case():
    """Contacts + 3NF for 4He at L = 2: lists, hole indices, number of states."""
    t, c, w = hamiltonians.contact_hamiltonian(L, -1.5, -1.0, 0.25)
    return t, c, w, hamiltonians.holes("ref_4He_gs", L), hamiltonians.nstat(L)


def test_reference_max_iter_zero_returns_initial_state(contact_case):
    """Reference: energy = HF_energy of the initial density, natural orbitals reproduce it, not converged."""
    t, c, w, holes, n = contact_case
    dens = reference_hf.init_density(n, holes)
    energy, vecs, converged = reference_hf.solve_HF(t, c, w, dens, max_iter=0)
    assert not converged
    assert energy == pytest.approx(reference_hf.HF_energy(t, c, w, dens), rel=1e-14)
    np.testing.assert_allclose(vecs.conj().T @ vecs, np.eye(n), atol=1e-12)
    occupied = vecs[:, : len(holes)]
    np.testing.assert_allclose(occupied @ occupied.conj().T, dens, atol=1e-12)


@pytest.mark.parametrize("keep_all_orbitals", [True, False])
@pytest.mark.parametrize("diagonalizer", ["dense", "davidson"])
def test_solve_HF_max_iter_zero_returns_initial_state(contact_case, diagonalizer, keep_all_orbitals):
    """JAX: same energy as the reference HF_energy of the initial density (rel 1e-12), natural orbitals
    whose first A columns reproduce the density, all n columns only if keep_all_orbitals, not converged."""
    t, c, w, holes, n = contact_case
    op1, op2, op3 = operators.jax_operators(t, c, w, n)
    energy, orbs, converged = solve_HF(op1, op2, op3, init_density(n, holes), max_iter=0,
                                       diagonalizer=diagonalizer, keep_all_orbitals=keep_all_orbitals)
    assert not converged
    expected = reference_hf.HF_energy(t, c, w, reference_hf.init_density(n, holes))
    assert float(np.real(energy)) == pytest.approx(expected, rel=1e-12)
    orbs = np.asarray(orbs)
    assert orbs.shape == (n, n if keep_all_orbitals else len(holes))
    occupied = orbs[:, : len(holes)]
    np.testing.assert_allclose(occupied @ occupied.conj().T, reference_hf.init_density(n, holes), atol=1e-12)
