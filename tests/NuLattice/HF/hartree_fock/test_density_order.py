"""HF with complex densities: independent Fock-space oracle and comparison with _reference.

Hamiltonian: random complex Hermitian T and V, real symmetric W on N=8 states, A=3
(tests.helpers.hamiltonians.random_complex_hamiltonian, seed 5).
"""

import jax.numpy as jnp
import numpy as np
import pytest

from NuLattice.HF import hartree_fock as jax_hf
from NuLattice._reference.HF import hartree_fock as reference_hf
from tests.helpers import fockspace, hamiltonians, operators

N, A = 8, 3
# Exact HF minima of this Hamiltonian (corrected reference solver, eps 1e-11; their
# determinants' exact Fock-space energies agree to 1e-10).
HF_MINIMUM = {"noW": -1.6638271470, "W": -1.7132876838}


@pytest.fixture(scope="module")
def complex_case():
    """Lists, JAX operators and exact Fock-space Hamiltonians (without / with W)."""
    t, v, w = hamiltonians.random_complex_hamiltonian(N, seed=5)
    op1, op2, op3 = operators.jax_operators(t, v, w, N)
    return {
        "lists": {"noW": (t, v, []), "W": (t, v, w)},
        "jax": {"noW": (op1, op2, None), "W": (op1, op2, op3)},
        "fock": {"noW": fockspace.fock_space_hamiltonian(N, A, t, v),
                 "W": fockspace.fock_space_hamiltonian(N, A, t, v, w)},
    }


def _random_hermitian_density(seed):
    """Random complex Hermitian (non-idempotent) density coupling all states."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N))
    return 0.25 * (x + x.conj().T)


@pytest.mark.parametrize("label", ["noW", "W"])
def test_hf_energy_equals_exact_determinant_energy(complex_case, label):
    """HF_energy of random complex determinants equals the exact <Phi|H|Phi>.

    Tolerance 1e-12: both are exact up to round-off.
    """
    rng = np.random.default_rng(0)
    for _ in range(5):
        orbitals, _ = np.linalg.qr(rng.standard_normal((N, A)) + 1j * rng.standard_normal((N, A)))
        exact = fockspace.determinant_energy(complex_case["fock"][label], orbitals)
        energy = jax_hf.HF_energy(*complex_case["jax"][label], jnp.asarray(orbitals @ orbitals.conj().T))
        assert float(np.real(energy)) == pytest.approx(exact, abs=1e-12)


@pytest.mark.parametrize("diagonalizer", ["dense", "davidson"])
@pytest.mark.parametrize("label", ["noW", "W"])
def test_solver_converges_to_exact_hf_minimum(complex_case, label, diagonalizer):
    """solve_HF reports the exact energy of its determinant, and that determinant is the HF minimum.

    Tolerance 1e-8: eps=1e-11 on the density; the minima are given to 10 digits.
    """
    density = jax_hf.init_density(N, list(range(A)), dtype=jnp.complex128)
    energy, orbitals, converged = jax_hf.solve_HF(
        *complex_case["jax"][label], density, mix=0.5, eps=1e-11, max_iter=2000, diagonalizer=diagonalizer
    )
    assert converged
    exact = fockspace.determinant_energy(complex_case["fock"][label], np.asarray(orbitals)[:, :A])
    assert float(np.real(energy)) == pytest.approx(exact, abs=1e-8)
    assert exact == pytest.approx(HF_MINIMUM[label], abs=1e-8)


def test_two_body_mean_field_matches_reference(complex_case):
    """make_HF_ham with only V equals the reference for a complex Hermitian density (tol 1e-12, short sums)."""
    t, v, _ = complex_case["lists"]["noW"]
    _, op2, _ = complex_case["jax"]["noW"]
    dens = _random_hermitian_density(1)
    expected = reference_hf.make_HF_ham([], v, [], dens)
    actual = jax_hf.make_HF_ham(None, op2, None, jnp.asarray(dens))
    np.testing.assert_allclose(np.asarray(actual), expected, rtol=0, atol=1e-12)


def test_three_body_mean_field_matches_reference(complex_case):
    """make_HF_ham with only W equals the reference for a complex Hermitian density (tol 1e-12, short sums)."""
    _, _, w = complex_case["lists"]["W"]
    _, _, op3 = complex_case["jax"]["W"]
    dens = _random_hermitian_density(2)
    expected = reference_hf.make_HF_ham([], [], w, dens)
    actual = jax_hf.make_HF_ham(None, None, op3, jnp.asarray(dens))
    np.testing.assert_allclose(np.asarray(actual), expected, rtol=0, atol=1e-12)


def test_make_HF_ham_keeps_complex_one_body_with_real_density(complex_case):
    """With complex T and a real density, make_HF_ham returns T itself, imaginary part included."""
    t, _, _ = complex_case["lists"]["noW"]
    op1, _, _ = complex_case["jax"]["noW"]
    dens = jax_hf.init_density(N, list(range(A)))
    expected = reference_hf.make_HF_ham(t, [], [], np.asarray(dens))
    actual = jax_hf.make_HF_ham(op1, None, None, dens)
    np.testing.assert_allclose(np.asarray(actual), expected, rtol=0, atol=1e-15)
