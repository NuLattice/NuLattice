"""solve_HF rejects a non-Hermitian Fock matrix instead of silently symmetrizing it (as _reference)."""

import jax.numpy as jnp
import pytest

from NuLattice.HF.hartree_fock import init_density, solve_HF
from NuLattice._reference.HF import hartree_fock as reference_hf
from tests.helpers import hamiltonians, operators

N, A = 8, 3


@pytest.fixture(scope="module")
def missing_partners():
    """Random complex two-body list keeping only <pq|V|rs> with (p,q) <= (r,s): Hermitian partners missing."""
    t, v, _ = hamiltonians.random_complex_hamiltonian(N, seed=5)
    v_half = [row for row in v if tuple(row[:2]) <= tuple(row[2:4])]
    return t, v_half


def test_reference_rejects_missing_partners(missing_partners):
    """Sanity check of the input: the reference raises for it."""
    t, v_half = missing_partners
    dens = reference_hf.init_density(N, list(range(A)), dtype=complex)
    with pytest.raises(ValueError, match="not Hermitian"):
        reference_hf.solve_HF(t, v_half, [], dens, max_iter=5)


@pytest.mark.parametrize("diagonalizer", ["dense", "davidson"])
def test_solve_HF_rejects_missing_partners(missing_partners, diagonalizer):
    """solve_HF raises ValueError for a two-body operator without its Hermitian partners."""
    t, v_half = missing_partners
    op1, op2, _ = operators.jax_operators(t, v_half, [], N)
    with pytest.raises(ValueError, match="not Hermitian"):
        solve_HF(op1, op2, None, init_density(N, list(range(A)), dtype=jnp.complex128),
                 max_iter=5, diagonalizer=diagonalizer)


def test_solve_HF_accepts_hermitian_input():
    """The complete (Hermitian) random Hamiltonian is accepted."""
    t, v, w = hamiltonians.random_complex_hamiltonian(N, seed=5)
    op1, op2, op3 = operators.jax_operators(t, v, w, N)
    solve_HF(op1, op2, op3, init_density(N, list(range(A)), dtype=jnp.complex128), max_iter=5)
