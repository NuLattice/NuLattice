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


@pytest.mark.parametrize("diagonalizer", ["dense", "davidson"])
def test_solve_HF_rejects_non_hermitian_density(diagonalizer):
    """A non-Hermitian initial density (one off-diagonal element without its partner) raises ValueError."""
    t, v, w = hamiltonians.random_complex_hamiltonian(N, seed=5)
    op1, op2, op3 = operators.jax_operators(t, v, w, N)
    dens = init_density(N, list(range(A)), dtype=jnp.complex128).at[0, 4].add(1e-3j)
    with pytest.raises(ValueError, match="not Hermitian"):
        solve_HF(op1, op2, op3, dens, max_iter=5, diagonalizer=diagonalizer)


def test_iteration_has_no_full_size_hermiticity_temporaries():
    """The compiled Davidson HF iteration at n = 512 needs less than 4.5 n^2 doubles of XLA temp memory (CPU
    backend estimate, also on GPU nodes), i.e.
    the hermiticity check does not build the full Fock matrix and its adjoint in every iteration (about
    5.1 n^2 with such a check; 3.2 n^2 without it with the Davidson preconditioner, 4.1 n^2 without it and
    without the preconditioner; Davidson HF of O16 at L = 20 has to fit one GCD)."""
    import jax

    from NuLattice.HF import hartree_fock as hf

    try:
        cpu = jax.devices("cpu")[0]  # the CPU estimate also on GPU nodes (inputs committed to the CPU)
    except RuntimeError:
        pytest.skip("CPU backend not available")
    n, npart = 512, 16
    on_cpu = lambda shape, dtype=jnp.float64: jax.device_put(jnp.zeros(shape, dtype=dtype), cpu)
    square = on_cpu((n, n))
    args = (square, square, on_cpu((1000, 4), jnp.int32), on_cpu(1000), on_cpu((1000, 6), jnp.int32), on_cpu(1000),
            npart, 0.7, on_cpu((n, npart)), "davidson", 10)
    temp = hf._iterate_hf_equations.lower(*args).compile().memory_analysis().temp_size_in_bytes
    assert temp < 4.5 * 8 * n * n, f"temp = {temp / (8 * n * n):.2f} n^2 doubles"


def test_solve_HF_accepts_all_zero_operator_list():
    """A three-body list whose stored elements are all zero (cE = 0 switches the 3NF off) is Hermitian:
    solve_HF accepts it and gives the energy without a three-body operator (rel 1e-12)."""
    from NuLattice._reference import lattice as ref_lat

    L = 2
    n = hamiltonians.nstat(L)
    t, c, _ = hamiltonians.contact_hamiltonian(L, -1.5, -1.0)
    w_zero = ref_lat.NNNcontact(0.0, ref_lat.get_lattice(L), L)
    assert w_zero and all(row[6] == 0.0 for row in w_zero)
    op1, op2, op3 = operators.jax_operators(t, c, w_zero, n)
    dens = init_density(n, hamiltonians.holes("ref_4He_gs", L))
    e_zero, _, ok_zero = solve_HF(op1, op2, op3, dens, eps=1e-10, max_iter=200)
    e_none, _, ok_none = solve_HF(op1, op2, None, dens, eps=1e-10, max_iter=200)
    assert ok_zero and ok_none
    assert float(e_zero) == pytest.approx(float(e_none), rel=1e-12)
