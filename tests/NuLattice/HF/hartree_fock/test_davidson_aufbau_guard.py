"""Davidson HF must not report convergence to a determinant that is not the aufbau state of its Fock matrix."""

import warnings

import numpy as np
import pytest

from NuLattice.HF.hartree_fock import init_density, make_HF_ham, solve_HF
from NuLattice import references

H3 = references.ref_3H_gs


def _holes(case, ref):
    return [case.basis.index(s) for s in ref]


@pytest.mark.parametrize("keep_all_orbitals", [True, False])
def test_davidson_trap_is_not_reported_as_converged(small_hamiltonian, keep_all_orbitals):
    """3H on the suite Hamiltonian (mix 0.7, eps 1e-7): Davidson ends in a non-aufbau determinant.

    The solver must warn and return converged=False instead of converged=True.
    """
    density = init_density(small_hamiltonian.nstat, _holes(small_hamiltonian, H3))
    with pytest.warns(UserWarning, match="aufbau"):
        _, orbitals, converged = solve_HF(*small_hamiltonian.operators, density, mix=0.7, eps=1e-7, max_iter=100,
                                          diagonalizer="davidson", keep_all_orbitals=keep_all_orbitals)
    assert not converged
    if not keep_all_orbitals:
        # premise: the Davidson determinant leaves a lower Fock level empty (energy sum above aufbau)
        occupied = np.asarray(orbitals)
        rho = occupied @ occupied.conj().T
        fock = np.asarray(make_HF_ham(*small_hamiltonian.operators, rho))
        assert np.real(np.trace(fock @ rho)) - np.linalg.eigvalsh(fock)[:3].sum() > 0.1


@pytest.mark.parametrize("nucleus", ["ref_2H_gs", "ref_3H_gs", "ref_6Li_gs"])
def test_davidson_degenerate_fermi_level_still_converges(small_hamiltonian, nucleus):
    """Kinetic energy only (degenerate levels at the Fermi surface): a tied lowest-A state is accepted.

    Dense and Davidson both converge without warning to the same energy (abs 1e-8, eps 1e-9).
    """
    op1 = small_hamiltonian.operators[0]
    density = init_density(small_hamiltonian.nstat, _holes(small_hamiltonian, getattr(references, nucleus)))
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        energy, _, converged = solve_HF(op1, None, None, density, mix=0.7, eps=1e-9, max_iter=500,
                                        diagonalizer="davidson", keep_all_orbitals=False)
    dense_energy, _, dense_converged = solve_HF(op1, None, None, density, mix=0.7, eps=1e-9, max_iter=500,
                                                diagonalizer="dense")
    assert converged and dense_converged
    assert float(energy) == pytest.approx(float(dense_energy), abs=1e-8)


@pytest.mark.parametrize("keep_all_orbitals", [True, False])
@pytest.mark.parametrize("nucleus", ["ref_4He_gs", "ref_16O_gs"])
def test_davidson_physical_cases_still_converge(small_hamiltonian, nucleus, keep_all_orbitals):
    """He4/O16 (contacts + 3NF): Davidson converges without warning to the dense-solver energy.

    Tolerance 1e-8: both stop at eps=1e-9 on the density; the energy is stationary.
    """
    density = init_density(small_hamiltonian.nstat, _holes(small_hamiltonian, getattr(references, nucleus)))
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        energy, _, converged = solve_HF(*small_hamiltonian.operators, density, mix=0.7, eps=1e-9, max_iter=500,
                                        diagonalizer="davidson", keep_all_orbitals=keep_all_orbitals)
    dense_energy, _, dense_converged = solve_HF(*small_hamiltonian.operators, density, mix=0.7, eps=1e-9,
                                                max_iter=500, diagonalizer="dense")
    assert converged and dense_converged
    assert float(energy) == pytest.approx(float(dense_energy), abs=1e-8)


def test_davidson_complex_ope_case_still_converges():
    """He4 L=2, smeared contact + one-pion exchange (complex): Davidson converges without warning to the dense energy.

    Tolerance 1e-8: both stop at eps=1e-9 on the density; the energy is stationary.
    """
    import jax.numpy as jnp
    from tests.helpers import hamiltonians, operators

    tkin, v = hamiltonians.smeared_hamiltonian(2, ope=True)
    ops = operators.jax_operators(tkin, v, [], hamiltonians.nstat(2))
    density = init_density(hamiltonians.nstat(2), hamiltonians.holes("ref_4He_gs", 2), dtype=jnp.complex128)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        energy, _, converged = solve_HF(*ops, density, mix=0.7, eps=1e-9, max_iter=500, diagonalizer="davidson")
    dense_energy, _, dense_converged = solve_HF(*ops, density, mix=0.7, eps=1e-9, max_iter=500, diagonalizer="dense")
    assert converged and dense_converged
    assert float(energy) == pytest.approx(float(dense_energy), abs=1e-8)


@pytest.mark.parametrize("keep_all_orbitals", [True, False])
def test_davidson_trap_without_check_returns_the_davidson_result(small_hamiltonian, keep_all_orbitals):
    """3H trap with check_aufbau=False: no warning, converged=True, the guarded run's energy and occupied space.

    Both runs take the same iterations; only the check after the loop differs. Tolerances (energy abs 1e-10,
    occupied projector abs 1e-8) only allow for nondeterministic reductions on GPUs. The occupied space is
    compared for the Davidson orbitals (keep_all_orbitals=False).
    """
    density = init_density(small_hamiltonian.nstat, _holes(small_hamiltonian, H3))
    kw = dict(mix=0.7, eps=1e-7, max_iter=100, diagonalizer="davidson", keep_all_orbitals=keep_all_orbitals)
    with pytest.warns(UserWarning, match="aufbau"):
        guarded_energy, guarded_orbitals, _ = solve_HF(*small_hamiltonian.operators, density, **kw)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        energy, orbitals, converged = solve_HF(*small_hamiltonian.operators, density, check_aufbau=False, **kw)
    assert converged
    assert float(energy) == pytest.approx(float(guarded_energy), abs=1e-10)
    if not keep_all_orbitals:
        projector = lambda c: np.asarray(c) @ np.asarray(c).conj().T
        np.testing.assert_allclose(projector(orbitals), projector(guarded_orbitals), rtol=0, atol=1e-8)


@pytest.mark.parametrize("check_aufbau, eager_builds", [(True, 1), (False, 0)])
def test_check_aufbau_false_builds_no_full_fock_matrix(small_hamiltonian, monkeypatch, check_aufbau, eager_builds):
    """Davidson He4, keep_all_orbitals=False: the full Fock matrix is built after the loop only for the check.

    Counts calls of _build_full_fock_matrix with concrete arrays (calls inside the jitted iteration see tracers).
    """
    import jax
    from NuLattice.HF import hartree_fock

    build, calls = hartree_fock._build_full_fock_matrix, []

    def counting_build(h1, fock_2b, fock_3b):
        if not isinstance(h1, jax.core.Tracer):
            calls.append(h1.shape)
        return build(h1, fock_2b, fock_3b)

    monkeypatch.setattr(hartree_fock, "_build_full_fock_matrix", counting_build)
    density = init_density(small_hamiltonian.nstat, _holes(small_hamiltonian, references.ref_4He_gs))
    _, _, converged = solve_HF(*small_hamiltonian.operators, density, mix=0.7, eps=1e-9, max_iter=500,
                               diagonalizer="davidson", keep_all_orbitals=False, check_aufbau=check_aufbau)
    assert converged
    assert len(calls) == eager_builds
