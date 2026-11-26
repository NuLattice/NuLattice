"""HF convergence criterion: summed change of the unmixed density, as in _reference.

The reference stops when sum|rho_new - rho_old| < eps, where rho_new is the unmixed
density from the Fock matrix of rho_old; this does not depend on the mixing.
"""

import re

import numpy as np
import pytest

from NuLattice.HF.hartree_fock import init_density, solve_HF
from NuLattice._reference.HF import hartree_fock as reference_hf


def _he4_density(small_hamiltonian):
    holes = [small_hamiltonian.basis.index(s) for s in [[0, 0, 0, 0, 0], [0, 0, 0, 1, 0], [0, 0, 0, 0, 1], [0, 0, 0, 1, 1]]]
    return holes


def _jax_density_changes(output):
    return [float(x) for x in re.findall(r"dRho=([-+0-9.eE]+)", output)]


def _reference_density_changes(output):
    return [float(x) for x in re.findall(r"Delta rho = ([-+0-9.eE]+)", output)]


@pytest.mark.parametrize("mix", [0.1, 0.5, 0.9])
def test_first_density_change_is_unmixed_and_matches_reference(small_hamiltonian, capsys, mix):
    """The density change of the first iteration does not depend on mix and equals the reference's.

    Tolerance rel 1e-6: the JAX verbose line prints dRho with 7 significant digits (.6e);
    a mix-scaled residual differs by the factor mix (0.1 ... 0.9).
    """
    holes = _he4_density(small_hamiltonian)
    solve_HF(*small_hamiltonian.operators, init_density(small_hamiltonian.nstat, holes),
             mix=mix, max_iter=1, verbose=True, diagonalizer="dense")
    jax_change = _jax_density_changes(capsys.readouterr().out)[0]
    reference_hf.solve_HF(*small_hamiltonian.legacy_operators,
                          reference_hf.init_density(small_hamiltonian.nstat, holes),
                          mix=mix, max_iter=1, verbose=True)
    reference_change = _reference_density_changes(capsys.readouterr().out)[0]
    assert jax_change == pytest.approx(reference_change, rel=1e-6)


@pytest.mark.parametrize("mix", [0.2, 0.7])
def test_iteration_count_matches_reference(small_hamiltonian, capsys, mix):
    """With the dense eigensolver, solve_HF needs as many iterations as the reference (He4, eps 1e-7)."""
    holes = _he4_density(small_hamiltonian)
    _, _, converged = solve_HF(*small_hamiltonian.operators, init_density(small_hamiltonian.nstat, holes),
                               mix=mix, eps=1e-7, max_iter=200, verbose=True, diagonalizer="dense")
    jax_iterations = len(_jax_density_changes(capsys.readouterr().out))
    _, _, reference_converged = reference_hf.solve_HF(
        *small_hamiltonian.legacy_operators, reference_hf.init_density(small_hamiltonian.nstat, holes),
        mix=mix, eps=1e-7, max_iter=200, verbose=True)
    reference_iterations = len(_reference_density_changes(capsys.readouterr().out))
    assert converged and reference_converged
    assert jax_iterations == reference_iterations


def test_converged_energy_independent_of_mix(small_hamiltonian):
    """He4 converged energies for mix 0.1, 0.5, 0.9 agree (abs 1e-8: stationary energy, eps 1e-9)."""
    holes = _he4_density(small_hamiltonian)
    energies = []
    for mix in (0.1, 0.5, 0.9):
        energy, _, converged = solve_HF(*small_hamiltonian.operators, init_density(small_hamiltonian.nstat, holes),
                                        mix=mix, eps=1e-9, max_iter=1000, diagonalizer="dense")
        assert converged
        energies.append(float(energy))
    assert np.ptp(energies) < 1e-8


def test_not_converged_within_max_iter(small_hamiltonian):
    """max_iter=1 returns an energy and converged=False."""
    holes = _he4_density(small_hamiltonian)
    energy, _, converged = solve_HF(*small_hamiltonian.operators, init_density(small_hamiltonian.nstat, holes),
                                    mix=0.5, eps=1e-12, max_iter=1)
    assert not converged
    assert np.isfinite(float(energy))
