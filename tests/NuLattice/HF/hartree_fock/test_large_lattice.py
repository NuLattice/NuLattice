"""Large-lattice regressions for example-derived Hartree-Fock interactions."""

import numpy as np
import pytest

from NuLattice import references
from NuLattice.HF.hartree_fock import HF_energy, init_density, make_HF_ham, solve_HF
from NuLattice._reference.HF import hartree_fock as reference_hf


pytestmark = pytest.mark.large_lattice


LARGE_CASES = ["interaction_2017_l3", "interaction_2016b_l4"]
NUCLEI = [("He4", references.ref_4He_gs), ("O16", references.ref_16O_gs)]


def density_for(case, reference):
    """Initialize a reference nucleus in a large-case basis."""

    holes = references.reference_to_holes(reference, case.basis)
    return init_density(case.nstat, list(holes), dtype=complex)


@pytest.mark.parametrize("fixture_name", LARGE_CASES)
@pytest.mark.parametrize(("nucleus", "reference"), NUCLEI)
def test_large_energy_and_fock_match_reference(request, fixture_name, nucleus, reference):
    """Match He4/O16 energies and Fock matrices for L=3 and L=4 models."""

    del nucleus
    case = request.getfixturevalue(fixture_name)
    density = density_for(case, reference)
    expected_energy = reference_hf.HF_energy(
        *case.legacy_operators, np.asarray(density)
    )
    expected_fock = reference_hf.make_HF_ham(
        *case.legacy_operators, np.asarray(density)
    )

    np.testing.assert_allclose(
        HF_energy(*case.operators, density), expected_energy, rtol=2e-11, atol=2e-9
    )
    np.testing.assert_allclose(
        make_HF_ham(*case.operators, density),
        expected_fock,
        rtol=2e-11,
        atol=2e-9,
    )


@pytest.mark.parametrize(
    ("fixture_name", "reference"),
    [
        ("interaction_2017_l3", references.ref_4He_gs),
        ("interaction_2016b_l4", references.ref_16O_gs),
    ],
)
def test_large_single_iteration_matches_reference(request, fixture_name, reference):
    """Match cost-appropriate nonconverged solver energies on both large models."""

    case = request.getfixturevalue(fixture_name)
    density = density_for(case, reference)
    actual_energy, orbitals, actual_converged = solve_HF(
        *case.operators,
        density,
        mix=0.7,
        eps=1e-8,
        max_iter=1,
        diagonalizer="dense",
    )
    expected_energy, _, expected_converged = reference_hf.solve_HF(
        *case.legacy_operators,
        np.asarray(density),
        mix=0.7,
        eps=1e-8,
        max_iter=1,
    )

    np.testing.assert_allclose(actual_energy, expected_energy, rtol=2e-11, atol=2e-9)
    np.testing.assert_allclose(
        np.asarray(orbitals).conj().T @ np.asarray(orbitals),
        np.eye(case.nstat),
        atol=2e-9,
    )
    assert actual_converged is expected_converged is False


@pytest.mark.parametrize("fixture_name", LARGE_CASES)
def test_large_fock_eigenspace_is_stationary(request, fixture_name):
    """The solver's converged He4 density commutes with its own Fock matrix and is its aufbau state.

    Tolerance 1e-5 on [F(rho), rho]: the solver stops at sum|rho_new - rho_old| < 1e-8 and
    |F| is O(100) MeV; idempotency and trace are exact up to round-off.
    """

    case = request.getfixturevalue(fixture_name)
    _, orbitals, converged = solve_HF(
        *case.operators, density_for(case, references.ref_4He_gs), mix=0.7, eps=1e-8, max_iter=500,
        keep_all_orbitals=False,
    )
    assert converged
    occupied = np.asarray(orbitals)[:, :4]
    density = occupied @ occupied.conj().T
    fock = np.asarray(make_HF_ham(*case.operators, density))
    commutator = fock @ density - density @ fock
    _, eigenvectors = np.linalg.eigh(fock)
    aufbau = eigenvectors[:, :4] @ eigenvectors[:, :4].conj().T

    np.testing.assert_allclose(commutator, 0.0, rtol=0.0, atol=1e-5)
    np.testing.assert_allclose(density @ density, density, atol=2e-10)
    np.testing.assert_allclose(np.trace(density), 4.0, atol=2e-10)
    np.testing.assert_allclose(aufbau, density, atol=1e-5)
