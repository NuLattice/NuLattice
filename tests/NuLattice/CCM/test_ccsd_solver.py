"""CCSD solver: independent deuteron oracle, iteration-by-iteration and end-to-end parity with _reference,
and the reference solver semantics (initial amplitudes, stopping rule, divergence path, CCS, return type).
"""

import re

import jax
import numpy as np
import pytest

from NuLattice.CCM import coupled_cluster as jax_cc
from NuLattice._reference.CCM import coupled_cluster as reference_cc
from tests.helpers import ccsd, hamiltonians
from tests.helpers.operators import jax_operators

L = 2
NSTAT = hamiltonians.nstat(L)
STEP = re.compile(r"Step (\d+): \(?([-+0-9.eE]+)")
# O16 L=2 contacts + NNN 6.0, mixing 0.5, max_diis 4: amplitude-converged reference energy
# (eps 1e-12, eps_t 1e-10; fix/ccsd-stopping-rule 073103b). Energy-only stopping misses it by 1.4e-5.
O16_E_STAR = -14.712967187972


def _hams(case, nucleus):
    """(reference normal-ordered Hamiltonian, JAX normal-ordered Hamiltonian) for the same lists."""
    tkin, v, w = ccsd.case_lists(case, L)
    ref = hamiltonians.reference_state(nucleus)
    dtype = complex if case == "smeared_ope" else None
    reference = reference_cc.get_norm_ordered_ham(L, ref, tkin, v, w, sparse=True, dtype=dtype)
    jax_ham = jax_cc.get_norm_ordered_ham(L, ref, *jax_operators(tkin, v, w or [], NSTAT))
    return reference, jax_ham


def _energies(output):
    return {int(k): float(e) for k, e in STEP.findall(output)}


@pytest.mark.parametrize("case", ["contact", "smeared"])
def test_deuteron_equals_exact_diagonalization(case):
    """A=2: CCSD is exact; refEn + E_corr equals the lowest eigenvalue in the deuteron sector (abs 1e-8)."""
    tkin, v, _ = ccsd.case_lists(case, L)
    exact = ccsd.deuteron_exact(tkin, v, L)
    e0, fock, two_body = jax_cc.get_norm_ordered_ham(L, hamiltonians.reference_state("ref_2H_gs"),
                                                     *jax_operators(tkin, v, [], NSTAT))
    e_corr, _, _ = jax_cc.ccsd_solver(fock, two_body, eps=1e-12, maxSteps=500, delta=0.5)
    assert float(np.real(e0 + e_corr)) == pytest.approx(exact, abs=1e-8)


ITER_SETTINGS = [(0.5, 4), (0.5, 10), (0.3, 4), (0.7, 10)]


@pytest.mark.parametrize("mixing, max_diis", ITER_SETTINGS, ids=[f"mix{m}-diis{d}" for m, d in ITER_SETTINGS])
@pytest.mark.parametrize("case", ["contact3nf", "smeared"])
def test_energy_per_iteration_matches_reference(capsys, case, mixing, max_diis):
    """He4: the energies of steps 0..12 equal the reference's (rel 1e-10: same algorithm, float64, CPU).
    With max_diis = 10 only steps 0..10 are compared: from the first extrapolation with ten stored
    vectors (step 11) the DIIS matrix has condition ~1e14 and amplifies round-off (CC-17)."""
    (_, f_r, v_r), (_, f_j, v_j) = _hams(case, "ref_4He_gs")
    reference_cc.ccsd_solver(f_r, v_r, eps=0.0, eps_t=0.0, maxSteps=12, max_diis=max_diis, mixing=mixing,
                             verbose=True, sparse=True)
    expected = _energies(capsys.readouterr().out)
    jax_cc.ccsd_solver(f_j, v_j, eps=0.0, eps_t=0.0, maxSteps=12, max_diis=max_diis, mixing=mixing, verbose=True)
    actual = _energies(capsys.readouterr().out)
    assert sorted(expected) == list(range(13))
    for step in range(11 if max_diis == 10 else 13):
        assert actual.get(step) == pytest.approx(expected[step], rel=1e-10), f"step {step}"


END_TO_END = [("contact", "ref_4He_gs"), ("contact3nf", "ref_4He_gs"), ("contact3nf", "ref_16O_gs"),
              ("smeared", "ref_4He_gs"), ("smeared", "ref_16O_gs"), ("smeared_ope", "ref_4He_gs")]


@pytest.mark.parametrize("case, nucleus", END_TO_END, ids=[f"{c}-{n}" for c, n in END_TO_END])
def test_converged_energy_and_amplitudes_match_reference(case, nucleus):
    """Converged E_corr (rel 1e-8) and amplitudes (atol 1e-7) equal the reference; both stop at eps 1e-10, eps_t 1e-9."""
    (_, f_r, v_r), (_, f_j, v_j) = _hams(case, nucleus)
    dtype = complex if case == "smeared_ope" else None
    e_r, t1_r, t2_r = reference_cc.ccsd_solver(f_r, v_r, eps=1e-10, eps_t=1e-9, maxSteps=500, sparse=True, dtype=dtype)
    e_j, t1_j, t2_j = jax_cc.ccsd_solver(f_j, v_j, eps=1e-10, eps_t=1e-9, maxSteps=500)
    assert complex(e_j) == pytest.approx(complex(e_r), rel=1e-8)
    np.testing.assert_allclose(np.asarray(t1_j), t1_r, rtol=0, atol=1e-7)
    np.testing.assert_allclose(np.asarray(t2_j), t2_r, rtol=0, atol=1e-7)


def test_stopping_rule_eps_t_o16():
    """O16 contacts+3NF, mixing 0.5, max_diis 4, eps 1e-8: converged energy within 1e-6 of E* (eps_t default 1e-8)."""
    _, (_, fock, two_body) = _hams("contact3nf", "ref_16O_gs")
    energy, _, _ = jax_cc.ccsd_solver(fock, two_body, eps=1e-8, mixing=0.5, max_diis=4)
    assert float(energy) == pytest.approx(O16_E_STAR, abs=1e-6)


@pytest.mark.parametrize("given", ["t1", "t2", "both"])
def test_initial_amplitudes_are_used(capsys, given):
    """t1initial/t2initial set the starting amplitudes: step 0 is the CCSD energy of the given amplitudes
    (the other one from the perturbative guess), as in the reference (rel 1e-12)."""
    (_, f_r, v_r), (_, f_j, v_j) = _hams("smeared", "ref_4He_gs")
    _, t1c, t2c = reference_cc.ccsd_solver(f_r, v_r, eps=1e-8, maxSteps=500, sparse=True)
    kwargs = {"t1initial": t1c if given in ("t1", "both") else None,
              "t2initial": t2c if given in ("t2", "both") else None}
    reference_cc.ccsd_solver(f_r, v_r, eps=0.0, eps_t=0.0, maxSteps=1, verbose=True, sparse=True,
                             **{k: (None if v is None else v.copy()) for k, v in kwargs.items()})
    expected = _energies(capsys.readouterr().out)
    jax_cc.ccsd_solver(f_j, v_j, eps=0.0, eps_t=0.0, maxSteps=1, verbose=True, **kwargs)
    actual = _energies(capsys.readouterr().out)
    for step in (0, 1):
        assert actual.get(step) == pytest.approx(expected[step], rel=1e-12), f"step {step}"


def test_ccs_matches_reference():
    """ccs=True (singles only) converges to the reference CCS energy (rel 1e-8), He4 smeared."""
    (_, f_r, v_r), (_, f_j, v_j) = _hams("smeared", "ref_4He_gs")
    e_r, _, _ = reference_cc.ccsd_solver(f_r, v_r, eps=1e-10, eps_t=1e-9, sparse=True, ccs=True)
    e_j, _, t2_j = jax_cc.ccsd_solver(f_j, v_j, eps=1e-10, eps_t=1e-9, ccs=True)
    assert float(e_j) == pytest.approx(float(e_r), rel=1e-8)
    assert not np.any(np.asarray(t2_j))


@pytest.mark.parametrize("path", ["nan", "divergent"])
def test_divergence_returns_last_iterate(capsys, path):
    """NaN start and divergent start return (energy, t1, t2): energy is the CCSD energy of the returned amplitudes;
    the solver does not claim to have reached the maximum number of iterations."""
    _, (_, fock, two_body) = _hams("contact", "ref_4He_gs")
    t1 = jax_cc.t1Init(fock[1], fock[0], fock[2], 0)
    t2 = jax_cc.t2Init(fock[0], fock[2], two_body[2], 0)
    if path == "nan":
        result = jax_cc.ccsd_solver(fock, two_body, t1initial=np.full(t1.shape, np.nan), maxSteps=5)
        assert np.isnan(float(result[0]))
    else:
        result = jax_cc.ccsd_solver(fock, two_body, t2initial=np.full(t2.shape, 1e3), max_diis=0, maxSteps=60)
        energy, t1_out, t2_out = result
        assert abs(float(energy)) > 1e10
        assert float(jax_cc.ccsd_energy(fock[1], two_body[2], t2_out, t1_out)) == pytest.approx(float(energy), rel=1e-12)
    assert "Max iterations reached" not in capsys.readouterr().out


@pytest.mark.parametrize("max_steps", [500, 3], ids=["converged", "max_steps"])
def test_energy_is_returned_as_array(max_steps):
    """The returned energy is a JAX array on every exit path (the reference returns a numpy scalar, not float)."""
    _, (_, fock, two_body) = _hams("contact", "ref_4He_gs")
    energy, _, _ = jax_cc.ccsd_solver(fock, two_body, maxSteps=max_steps)
    assert isinstance(energy, jax.Array)


def _phase_transformed(tkin, v, seed=3):
    """Random single-particle phases: T_pq e^{i(phi_p - phi_q)}, V_pqrs e^{i(phi_p + phi_q - phi_r - phi_s)}.
    The result is complex Hermitian with the spectrum of (tkin, v)."""
    phase = np.exp(1j * np.random.default_rng(seed).uniform(0.0, 2.0 * np.pi, NSTAT))
    t = [[p, q, complex(val) * phase[p] * np.conj(phase[q])] for p, q, val in tkin]
    w = [[p, q, r, s, complex(val) * phase[p] * phase[q] * np.conj(phase[r] * phase[s])] for p, q, r, s, val in v]
    return t, w


def test_deuteron_complex_equals_exact_diagonalization():
    """Smeared contact with random single-particle phases (complex Hermitian H with complex amplitudes,
    same spectrum as the real smeared case): refEn + E_corr equals exact diagonalization (abs 1e-8).
    The smeared + one-pion-exchange deuteron converges in neither code (CC-18)."""
    tkin, v, _ = ccsd.case_lists("smeared", L)
    tkin, v = _phase_transformed(tkin, v)
    assert max(abs(complex(row[4]).imag) for row in v) > 0.1
    exact = ccsd.deuteron_exact(tkin, v, L)
    e0, fock, two_body = jax_cc.get_norm_ordered_ham(L, hamiltonians.reference_state("ref_2H_gs"),
                                                     *jax_operators(tkin, v, [], NSTAT))
    e_corr, _, _ = jax_cc.ccsd_solver(fock, two_body, eps=1e-12, maxSteps=500, delta=0.5)
    assert complex(e0 + e_corr).real == pytest.approx(exact, abs=1e-8)
    assert abs(complex(e0 + e_corr).imag) < 1e-8


def test_iteration_count_matches_reference(capsys):
    """He4, contacts (-40,-40): |E_corr| = 0.40 < 1, where |dE|/|E| and |dE|/max(1,|E|) stop at
    different steps (28 vs 26); no DIIS and eps_t = inf isolate the energy criterion. Same number of
    steps as the reference."""
    tkin, contacts, _ = hamiltonians.contact_hamiltonian(L, -40.0, -40.0)
    ref = hamiltonians.reference_state("ref_4He_gs")
    _, f_r, v_r = reference_cc.get_norm_ordered_ham(L, ref, tkin, contacts, None, sparse=True)
    _, f_j, v_j = jax_cc.get_norm_ordered_ham(L, ref, *jax_operators(tkin, contacts, [], NSTAT))
    kwargs = dict(eps=1e-8, eps_t=np.inf, maxSteps=500, max_diis=0, verbose=True)
    reference_cc.ccsd_solver(f_r, v_r, sparse=True, **kwargs)
    expected = max(_energies(capsys.readouterr().out))
    jax_cc.ccsd_solver(f_j, v_j, **kwargs)
    actual = max(_energies(capsys.readouterr().out))
    assert actual == expected


def test_energy_per_iteration_matches_reference_complex(capsys):
    """Genuinely complex Hermitian blocks (P=6, H=3), max_diis 4: the energies of steps 0..12 (two DIIS
    extrapolations) equal the reference's (abs 1e-10: same algorithm, float64, CPU)."""
    from NuLattice.utils._jax_types import TwoBodyOperator
    from tests.NuLattice.CCM.test_ccsd_iteration import _random_inputs

    blocks, fock, _, _ = _random_inputs(seed=11, dtype=complex)
    two_body = [blocks[k] for k in ccsd.BLOCKS]
    reference_cc.ccsd_solver(list(fock), [b.copy() for b in two_body], eps=0.0, eps_t=0.0, maxSteps=12, max_diis=4,
                             verbose=True, sparse=False, dtype=complex)
    expected = re.findall(r"Step (\d+): \(?([-+0-9.eEj()]+)", capsys.readouterr().out)
    ops = [TwoBodyOperator(ccsd.coo(two_body[i])[0].T, ccsd.coo(two_body[i])[1], 9) for i in (0, 1)]
    jax_cc.ccsd_solver(list(fock), ops + two_body[2:], eps=0.0, eps_t=0.0, maxSteps=12, max_diis=4, verbose=True)
    actual = re.findall(r"Step (\d+): \(?([-+0-9.eEj()]+)", capsys.readouterr().out)
    assert len(expected) == len(actual) == 13
    for (k, e), (_, a) in zip(expected, actual):
        assert complex(a.strip("()")) == pytest.approx(complex(e.strip("()")), abs=1e-10), f"step {k}"
