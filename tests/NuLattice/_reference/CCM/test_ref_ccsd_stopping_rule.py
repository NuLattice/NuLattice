import inspect

import pytest

from NuLattice._reference.CCM import coupled_cluster as ccm
from tests.helpers import hamiltonians as ham

L = 2

# O16, L=2, contacts (-9,-9) + NNN 6.0, NO2B, sparse, mixing 0.5, max_diis 4:
# amplitude-converged energy from eps=1e-12, eps_t=1e-10 (fix/ccsd-stopping-rule 073103b,
# 70 steps). The energy-only rule with eps=1e-8 stops at -14.712952979476 (error 1.4e-5).
O16_E_STAR = -14.712967187972

# He4, L=2, contacts (-9,-9) + NNN 6.0, default solver parameters, before and after the
# stopping-rule change (22 steps both): full CCSD and CCS energies.
HE4_E_CCSD = -5.554252444042
HE4_E_CCS = -5.546884558094


def _normal_ordered(nucleus):
    ref = ham.reference_state(nucleus)
    tkin, contacts, three_body = ham.contact_hamiltonian(L, w3=6.0)
    return ccm.get_norm_ordered_ham(L, ref, tkin, contacts, three_body, sparse=True)


def test_ccsd_solver_has_eps_t_keyword():
    """ccsd_solver takes eps_t (default 1e-8) as its last parameter, after dtype."""
    params = list(inspect.signature(ccm.ccsd_solver).parameters.values())
    assert params[-1].name == "eps_t"
    assert params[-2].name == "dtype"
    assert params[-1].default == 1e-8


def test_ccsd_solver_does_not_stop_early_o16():
    """O16 L=2 (mixing 0.5, max_diis 4, eps 1e-8): converged energy within 1e-6 of E*.

    Tolerance 1e-6: with eps_t = 1e-8 the remaining error is 3.9e-7 here; the energy-only
    rule leaves 1.4e-5.
    """
    _, fock, two_body = _normal_ordered("ref_16O_gs")
    energy, _, _ = ccm.ccsd_solver(fock, two_body, eps=1e-8, mixing=0.5, max_diis=4)
    assert energy == pytest.approx(O16_E_STAR, abs=1e-6)


@pytest.mark.parametrize("ccs, expected", [(False, HE4_E_CCSD), (True, HE4_E_CCS)], ids=["ccsd", "ccs"])
def test_ccsd_solver_default_results_unchanged_he4(capsys, ccs, expected):
    """He4 L=2 with default parameters converges to the same energy (rel 1e-8: the solver's eps)."""
    _, fock, two_body = _normal_ordered("ref_4He_gs")
    energy, _, _ = ccm.ccsd_solver(fock, two_body, ccs=ccs, verbose=True)
    assert "Energy found in" in capsys.readouterr().out
    assert energy == pytest.approx(expected, rel=1e-8)
