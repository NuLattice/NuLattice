"""The restructure to the upstream layout changes no numbers: contact-case CCSD energies are
bit-identical to the cherry-picked JAX CCSD (acbc35b on the migration stack).

Values recorded at migration_step4_12 (0ceaf2b/6808227) with the same call, which works before
and after the restructure (positional arguments of get_norm_ordered_ham; common keywords of
ccsd_solver). He4 with 3NF stops early with the energy-only rule of that code (expected).
"""

import importlib

import pytest

from NuLattice.utils._jax_types import OneBodyOperator, ThreeBodyOperator, TwoBodyOperator
from tests.helpers import hamiltonians

jax_cc = importlib.import_module("NuLattice.CCM.coupled_cluster")
try:
    get_norm_ordered_ham = jax_cc.get_norm_ordered_ham
except AttributeError:  # layout of the cherry-picked code
    get_norm_ordered_ham = importlib.import_module("NuLattice.CCM.setup").get_norm_ordered_ham

RECORDED = {
    ("ref_4He_gs", 6.0): (-6.0, -5.554249370527687),
    ("ref_16O_gs", 6.0): (-24.0, -14.712967109033318),
    ("ref_4He_gs", None): (-30.0, -1.815107030442397),
}


@pytest.mark.parametrize("nucleus, w3", list(RECORDED), ids=["He4-3nf", "O16-3nf", "He4"])
def test_contact_energies_bit_identical(nucleus, w3):
    """E0 and E_corr equal the recorded values exactly (same code path, same inputs, CPU float64)."""
    tkin, contacts, three_body = hamiltonians.contact_hamiltonian(2, w3=w3)
    ops = (OneBodyOperator.from_list(tkin, 32), TwoBodyOperator.from_list(contacts, 32),
           ThreeBodyOperator.from_list(three_body, 32) if three_body else None)
    e0, fock, two_body = get_norm_ordered_ham(2, hamiltonians.reference_state(nucleus), *ops)
    e_corr, _, _ = jax_cc.ccsd_solver(fock, two_body, eps=1e-8, maxSteps=200, max_diis=10, mixing=0.5)
    assert (float(e0), float(e_corr)) == RECORDED[(nucleus, w3)]
