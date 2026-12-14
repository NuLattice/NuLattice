"""CCSD regression against committed example outputs (examples/reproduction_arxiv_2509.08771).

figure_5_CCSD_output.txt, L=3 (a = 2 fm, vT1 = vS1 = -8, w3 = 5.5, eps 1e-8, lattice reference
states): ground-state energies printed rounded to 0.01 MeV. Tolerance 0.005 MeV + 1e-9: the
printed rounding (a stop within eps of the fixed point does not move the second decimal).
"""

import numpy as np
import pytest

from NuLattice import lattice, references
from NuLattice.CCM import coupled_cluster as jax_cc

pytestmark = pytest.mark.large_lattice

FIGURE_5_L3 = {"ref_8Be_gs": -51.4, "ref_12C_gs": -74.23, "ref_16O_gs": -98.85}


@pytest.mark.parametrize("nucleus, printed", FIGURE_5_L3.items(), ids=list(FIGURE_5_L3))
def test_figure_5_ccsd_l3(nucleus, printed):
    """get_norm_ord_int + ccsd_solver reproduce the committed L=3 figure-5 energies."""
    e0, fock, two_body = jax_cc.get_norm_ord_int(3, getattr(references, nucleus), -8.0, -8.0, 5.5)
    e_corr, _, _ = jax_cc.ccsd_solver(fock, two_body, eps=1e-8)
    energy = float(np.real(e0 + e_corr)) * lattice.phys_unit(2.0)
    assert energy == pytest.approx(printed, abs=0.005 + 1e-9)
