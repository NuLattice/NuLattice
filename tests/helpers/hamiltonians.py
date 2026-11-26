"""Test Hamiltonians built with the numpy reference modules.

Both implementations under test receive the same legacy lists, so a difference
in their results cannot come from the input construction.
"""

import functools
import itertools
import os
import pathlib
import pickle
import subprocess
import sys

import numpy as np

from NuLattice._reference import constants_NLEFT as nleft
from NuLattice._reference import lattice as lat
from NuLattice._reference import references as refs
from NuLattice._reference.operators import one_body_operators as obo
from NuLattice._reference.operators import two_body_operators as tbo

# NLEFT-style smeared contact: a = 1/100 MeV^-1, sL = sNL = 0.08, c0 = -0.185/a.
SMEARED_A_LAT = 1.0 / 100.0
SMEARED_S = 0.08
SMEARED_C0 = -0.185 / SMEARED_A_LAT
REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


def nstat(L):
    """Number of single-particle states on an L^3 lattice (spin and isospin 2 each)."""
    return 4 * L**3


def reference_state(name):
    """Reference state list (e.g. "ref_4He_gs") from NuLattice._reference.references."""
    return getattr(refs, name)


def holes(name, L):
    """Hole indices of a reference state on an L^3 lattice, in reference-state order."""
    return list(refs.reference_to_holes(reference_state(name), lat.get_sp_basis(L)))


def contact_hamiltonian(L, vT1=-9.0, vS1=-9.0, w3=None):
    """Lattice kinetic energy, on-site contacts (vT1, vS1) and optional NNN 3-body contact w3, as lists."""
    lattice = lat.get_lattice(L)
    tkin = lat.Tkin(lattice, L)
    contacts = lat.contacts(vT1, vS1, lattice, L)
    three_body = lat.NNNcontact(w3, lattice, L) if w3 else None
    return tkin, contacts, three_body


def _smeared_lists(L, ope):
    """Build the smeared (+OPE) lists in this process (forks worker processes)."""
    lattice = lat.get_lattice(L)
    tkin = obo.tKin(L, 3, SMEARED_A_LAT, mass=nleft.mass)
    v = tbo.shortRangeV_2body(lattice, L, SMEARED_S, SMEARED_S, SMEARED_C0)
    if ope:
        v = v + tbo.onePionEx(L, 0.7, SMEARED_A_LAT, lattice, g_A=1.287, f_pi=nleft.f_pi, m_pi_0=nleft.m_pi_0)
    return tkin, tbo.sparse_to_list_2body(v, L)


@functools.lru_cache(maxsize=None)
def _smeared_cached(L, ope):
    code = (
        "import pickle, sys\n"
        "from tests.helpers.hamiltonians import _smeared_lists\n"
        f"pickle.dump(_smeared_lists({L}, {ope}), sys.stdout.buffer)\n"
    )
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [str(REPO_ROOT), os.environ.get("PYTHONPATH")])))
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, cwd=REPO_ROOT, env=env, check=True)
    return pickle.loads(result.stdout)


def smeared_hamiltonian(L, ope=False):
    """Kinetic energy (tKin, Nk=3) and smeared contact (+ one-pion exchange if ope; complex), as lists.

    Built in a fresh interpreter: the operator builders fork worker processes, which can
    deadlock once JAX has started its threads in the test process.
    """
    tkin, v = _smeared_cached(L, bool(ope))
    return list(tkin), list(v)


def random_complex_hamiltonian(n=8, seed=5):
    """Random Hermitian complex T and V and real symmetric W on n states, as lists.

    Each antisymmetric element is listed once with i1<i2 (<i3) for ket and bra;
    T gets a spread diagonal so the lowest orbitals are well separated.
    """
    rng = np.random.default_rng(seed)
    t = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    t = 0.5 * (t + t.conj().T) + np.diag(np.arange(n))
    pairs = list(itertools.combinations(range(n), 2))
    trips = list(itertools.combinations(range(n), 3))
    v = 0.5 * (rng.standard_normal((len(pairs),) * 2) + 1j * rng.standard_normal((len(pairs),) * 2))
    v = 0.5 * (v + v.conj().T)
    w = 0.2 * rng.standard_normal((len(trips),) * 2)
    w = 0.5 * (w + w.T)
    t_list = [[p, q, complex(t[p, q])] for p in range(n) for q in range(n)]
    v_list = [[*pairs[i], *pairs[j], complex(v[i, j])] for i in range(len(pairs)) for j in range(len(pairs))]
    w_list = [[*trips[i], *trips[j], float(w[i, j])] for i in range(len(trips)) for j in range(len(trips))]
    return t_list, v_list, w_list
