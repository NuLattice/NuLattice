"""Exact Fock-space oracle for small Hamiltonians given as legacy lists.

H = sum T[p,q] a+_p a_q + sum_{stored} V^{pq}_{rs} a+_p a+_q a_s a_r
    + sum_{stored} W^{ijk}_{lmn} a+_i a+_j a+_k a_n a_m a_l,
with each antisymmetric two- and three-body element stored once (i1<i2(<i3)).
The exact expectation value <Phi|H|Phi> of a Slater determinant does not use
any Hartree-Fock contraction, so it checks HF energies independently.
"""

import itertools

import numpy as np


def _apply(ops, state):
    """Apply creation/annihilation ops [(mode, dagger), ...] (rightmost first) to a bit-string state."""
    sign = 1
    for mode, dagger in reversed(ops):
        occupied = (state >> mode) & 1
        if dagger == occupied:
            return 0, None
        sign *= (-1) ** bin(state & ((1 << mode) - 1)).count("1")
        state ^= 1 << mode
    return sign, state


def fock_space_hamiltonian(n, a, t_list, v_list, w_list=()):
    """Dense H in the basis of all a-particle determinants of n modes (combinations order)."""
    states = [sum(1 << p for p in occ) for occ in itertools.combinations(range(n), a)]
    index = {s: i for i, s in enumerate(states)}
    terms = [([(int(p), 1), (int(q), 0)], val) for p, q, val in t_list]
    terms += [([(int(p), 1), (int(q), 1), (int(s), 0), (int(r), 0)], val) for p, q, r, s, val in v_list]
    terms += [([(int(i), 1), (int(j), 1), (int(k), 1), (int(nn), 0), (int(m), 0), (int(l), 0)], val)
              for i, j, k, l, m, nn, val in w_list]
    h = np.zeros((len(states), len(states)), dtype=complex)
    for ops, val in terms:
        for col, s in enumerate(states):
            sign, out = _apply(ops, s)
            if out is not None:
                h[index[out], col] += sign * val
    return h


def slater_coefficients(orbitals):
    """Amplitudes of c+_1...c+_a|0> (c+_i = sum_p C[p,i] a+_p) in the combinations basis."""
    n, a = orbitals.shape
    return np.array([np.linalg.det(orbitals[list(occ), :]) for occ in itertools.combinations(range(n), a)])


def determinant_energy(h, orbitals):
    """Exact <Phi|H|Phi>/<Phi|Phi> for the determinant of the columns of orbitals."""
    phi = slater_coefficients(orbitals)
    return float(np.real(phi.conj() @ h @ phi) / np.real(phi.conj() @ phi))
