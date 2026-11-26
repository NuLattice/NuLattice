"""Shared pieces of the CCSD comparison tests (reference numpy CCSD vs JAX CCSD).

Both sides get the same legacy lists (tests.helpers.hamiltonians); the JAX side receives
them as operator objects. Sparse blocks (reference lists [a,b,c,d,v], JAX TwoBodyOperator
with local indices, duplicates summed) are compared as dense arrays.
"""

import itertools

import numpy as np

from NuLattice._reference import lattice as ref_lat
from NuLattice._reference import references as ref_refs
from NuLattice._reference.CCM import coupled_cluster as reference_cc
from tests.helpers import hamiltonians
from tests.helpers.operators import jax_operators

BLOCKS = ["v_pppp", "v_ppph", "v_pphh", "v_phph", "v_phhh", "v_hhhh"]


def to_dense(block, shape):
    """Dense array from a dense block, a reference [a,b,c,d,v] list or a JAX TwoBodyOperator (local indices)."""
    if hasattr(block, "indices") and hasattr(block, "values"):
        out = np.zeros(shape, dtype=np.result_type(np.asarray(block.values).dtype, np.float64))
        idx = np.asarray(block.indices)
        if len(idx):
            np.add.at(out, tuple(idx.T), np.asarray(block.values))
        return out
    if isinstance(block, list):
        dtype = complex if any(isinstance(row[-1], complex) or np.iscomplexobj(row[-1]) for row in block) else float
        out = np.zeros(shape, dtype=dtype)
        for *idx, value in block:
            out[tuple(int(i) for i in idx)] += value
        return out
    return np.asarray(block)


def block_shapes(pnum, hnum):
    """Shapes of v_pppp, v_ppph, v_pphh, v_phph, v_phhh, v_hhhh."""
    p, h = pnum, hnum
    return [(p, p, p, p), (p, p, p, h), (p, p, h, h), (p, h, p, h), (p, h, h, h), (h, h, h, h)]


def coo(arr):
    """(indices.T, values) of the nonzeros of a dense rank-4 array: the sparse format of t1Iter/t2Iter."""
    idx = np.argwhere(arr != 0)
    if len(idx) == 0:
        return (np.zeros((4, 0), dtype=np.int32), np.zeros(0, dtype=arr.dtype))
    return (idx.T.astype(np.int32), arr[tuple(idx.T)])


def dense_to_list(arr):
    """Reference sparse list [a,b,c,d,v] of the nonzeros of a dense rank-4 array."""
    idx = np.argwhere(arr != 0)
    return [[*map(int, i), arr[tuple(i)]] for i in idx]


def case_lists(case, L=2):
    """Legacy lists (tkin, v, w) of a named Hamiltonian: contact, contact3nf, smeared, smeared_ope."""
    if case == "contact":
        tkin, v, _ = hamiltonians.contact_hamiltonian(L)
        return tkin, v, None
    if case == "contact3nf":
        return hamiltonians.contact_hamiltonian(L, w3=6.0)
    if case == "smeared":
        tkin, v = hamiltonians.smeared_hamiltonian(L)
        return tkin, v, None
    if case == "smeared_ope":
        tkin, v = hamiltonians.smeared_hamiltonian(L, ope=True)
        return tkin, v, None
    raise ValueError(case)


def deuteron_exact(tkin, v_list, L=2):
    """Lowest eigenvalue of H in the (Sz, Tz) sector of ref_2H_gs (A=2: CCSD is exact there)."""
    basis = ref_lat.get_sp_basis(L)
    holes = ref_refs.reference_to_holes(ref_refs.ref_2H_gs, basis)
    sz = lambda s: sum(basis[p][4] for p in s)
    tz = lambda s: sum(basis[p][3] for p in s)
    target = (sz(holes), tz(holes))
    pairs = [s for s in itertools.combinations(range(len(basis)), 2) if (sz(s), tz(s)) == target]
    index = {s: i for i, s in enumerate(pairs)}
    h = np.zeros((len(pairs), len(pairs)), dtype=complex)
    for p, q, val in tkin:
        for j, (a, b) in enumerate(pairs):
            for pos, other in ((0, b), (1, a)):
                if (a, b)[pos] != q or p == other:
                    continue
                new = (p, other) if pos == 0 else (other, p)
                sign = 1
                if new[0] > new[1]:
                    new, sign = (new[1], new[0]), -1
                if new in index:
                    h[index[new], j] += sign * val
    for p, q, r, s, val in v_list:
        if (r, s) in index and (p, q) in index:
            h[index[(p, q)], index[(r, s)]] += val
    assert np.allclose(h, h.conj().T, atol=1e-10)
    return float(np.linalg.eigvalsh(h)[0])
