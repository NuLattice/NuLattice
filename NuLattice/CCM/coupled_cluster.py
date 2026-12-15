"""
Provides functions for setting up the coupled cluster equations on the lattice and solving for them
"""
__authors__   =  ["Thomas Papenbrock", "Maxwell Rothman", "Ben Johnson", "Vivek Booshan"]
__credits__   =  ["Thomas Papenbrock", "Maxwell Rothman", "Ben Johnson", "Vivek Booshan"]
__copyright__ = "(c) Thomas Papenbrock and Maxwell Rothman and Ben Johnson and Vivek Booshan"
__license__   = "BSD-3-Clause"
__date__      = "2025-09-03"

# TODO: shard or cast diis logic to cpu
from typing import Optional
from collections import deque

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P, NamedSharding

from NuLattice.utils._jax_types import ShardingManager
from typing import Tuple, List
from functools import partial
import numpy as np
from jax.lax import with_sharding_constraint

import NuLattice.lattice as lat
from NuLattice.utils._jax_types import (
    OneBodyOperator,
    TwoBodyOperator,
    ThreeBodyOperator,
)

from . import three_body_utils as tbu
from .ccDgrams import (
    add_AB,
    add_IJ,
    add_AB_IJ,
    cond_sharding_constraint,
    t2_X,
    t2_H2_ppph,
    t2_H2_pppp,
    t2_final_step,
    t2_H2_dense_part1,
    t2_H2_dense_part2,
    t2_H2_dense_part3,
)


def get_fock_matrices(
    part: int,
    hole: int,
    myTkin: OneBodyOperator,
    v_phph: jnp.array,
    v_phhh: jnp.array,
    v_hhhh: jnp.array,
    dtype=None,
) -> Tuple[jnp.array, jnp.array, jnp.array]:
    """
    constructs fock matrices from one-body interaction and rank-4 tensors of two-body force

    :param part:    list of particle indices
    :type part:     list[int]
    :param hole:    list of hole indices
    :type hole:     list[int]
    :param myTkin:  one-body operator
    :type myTkin:   OneBodyOperator
    :param v_phph:  two body interaction matrix V^{ai}_{bj}
    :type v_phph:   numpy array
    :param v_phhh:  two body interaction matrix V^{ai}_{jk}
    :type v_phhh:   numpy array
    :param v_hhhh:  two body interaction matrix V^{ij}_{kl}
    :type v_hhhh:   numpy array
    :param dtype:   Optional; dtype of the one-body part, dtype of v_phph if None
    :type dtype:    dtype
    :return:        Fock matrices f_pp, f_ph, f_hh
    :rtype:         jax.Array, jax.Array, jax.Array
    """
    pnum = len(part)
    hnum = len(hole)
    n_states = pnum + hnum
    dtype = v_phph.dtype if dtype is None else dtype

    h_dense = jnp.zeros((n_states, n_states), dtype=dtype)
    p = myTkin.indices[:, 0]
    q = myTkin.indices[:, 1]
    tkin_values = myTkin.values

    # JAX scatter add
    h_dense = h_dense.at[p, q].add(tkin_values)

    p_idx = jnp.array(part, dtype=jnp.int32)
    h_idx = jnp.array(hole, dtype=jnp.int32)

    f_pp = h_dense[p_idx[:, None], p_idx]
    f_ph = h_dense[p_idx[:, None], h_idx]
    f_hh = h_dense[h_idx[:, None], h_idx]

    f_pp += jnp.einsum("aibi->ab", jax.device_put(v_phph))  # one device copy; jnp.einsum on the numpy block makes two under jax 0.7.1
    f_ph += jnp.einsum("aibi->ab", v_phhh)
    f_hh += jnp.einsum("aibi->ab", v_hhhh)

    return f_pp, f_ph, f_hh


def get_all_interactions(part, hole, mycontact, dtype=None):
    """
    This routine takes the relatively small number of two-body matrix elements in mycontact
    and sorts them into the four-indexed interaction tensors. It also anti-symmetrizes the latter
    when in and out indices run over the same set of particle/hole indices.

    :param part:        list of particle-space indices
    :type part:         list[int]
    :param hole:        list of hole-space indices
    :type hole:         list[int]
    :param mycontact:   two-body operator
    :type mycontact:    TwoBodyOperator
    :param dtype:       Optional; dtype of the matrix elements, dtype of the values of mycontact if None
    :type dtype:        dtype
    :return:            Two body matrices v_pppp, v_ppph, v_pphh, v_phph, v_phhh, v_hhhh; v_pppp and v_ppph
                        as sparse operators, the others as rank-four tensors
    :rtype:             TwoBodyOperator, TwoBodyOperator, numpy array, numpy array, numpy array, numpy array
    """
    part, hole = np.array(part), np.array(hole)
    pnum, hnum = len(part), len(hole)
    nstat = pnum + hnum
    
    all_indices = np.array(mycontact.indices, dtype=np.int32)

    is_p = np.zeros(nstat, dtype=bool)
    is_p[part] = True
    
    local_map = np.zeros(nstat, dtype=np.int32)
    local_map[part] = np.arange(pnum)
    local_map[hole] = np.arange(hnum)

    # Pairs are stored with i1<i2 by global index, so a hole-particle pair can be stored
    # hole-first; swap it to (p,h) with one sign flip per swapped pair, as the reference does
    vals = np.array(mycontact.values, dtype=dtype)
    dtype = vals.dtype  # blocks follow the values (complex stays complex)
    for first, second in ((0, 1), (2, 3)):
        swap = ~is_p[all_indices[:, first]] & is_p[all_indices[:, second]]
        all_indices[np.ix_(swap, [first, second])] = all_indices[np.ix_(swap, [second, first])]
        vals[swap] = -vals[swap]

    # Particle = 1, Hole = 0
    # e.g., PPHH -> 1100 = 12
    p_bits = is_p[all_indices].astype(np.int32)
    sector_scores = p_bits @ np.array([8, 4, 2, 1])
    
    local_idx = local_map[all_indices]

    # NOTE: will eventually get big for large enough L / atom
    v_pphh = np.zeros((pnum, pnum, hnum, hnum), dtype=dtype)
    v_phph = np.zeros((pnum, hnum, pnum, hnum), dtype=dtype)
    v_phhh = np.zeros((pnum, hnum, hnum, hnum), dtype=dtype)
    v_hhhh = np.zeros((hnum, hnum, hnum, hnum), dtype=dtype)
    
    def add_at_sector(target, score, sign_flip=None):
        mask = (sector_scores == score)
        if not np.any(mask):
            return
        
        m_idx = local_idx[mask]
        m_val = vals[mask]
        
        a, b, c, d = m_idx[:, 0], m_idx[:, 1], m_idx[:, 2], m_idx[:, 3]
        
        np.add.at(target, (a, b, c, d), m_val)
        if sign_flip == "ket":
            np.add.at(target, (b, a, c, d), -m_val)
        elif sign_flip == "bra":
            np.add.at(target, (a, b, d, c), -m_val)
        elif sign_flip == "both":
            np.add.at(target, (b, a, c, d), -m_val)
            np.add.at(target, (a, b, d, c), -m_val)
            np.add.at(target, (b, a, d, c), m_val)

    add_at_sector(v_pphh, 12,"both") # 1100 (PPHH)
    add_at_sector(v_phph, 10)        # 1010 (PHPH)
    add_at_sector(v_phhh, 8, "bra")  # 1000 (PHHH)
    add_at_sector(v_hhhh, 0, "both") # 0000 (HHHH)

    def get_sparse_soa(score, flip_ket=False):
        mask = (sector_scores == score)
        if not np.any(mask):
            return TwoBodyOperator(np.empty((0, 4), dtype=np.int32), np.empty(0), nstat)
        
        m_idx = local_idx[mask]
        m_val = vals[mask]
        
        if flip_ket:
            # Concat (a,b,c,d) with (b,a,c,d) and flip sign
            idx = np.concatenate([m_idx, m_idx[:, [1, 0, 2, 3]]])
            v = np.concatenate([m_val, -m_val])
        else: # PPPP Full anti-sym
            idx = np.concatenate([
                m_idx,                  # abcd
                m_idx[:, [1, 0, 2, 3]], # bacd (-)
                m_idx[:, [0, 1, 3, 2]], # abdc (-)
                m_idx[:, [1, 0, 3, 2]]  # badc (+)
            ])
            v = np.concatenate([m_val, -m_val, -m_val, m_val])
            
        return TwoBodyOperator(idx, v, nstat)

    v_pppp = get_sparse_soa(15) # 1111
    v_ppph = get_sparse_soa(14, flip_ket=True) # 1110

    return v_pppp, v_ppph, v_pphh, v_phph, v_phhh, v_hhhh

@jax.jit
def ccsd_energy(f_ph, v_pphh, t2, t1):
    """
    Calculate the CCSD correlation energy.

    This function computes the electronic correlation energy contribution 
    from the singles (T1) and doubles (T2) amplitudes using the standard 
    Coupled Cluster energy expression.

    Parameters
    ----------
    f_ph : jax.Array
        The particle-hole block of the Fock matrix. Shape: (v, o).
    v_pphh : jax.Array
        The particle-particle-hole-hole block of the interaction potential. 
        Shape: (v, v, o, o).
    t2 : jax.Array
        The current doubles amplitudes. Shape: (v, v, o, o).
    t1 : jax.Array
        The current singles amplitudes. Shape: (v, o).

    Returns
    -------
    jax.Array
        The scalar correlation energy value.

    Notes
    -----
    The energy is calculated as:

    - e1: f_{ai} * t_{ai} (Singles contribution)
    - e2: 0.25 * v_{abij} * t_{abij} (Doubles contribution)
    - e3: 0.5 * v_{abij} * t_{ai} * t_{bj} (Singles-coupling contribution)
    """
    e_1 = jnp.einsum("ai,ai->", jnp.conj(f_ph), t1)
    e_2 = 0.25 * jnp.einsum("abij,abij->", jnp.conj(v_pphh), t2)
    e_3 = 0.5 * jnp.einsum("abij,ai,bj->", jnp.conj(v_pphh), t1, t1)
    return e_1 + e_2 + e_3


def get_ref_energy(no_1b_hh, no_2b_hhhh, w_hhh_hhh=None):
    """
    Computes the energy of the reference state from normal ordered interactions

    :param no_1b_hh:    Fock matrix (including contributions from 3NF if w_hhh_hhh is not None)
    :type no_1b_hh:     jax.Array
    :param no_2b_hhhh:  normal-ordered TBME including contributions from 3NF if w_hhh_hhh is not None
    :type no_2b_hhhh:   numpy array
    :param w_hhh_hhh:   nonzero elements of 3NF or None if not using
    :type w_hhh_hhh:    ThreeBodyOperator or None
    :return:            energy of reference state
    :rtype:             float
    """
    en = 0.0
    hnum = len(no_1b_hh)
    for i in range(hnum):
        en += no_1b_hh[(i, i)]
        for j in range(hnum):
            en -= 0.5 * no_2b_hhhh[(i, j, i, j)]

    if w_hhh_hhh is not None:
        if not isinstance(w_hhh_hhh, ThreeBodyOperator):
            raise ValueError(f"w_hhh_hhh must be ThreeBodyOperator, but got {type(w_hhh_hhh)}")
        en += tbu.get_3NF_Eref(w_hhh_hhh)
    return np.real_if_close(en)


@jax.jit
def t1Init(f_ph, f_pp, f_hh, delta):
    """
    Initialize the T1 amplitudes using the Moller-Plesset (MP2) guess.

    Parameters
    ----------
    f_ph, f_pp, f_hh : jax.Array
        Fock matrix slices.
    delta : float
        Energy shift parameter to avoid division by zero or regularize convergence.

    Returns
    -------
    jax.Array
        Initial guess for T1 amplitudes.
    """
    return f_ph / (delta + (-jnp.diag(f_pp)[:, None] + jnp.diag(f_hh)[None, :]))


@jax.jit
def t1Iter(t1, t2, f_ph, f_pp, f_hh, v_phph, v_phhh, v_pphh, v_ppph):
    """
    Perform a single iteration update for the T1 (singles) amplitudes.

    This function constructs the T1 residual (H1) and the effective Fock
    intermediates (X_pp, X_hh) to solve the T1 amplitude equation using
    a Jacobi-like update.

    Parameters
    ----------
    t1 : jax.Array
        Singles amplitudes. Shape: (p,h).
    t2 : jax.Array
        Doubles amplitudes. Shape: (p,p,h,h).
    f_ph, f_pp, f_hh : jax.Array
        Slices of the Fock matrix (PH, PP, and HH).
    v_phph, v_phhh, v_pphh : jax.Array
        Dense interaction potential slices.
    v_ppph : tuple of (indices, values)
        Sparse representation of the PPPH interaction.
        `indices` is (c, d, a, k), where 'a' is the target particle index.

    Returns
    -------
    jax.Array
        The updated T1 amplitudes.

    Notes
    -----
    - The function constructs effective 1-body intermediates :math:`X_{pp}` and :math:`X_{hh}`
      which include correlations from the 2-body interaction.
    - Sparse contribution: :math:`H1_{ai} \\mathrel{-}= 0.5 \\sum_{cdk} V_{cdak} T2_{cdki}`.
    - The final step performs an energy denominator division for convergence.
    """
    indices, values = v_ppph
    idx_c, idx_d, idx_a, idx_k = indices

    H1 = f_ph
    H1 -= jnp.einsum("akci, ck -> ai", v_phph, t1)
    H1 += jnp.einsum("ck, acik -> ai", jnp.conj(f_ph), t2)
    H1 -= 0.5 * jnp.einsum("cikl, cakl -> ai", jnp.conj(v_phhh), t2)
    H1 += jnp.einsum("cdkl, ck, dali -> ai", jnp.conj(v_pphh), t1, t2)

    # v_ppph dgram
    # Diagram h1[a, i] -= 0.5 * sum_{cdk} V[c,d,a,k] * T2[c,d,k,i]
    H1 = H1.at[idx_a, :].add(-0.5 * jnp.conj(values)[:, None] * t2[idx_c, idx_d, idx_k, :])

    X_hh = -f_hh
    X_hh -= 0.5 * jnp.einsum("ck, ci -> ki", jnp.conj(f_ph), t1)
    X_hh -= jnp.einsum("bijk, bj -> ki", jnp.conj(v_phhh), t1)
    X_hh -= 0.5 * jnp.einsum("cdlk, cdli -> ki", jnp.conj(v_pphh), t2)
    X_hh -= 0.5 * jnp.einsum("cdlk, cl, di -> ki", jnp.conj(v_pphh), t1, t1)

    X_pp = f_pp
    X_pp -= 0.5 * jnp.einsum("ck, ak -> ac", jnp.conj(f_ph), t1)
    X_pp -= 0.5 * jnp.einsum("dckl, dakl -> ac", jnp.conj(v_pphh), t2)
    X_pp += 0.5 * jnp.einsum("cdkl, dk, al -> ac", jnp.conj(v_pphh), t1, t1)

    # v_ppph dgram
    X_pp = X_pp.at[idx_a, idx_d].add(-jnp.conj(values) * t1[idx_c, idx_k])

    H1 += jnp.einsum("ac, ci -> ai", X_pp, t1)
    H1 += jnp.einsum("ki, ak -> ai", X_hh, t1)

    return t1 - (H1 / (jnp.diag(X_pp)[:, None] + jnp.diag(X_hh)[None, :]))


@jax.jit
def t2Init(f_pp, f_hh, v_pphh, delta):
    """
    Initialize the T2 amplitudes using the Moller-Plesset (MP2) guess.

    Parameters
    ----------
    f_pp, f_hh : jax.Array
        Fock matrix slices used to build the energy denominator.
    v_pphh : jax.Array
        Interaction potential used as the numerator for the guess.
    delta : float
        Energy shift parameter.

    Returns
    -------
    jax.Array
        Initial guess for T2 amplitudes (MP2-like).
    """
    diag_h = jnp.diag(f_hh)
    diag_p = -jnp.diag(f_pp)

    return v_pphh / (
        delta
        + (
            diag_p[:, None, None, None]
            + diag_p[None, :, None, None]
            + diag_h[None, None, :, None]
            + diag_h[None, None, None, :]
        )
    )


def t2Iter(
    t1,
    t2,
    f_ph,
    f_hh,
    f_pp,
    v_pppp,
    v_phph,
    v_phhh,
    v_pphh,
    v_ppph,
    v_hhhh,
    shard_pphh=None,
    shard_phph=None,
):
    """
    iterating t2, factoring out terms that look like g_i^i and g_a^a

    :param t1:          t^a_i from the previous iteration
    :type t1:           jax.Array
    :param t2:          t^{ab}_{ij} from the previous iteration
    :type t2:           jax.Array
    :param f_ph:        Fock matrix f_i^a
    :type f_ph:         jax.Array
    :param f_hh:        Fock matrix f_i^j
    :type f_hh:         jax.Array
    :param f_pp:        Fock matrix f_a^b
    :type f_pp:         jax.Array
    :param v_pppp:      nonzero elements of the two body interaction matrix V^{ab}_{cd} as (indices, values),
                        where indices has shape (4, num_ele)
    :type v_pppp:       tuple[jax.Array, jax.Array]
    :param v_phph:      two body interaction matrix V^{ai}_{bj}
    :type v_phph:       jax.Array
    :param v_phhh:      two body interaction matrix V^{ai}_{jk}
    :type v_phhh:       jax.Array
    :param v_pphh:      two body interaction matrix V^{ab}_{ij}
    :type v_pphh:       jax.Array
    :param v_ppph:      nonzero elements of the two body interaction matrix V^{ab}_{ci} as (indices, values),
                        where indices has shape (4, num_ele)
    :type v_ppph:       tuple[jax.Array, jax.Array]
    :param v_hhhh:      two body interaction matrix V^{ij}_{kl}
    :type v_hhhh:       jax.Array
    :param shard_pphh:  Optional; sharding constraint on the pphh tensors, None for no constraint
    :type shard_pphh:   NamedSharding or None
    :param shard_phph:  Optional; sharding constraint on the phph tensors, None for no constraint
    :type shard_phph:   NamedSharding or None
    :return:            updated t_ij^ab
    :rtype:             jax.Array
    """
    H2 = v_pphh

    H2 = t2_H2_dense_part1(H2, t1, t2, v_pphh, v_phph, v_phhh, v_hhhh, shard_pphh)
    H2 = t2_H2_dense_part2(
        H2, t1, t2, v_pphh, v_phph, v_phhh, v_hhhh, shard_pphh, shard_phph
    )
    H2 = t2_H2_dense_part3(
        H2, t1, t2, v_pphh, v_phph, v_phhh, v_hhhh, shard_pphh, shard_phph
    )

    H2 = t2_H2_ppph(H2, t1, t2, v_ppph, shard_pphh)
    H2 = t2_H2_pppp(H2, t1, t2, v_pppp)

    X_hh, X_pp = t2_X(t1, t2, f_pp, f_ph, f_hh, v_pphh)
    t2_new = t2_final_step(t2, X_hh, X_pp, H2)

    return t2_new


@jax.jit
def error_dot(t1_x_next, t1_x, t2_x_next, t2_x, t1_y_next, t1_y, t2_y_next, t2_y):
    """
    Compute the overlap of two error vectors for the DIIS matrix.

    The error vector of an iteration is the change of the T1 and T2 amplitudes.

    Parameters
    ----------
    t1_x_next, t1_x, t2_x_next, t2_x : jax.Array
        Amplitudes after and before iteration x; their change enters complex conjugated.
    t1_y_next, t1_y, t2_y_next, t2_y : jax.Array
        Amplitudes after and before iteration y.

    Returns
    -------
    jax.Array
        The scalar overlap of the error vectors of iterations x and y.
    """
    e1x = t1_x_next - t1_x
    e2x = t2_x_next - t2_x

    e1y = t1_y_next - t1_y
    e2y = t2_y_next - t2_y

    return jnp.sum(jnp.conj(e1x) * e1y) + jnp.sum(jnp.conj(e2x) * e2y)


def ccsd_solver(
    fock_mats,
    two_body_int,
    t1initial=None,
    t2initial=None,
    eps=1e-8,
    maxSteps=1000,
    max_diis=10,
    delta=0,
    mixing=0.5,
    verbose=False,
    ccs=False,
    dtype=None,
    eps_t=1e-8,
    sm: Optional[ShardingManager] = None,
):
    """
    Solver for the Coupled Cluster Singles and Doubles (CCSD) equations.

    This solver manages the iterative process, including amplitude updates, 
    energy evaluation, DIIS convergence acceleration, and distributed 
    data sharding across nodes/GPUs.

    Parameters
    ----------
    fock_mats : tuple of jax.Array
        Fock matrix blocks (f_pp, f_ph, f_hh).
    two_body_int : tuple of jax.Array
        Two-body interaction blocks (v_pppp, v_ppph, v_pphh, v_phph, v_phhh, v_hhhh).
    t1initial : jax.Array, optional
        Starting guess for T1 amplitudes. If None, uses T1Init.
    t2initial : jax.Array, optional
        Starting guess for T2 amplitudes. If None, uses T2Init (zeros if ccs).
    eps : float
        Convergence threshold for the energy difference between iterations.
    maxSteps : int
        Maximum number of iterations allowed.
    max_diis : int
        Number of previous amplitudes to store for DIIS extrapolation. 
        Set to 0 to disable DIIS.
    delta : float
        Energy shift added to the denominators.
    mixing : float
        Damping parameter for amplitude updates (0.5 = 50% new amplitude).
    verbose : bool
        If True, prints iteration information and energy to stdout.
    ccs : bool
        If True, restricts the calculation to Singles only (CCS).
    dtype : jnp.dtype
        Floating point precision (default: float64).
    eps_t : float
        Converged only if also the largest change of the unmixed amplitude update
        (max norm over t1 and t2) is below eps_t.
    sm : ShardingManager, optional
        A distributed orchestration object used to shard and prepare 
        data across multiple devices.

    Returns
    -------
    energy : float
        Final correlation energy (scaled by physical units).
    t1 : jax.Array
        Converged singles amplitudes.
    t2 : jax.Array
        Converged doubles amplitudes.

    Notes
    -----
    The solver uses Direct Inversion in the Iterative Subspace (DIIS) to 
    accelerate convergence by finding a linear combination of previous 
    amplitudes that minimizes the norm of the residual vector.
    """
    f_pp, f_ph, f_hh = fock_mats
    v_pppp_sparse, v_ppph_sparse, v_pphh, v_phph, v_phhh, v_hhhh = two_body_int

    v_pppp = (v_pppp_sparse.indices.T, v_pppp_sparse.values)
    v_ppph = (v_ppph_sparse.indices.T, v_ppph_sparse.values)

    shard_pphh = None
    shard_phph = None
    if sm is not None:
        f_pp = sm.prepare(f_pp)
        f_ph = sm.prepare(f_ph)
        f_hh = sm.prepare(f_hh, rank=0)  # replicate

        v_pphh = sm.prepare(v_pphh)
        v_phph = sm.prepare(v_phph, spec=P("nodes", None, "gpus", None))
        v_phhh = sm.prepare(v_phhh)
        v_hhhh = sm.prepare(v_hhhh, rank=0)  # replicate

        v_pppp = (
            sm.prepare(v_pppp[0], rank=0),
            sm.prepare(v_pppp[1], rank=0),
        )

        v_ppph = (
            sm.prepare(v_ppph[0], rank=0),
            sm.prepare(v_ppph[1], rank=0),
        )

        shard_pphh = NamedSharding(sm.mesh, P("nodes", "gpus", None, None))
        shard_phph = NamedSharding(sm.mesh, P("nodes", None, "gpus", None))

    if t1initial is None:
        t1 = t1Init(f_ph, f_pp, f_hh, delta)
    else:
        t1 = jnp.asarray(t1initial) if sm is None else sm.prepare(t1initial)
    if ccs:
        t2 = jnp.zeros_like(v_pphh)  # zeros_like should shard like pphh
    elif t2initial is not None:
        t2 = jnp.asarray(t2initial) if sm is None else sm.prepare(t2initial)
    else:
        t2 = t2Init(f_pp, f_hh, v_pphh, delta)

    if max_diis > 0:
        diis_t1 = deque(maxlen=max_diis + 1)
        diis_t2 = deque(maxlen=max_diis + 1)
        diis_t1.append(t1)
        diis_t2.append(t2)

    prevEnergy = ccsd_energy(f_ph, v_pphh, t2, t1)
    if verbose:
        print(f"Step 0: {prevEnergy}")

    for step in range(maxSteps):
        t1_new = t1Iter(
            t1,
            t2,
            f_ph,
            f_pp,
            f_hh,
            v_phph,
            v_phhh,
            v_pphh,
            v_ppph,
        )
        # largest change of the unmixed update (amplitude stopping rule)
        amp = jnp.max(jnp.abs(t1_new - t1), initial=0.0)

        if not ccs:
            t2_new = t2Iter(
                t1,
                t2,
                f_ph,
                f_hh,
                f_pp,
                v_pppp,
                v_phph,
                v_phhh,
                v_pphh,
                v_ppph,
                v_hhhh,
                shard_pphh,
                shard_phph,
            )
            amp = jnp.maximum(amp, jnp.max(jnp.abs(t2_new - t2), initial=0.0))
            t2 = t2_new + mixing * (t2 - t2_new)
            del t2_new

        # NOTE: update t1 AFTER t2 updates
        t1 = t1_new + mixing * (t1 - t1_new)
        del t1_new

        energy = ccsd_energy(f_ph, v_pphh, t2, t1)
        diff = abs(energy - prevEnergy) / abs(energy)

        if verbose:
            print(f"Step {step + 1}: {energy} difference = {diff}")

        if ((energy == 0 and prevEnergy == 0) or diff < eps) and amp < eps_t:
            return energy, t1, t2

        # NOTE: end of physics step
        # below is DIIS logic

        if max_diis > 0:
            diis_t1.append(t1)
            diis_t2.append(t2)

            if len(diis_t1) == max_diis + 1:
                size = max_diis - 1  # as the reference: the oldest error vector is dropped
                diis_dtype = dtype if dtype is not None else jnp.result_type(t1, t2)  # complex amplitudes: complex DIIS
                B = jnp.zeros((size, size), dtype=diis_dtype)

                for x in range(size):
                    for y in range(x, size):
                        val = error_dot(
                            diis_t1[x + 2], diis_t1[x + 1],
                            diis_t2[x + 2], diis_t2[x + 1],
                            diis_t1[y + 2], diis_t1[y + 1],
                            diis_t2[y + 2], diis_t2[y + 1],
                        )

                        B = B.at[x, y].set(val)
                        if x != y:
                            B = B.at[y, x].set(jnp.conj(val))

                B = B / (jnp.max(jnp.abs(B)) + 1e-16)

                A = -jnp.ones((size + 1, size + 1), dtype=diis_dtype)
                A = A.at[:size, :size].set(B)
                A = A.at[size, size].set(0.0)

                rhs = jnp.zeros(size + 1, dtype=diis_dtype)
                rhs = rhs.at[size].set(-1.0)

                try:
                    c = jnp.linalg.solve(A, rhs)[:size]
                    t1_new_diis = jnp.zeros_like(t1)
                    t2_new_diis = jnp.zeros_like(t2)

                    for k in range(size):
                        t1_new_diis += c[k] * diis_t1[k + 2]
                        if not ccs:
                            t2_new_diis += c[k] * diis_t2[k + 2]

                    t1, t2 = t1_new_diis, t2_new_diis

                    diis_t1.clear()
                    diis_t2.clear()
                    diis_t1.append(t1_new_diis)
                    diis_t2.append(t2_new_diis)

                except Exception:
                    pass

        if abs(energy) > 1e10 or jnp.isnan(energy):
            print("Diverged.")
            return energy, t1, t2

        prevEnergy = energy

    print("Max iterations reached.")
    return energy, t1, t2


def get_norm_ord_int(
    thisL: int,
    holes: List[List[int]],
    vT1: float,
    vS1: float,
    str_3NF: float = 0,
    dtype=None,
):
    """
    Takes all the necessary parameters to generate the fock matrices, two and three body interactions to perform CCM

    :param thisL:   number of lattice sites in each direction
    :type thisL:    int
    :param holes:   list of holes in the format [x, y, z, tz+0.5, sz+0.5]. To generate these, see :meth:`lattice.makeState`
    :type holes:    list[list[int]]
    :param vT1:     strength of T=1 coupling
    :type vT1:      float
    :param vS1:     strength of S=1 coupling
    :type vS1:      float
    :param str_3NF: Optional; strength of the three-body contact
    :type str_3NF:  float
    :param dtype:   Optional; dtype of the two-body matrix elements
    :type dtype:    dtype
    :return:        The reference energy and two lists, a list of the three fock matrices in the order [f_pp, f_ph, f_hh],
                    and all of the two body interactions in the order [v_pppp, v_ppph, v_pphh, v_phph,
                    v_phhh, v_hhhh], where v_pppp and v_ppph are sparse operators
    :rtype:         float, list[jax.Array], list[TwoBodyOperator | numpy array]
    """
    lattice = lat.get_lattice(thisL)
    myTkin = lat.Tkin(lattice, thisL)
    mycontact = lat.contacts(vT1, vS1, lattice, thisL)
    hole, part = lat.states2PHSpace(holes, thisL)

    hnum, pnum = len(hole), len(part)
    nstat = hnum + pnum
    myTkin = OneBodyOperator.from_list(myTkin, nstat)
    mycontact = TwoBodyOperator.from_list(mycontact, nstat)

    raw_2b = list(get_all_interactions(part, hole, mycontact, dtype=dtype))
    fock_mats = list(get_fock_matrices(part, hole, myTkin, raw_2b[3], raw_2b[4], raw_2b[5]))

    if str_3NF != 0:
        op3 = ThreeBodyOperator.from_list(lat.NNNcontact(str_3NF, lattice, thisL), nstat)
        w_ops = tbu.get_3NF(part, hole, op3)

        dum_fock = tbu.get_3NF_fock(hnum, pnum, w_ops[6], w_ops[7], w_ops[8])
        for i in range(3):
            fock_mats[i] += dum_fock[i]

        dum_two_body = tbu.get_3NF_tbme(
            w_ops[2],
            w_ops[4],
            w_ops[5],
            w_ops[6],
            w_ops[7],
            w_ops[8],
            pnum,
            hnum,
        )

        def merge_soa(op1, op2):
            if len(op2) == 0:
                return op1
            if len(op1) == 0:
                return op2
            new_idx = jnp.concatenate([op1.indices, op2.indices], axis=0)
            new_vals = jnp.concatenate([op1.values, op2.values], axis=0)
            return TwoBodyOperator(new_idx, new_vals, nstat)

        raw_2b[0] = merge_soa(raw_2b[0], dum_two_body[0])
        raw_2b[1] = merge_soa(raw_2b[1], dum_two_body[1])

        for i in range(2, 6):
            raw_2b[i] += dum_two_body[i]

        vacEn = get_ref_energy(fock_mats[2], raw_2b[5], w_ops[8])
    else:
        vacEn = get_ref_energy(fock_mats[2], raw_2b[5], None)

    return vacEn, fock_mats, raw_2b


def get_norm_ordered_ham(
    thisL: int,
    holes: List[List[int]],
    myTkin: OneBodyOperator,
    mycontact: TwoBodyOperator,
    my3body: Optional[ThreeBodyOperator] = None,
    NO2B: bool = True,
    dtype=None,
):
    """
    Takes all the necessary parameters to generate the fock matrices, two and three body interactions to perform CCM

    :param thisL:     number of lattice sites in each direction
    :type thisL:      int
    :param holes:     list of holes in the format [x, y, z, tz+0.5, sz+0.5]. To generate these, see :meth:`lattice.makeState`
    :type holes:      list[list[int]]
    :param myTkin:    one-body operator
    :type myTkin:     OneBodyOperator
    :param mycontact: two-body operator
    :type mycontact:  TwoBodyOperator
    :param my3body:   Optional; three-body operator
    :type my3body:    ThreeBodyOperator or None
    :param NO2B:      whether or not to apply the normal-order two-body approximation, i.e., not to return
                      the three body interactions
    :type NO2B:       bool
    :param dtype:     Optional; dtype of the two-body matrix elements
    :type dtype:      dtype
    :return:          The reference energy and two lists, a list of the three fock matrices in the order [f_pp, f_ph, f_hh],
                      and all of the two body interactions in the order [v_pppp, v_ppph, v_pphh, v_phph,
                      v_phhh, v_hhhh], where v_pppp and v_ppph are sparse operators. If my3body is given and
                      NO2B = False, a tuple of these three and of all of the three body interactions in the
                      order (w_ppp_pph, w_ppp_phh, w_pph_pph, w_ppp_hhh, w_pph_phh, w_pph_hhh, w_phh_phh,
                      w_phh_hhh, w_hhh_hhh)
    :rtype:           float, list[jax.Array], list[TwoBodyOperator | numpy array]; with three body interactions
                      tuple[(float, list, list), tuple[ThreeBodyOperator]]
    """
    hole, part = lat.states2PHSpace(holes, thisL)
    hnum, pnum = len(hole), len(part)
    nstat = pnum + hnum

    # np except pppp, ppph
    v_pppp, v_ppph, v_pphh, v_phph, v_phhh, v_hhhh = get_all_interactions(
        part, hole, mycontact, dtype=dtype
    )

    # jnp
    f_pp, f_ph, f_hh = get_fock_matrices(part, hole, myTkin, v_phph, v_phhh, v_hhhh)

    if my3body is not None:
        w_res = tbu.get_3NF(part, hole, my3body)

        dum_fock = tbu.get_3NF_fock(hnum, pnum, w_res[6], w_res[7], w_res[8])
        f_pp += dum_fock[0]
        f_ph += dum_fock[1]
        f_hh += dum_fock[2]

        # returns pppp, ppph, pphh, phph, phhh, hhhh
        dum_2b = tbu.get_3NF_tbme(
            w_res[2], # dense
            w_res[4], # dense
            w_res[5], # dense
            w_res[6], # dense
            w_res[7], # dense
            w_res[8], # dense
            pnum,
            hnum,
        )

        def merge_ops(op1, op2):
            if len(op2) == 0:
                return op1
            if len(op1) == 0:
                return op2
            new_idx = jnp.concatenate([op1.indices, op2.indices], axis=0)
            new_vals = jnp.concatenate([op1.values, op2.values], axis=0)
            return TwoBodyOperator(new_idx, new_vals, nstat)

        v_pppp = merge_ops(v_pppp, dum_2b[0])
        v_ppph = merge_ops(v_ppph, dum_2b[1])

        v_pphh += dum_2b[2]
        v_phph += dum_2b[3]
        v_phhh += dum_2b[4]
        v_hhhh += dum_2b[5]

        vacEn = get_ref_energy(f_hh, v_hhhh, w_res[8])
    else:
        vacEn = get_ref_energy(f_hh, v_hhhh, None)

    two_body = [v_pppp, v_ppph, v_pphh, v_phph, v_phhh, v_hhhh]
    fock = [f_pp, f_ph, f_hh]

    NO2B_stuff = vacEn, fock, two_body
    return NO2B_stuff if (NO2B or my3body is None) else (NO2B_stuff, w_res)
