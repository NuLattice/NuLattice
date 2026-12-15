"""
functions to perform a Hartree-Fock computation on the lattice, implemented in JAX
"""
__authors__   =  "Thomas Papenbrock, Vivek Booshan, Matthias Heinz"
__credits__   =  ["Thomas Papenbrock", "Vivek Booshan", "Matthias Heinz"]
__copyright__ = "(c) Thomas Papenbrock, Vivek Booshan, Matthias Heinz"
__license__   = "BSD-3-Clause"
__date__      = "2026"

import warnings
from functools import partial
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np

from NuLattice.utils._jax_types import ShardingManager, OneBodyOperator, TwoBodyOperator, ThreeBodyOperator

from .davidson import davidson_eigh

HERM_TOL = 1.e-10  # relative tolerance for the hermiticity check of operators and density (as in _reference)
AUFBAU_TOL = 100.0  # relative tolerance (in units of eps) of the aufbau check after a converged Davidson run

Array = jax.Array
EigenSolver = Literal["dense", "davidson"]


def init_density(nstat: int, hole: list[int], dtype=None) -> Array:
    """
    creates a density matrix of dimension nstat x nstat given the hole information

    :param nstat: dimension of single-particle basis
    :type nstat:  int
    :param hole:     list of occupied single-particle states, as numbers from 0 ... A-1
    :type hole:      list[int]
    :param dtype:            data type of returned object
    :type dtype:             jax.numpy.dtype, i.e., jnp.float64 or jnp.complex128
    :return:                 density matrix where hole states are occupied (1) and all others not (0)
    :rtype:                  jax.Array((nstat,nstat), dtype=float)
    """
    density = jnp.zeros((nstat, nstat), dtype=dtype)
    hole = jnp.array(hole)
    density = density.at[hole, hole].set(1.0)
    return density


def HF_energy(
    op1: OneBodyOperator | None,
    op2: TwoBodyOperator | None,
    op3: ThreeBodyOperator | None,
    dens: Array,
) -> Array:
    """
    Computes the Hartree-Fock energy for a given density and Hamiltonian consisting
    of one-body term op1, two-body term op2, and three-body term op3

    Warns if the expectation value acquires a sizeable imaginary part, which
    signals an inconsistent density matrix or Hamiltonian.

    Any operator given as None is replaced by an empty operator of the
    appropriate rank, i.e., it does not contribute to the energy.

    :param op1:     one-body operator, convertible to a dense matrix via op1.to_dense()
    :type op1:      OneBodyOperator or None
    :param op2:     sparse two-body operator
    :type op2:      TwoBodyOperator or None
    :param op3:     sparse three-body operator
    :type op3:      ThreeBodyOperator or None
    :param dens:    density matrix (same shape as the dense form of op1)
    :type dens:     jax.Array((:,:), dtype=float or complex)
    :return:        Hartree-Fock energy
    :rtype:         jax.Array((), dtype=float)
    """
    if op1 is None:
        op1 = OneBodyOperator.empty(len(dens))
    if op2 is None:
        op2 = TwoBodyOperator.empty(len(dens))
    if op3 is None:
        op3 = ThreeBodyOperator.empty(len(dens))
    energy = evaluate_slater_determinant_expectation_value(
        op1, op2, op3, dens, force_real=False
    )

    if jnp.abs(jnp.imag(energy)) > 1e-4:
        print(f"Warning: Computed energy is complex: {energy}")
        print("Something is probably wrong!")

    return jnp.real(energy)


def evaluate_slater_determinant_expectation_value(
    op1: OneBodyOperator | None,
    op2: TwoBodyOperator | None,
    op3: ThreeBodyOperator | None,
    density: Array,
    force_real: bool = False,
) -> Array:
    """
    evaluates the expectation value of the Hamiltonian in the Slater determinant
    defined by the density matrix

    The one-, two-, and three-body pieces enter with the weights 1, 1/2, and
    1/6, respectively, so that the trace against the density gives the energy
    and not the Hartree-Fock Hamiltonian (see make_HF_ham for the latter).

    Any operator given as None is replaced by an empty operator of the
    appropriate rank, i.e., it does not contribute to the expectation value.

    :param op1:        one-body operator, convertible to a dense matrix via op1.to_dense()
    :type op1:         OneBodyOperator or None
    :param op2:        sparse two-body operator
    :type op2:         TwoBodyOperator or None
    :param op3:        sparse three-body operator
    :type op3:         ThreeBodyOperator or None
    :param density:    density matrix (same shape as the dense form of op1)
    :type density:     jax.Array((:,:), dtype=float or complex)
    :param force_real: if True, the imaginary part of the result is discarded
    :type force_real:  bool
    :return:           expectation value of the Hamiltonian
    :rtype:            jax.Array((), dtype=float or complex)
    """
    if op1 is None:
        op1 = OneBodyOperator.empty(len(density))
    if op2 is None:
        op2 = TwoBodyOperator.empty(len(density))
    if op3 is None:
        op3 = ThreeBodyOperator.empty(len(density))

    f_1b = jnp.zeros_like(density)
    f_1b += jnp.asarray(op1.to_dense())
    f_1b += 0.5 * _contract_2nf(op2, density)
    f_1b += (1.0 / 6.0) * _contract_3nf(op3, density)

    exp_val = jnp.einsum("ij,ji", f_1b, density)

    if force_real:
        return jnp.real(exp_val)
    return exp_val


def make_HF_ham(
    op1: OneBodyOperator | None,
    op2: TwoBodyOperator | None,
    op3: ThreeBodyOperator | None,
    dens: Array,
) -> Array:
    """
    takes Hamiltonian consisting of one-body operator op1, two-body operator op2,
    and three-body operator op3, and the density matrix and returns the Hartree-Fock Hamiltonian

    Any operator given as None is replaced by an empty operator of the
    appropriate rank, i.e., it does not contribute to the Hamiltonian.

    :param op1:     one-body operator, convertible to a dense matrix via op1.to_dense()
    :type op1:      OneBodyOperator or None
    :param op2:     sparse two-body operator
    :type op2:      TwoBodyOperator or None
    :param op3:     sparse three-body operator
    :type op3:      ThreeBodyOperator or None
    :param dens:    density matrix (same shape as the dense form of op1)
    :type dens:     jax.Array((:,:), dtype=float or complex)
    :return:        matrix in the shape of op1 and density that is the Hartree-Fock Hamiltonian
    :rtype:         jax.Array((:,:), dtype=float or complex)
    """
    if op1 is None:
        op1 = OneBodyOperator.empty(len(dens))
    if op2 is None:
        op2 = TwoBodyOperator.empty(len(dens))
    if op3 is None:
        op3 = ThreeBodyOperator.empty(len(dens))

    fock = jnp.asarray(op1.to_dense().astype(jnp.result_type(op1.values.dtype, dens.dtype)))
    fock += _contract_2nf(op2, dens)
    fock += 0.5 * _contract_3nf(op3, dens)
    return fock


def solve_HF(
    op1: OneBodyOperator | None,
    op2: TwoBodyOperator | None,
    op3: ThreeBodyOperator | None,
    dens: Array,
    mix: float = 0.5,
    eps: float = 1e-8,
    max_iter: int = 100,
    verbose: bool = False,
    davidson_max_iter: int = 10,
    sm: ShardingManager | None = None,
    diagonalizer: EigenSolver = "davidson",
    keep_all_orbitals: bool = True,
    check_aufbau: bool = True,
) -> tuple[Array, Array, bool]:
    """
    Solve the Hartree-Fock problem

    The iteration is stopped once the change of the density matrix drops below
    eps. With diagonalizer="davidson" only the npart lowest orbitals are
    computed in each iteration, warm-started from the previous ones; the full
    set of orbitals is then recovered by one dense diagonalization at the end
    if keep_all_orbitals is True. After a converged Davidson run, the dense
    spectrum of the final Fock matrix is also used to check that the density
    is an aufbau (lowest-A) state; if not, a warning is issued and converged
    is False. With check_aufbau=False this check is skipped: energy and
    converged are those of the Davidson iteration, and there is no dense
    diagonalization unless keep_all_orbitals is True. The orbitals of that
    diagonalization span the final density in their first A columns only if
    the density is an aufbau state.

    Any operator given as None is replaced by an empty operator of the
    appropriate rank, i.e., it does not contribute to the Hamiltonian.

    :param op1:               one-body operator, convertible to a dense matrix via op1.to_dense()
    :type op1:                OneBodyOperator or None
    :param op2:               sparse two-body operator
    :type op2:                TwoBodyOperator or None
    :param op3:               sparse three-body operator
    :type op3:                ThreeBodyOperator or None
    :param dens:              initial density matrix (same shape as the dense form of op1)
    :type dens:               jax.Array((:,:), dtype=float or complex)
    :param mix:               parameter used in the mixing: mix*new_density + (1-mix)*old_density
    :type mix:                float
    :param eps:               convergence criterion for the change of the density matrix
    :type eps:                float
    :param max_iter:          maximum number of HF iterations; for max_iter < 1 no iteration is done
                              and the initial state is returned (energy of dens, natural orbitals of
                              dens with the occupied ones first, converged False)
    :type max_iter:           int
    :param davidson_max_iter: number of subspace expansion steps taken by the Davidson solver
    :type davidson_max_iter:  int
    :param verbose:           if True, print energy and residuals for every iteration
    :type verbose:            bool
    :param sm:                sharding manager used to distribute the arrays, or None for a single device
    :type sm:                 ShardingManager or None
    :param diagonalizer:      eigensolver used in each iteration, either "dense" or "davidson"
    :type diagonalizer:       EigenSolver
    :param keep_all_orbitals: if True, return all orbitals; if False, return only the occupied ones
    :type keep_all_orbitals:  bool
    :param check_aufbau:      if True, check after a converged Davidson run that the density is an
                              aufbau state of its Fock matrix (dense diagonalization of the full Fock
                              matrix); if False, skip the check
    :type check_aufbau:       bool
    :returns:                 * **energy** (*jax.Array((), dtype=float)*) -- Hartree-Fock energy of
                                the final iteration
                              * **orbs** (*jax.Array((:,:), dtype=float or complex)*) -- transformation
                                matrix that diagonalizes the HF Hamiltonian; the first A columns are
                                occupied. Only the occupied columns are returned if keep_all_orbitals
                                is False
                              * **converged** (*bool*) -- True if the change of the density matrix
                                dropped below eps (and, for Davidson with check_aufbau, the final
                                density is an aufbau state of its Fock matrix; otherwise a warning is
                                issued)
    :rtype:                   tuple[jax.Array, jax.Array, bool]
    :raises ValueError:       if diagonalizer is neither "dense" nor "davidson", or if an operator or
                              the initial density is not Hermitian (checked once, before iterating)
    """

    if diagonalizer not in {"davidson", "dense"}:
        raise ValueError("diagonalizer must be 'davidson' or 'dense'")

    if op1 is None:
        op1 = OneBodyOperator.empty(len(dens))
    if op2 is None:
        op2 = TwoBodyOperator.empty(len(dens))
    if op3 is None:
        op3 = ThreeBodyOperator.empty(len(dens))

    for name, herm_err in (("one-body operator", _list_hermiticity_error(op1.indices, op1.values, 1)),
                           ("two-body operator", _list_hermiticity_error(op2.indices, op2.values, 2)),
                           ("three-body operator", _list_hermiticity_error(op3.indices, op3.values, 3)),
                           ("initial density", _matrix_hermiticity_error(dens))):
        if herm_err > HERM_TOL:
            raise ValueError(f"{name} is not Hermitian (relative max |O - O^dagger| = {herm_err:.3e}); "
                             "check that the density and the operators are Hermitian")

    h1_dense, v2_idx, v2_val, w3_idx, w3_val, _density = _prepare_inputs(
        op1, op2, op3, dens, sm
    )

    prev_energy = 0.0
    converged = False
    npart = int(jnp.real(jnp.trace(_density)).round())

    if max_iter < 1:
        # no iteration: the initial state, i.e., the energy of the initial density and its natural
        # orbitals (largest occupation first, so that the first npart columns span the occupied space)
        fock_2b, fock_3b = _build_2b_and_3b_fock_matrices(_density, v2_idx, v2_val, w3_idx, w3_val)
        energy = _compute_hf_energy_from_fock_matrices(_density, h1_dense, fock_2b, fock_3b)
        natural_orbitals = jnp.linalg.eigh(_density)[1][:, ::-1]
        return energy, natural_orbitals if keep_all_orbitals else natural_orbitals[:, :npart], False

    occupied_orbitals = _guess_occupied_orbitals_from_density(_density, npart)

    for i in range(max_iter):
        occupied_orbitals, energy, _density, diff_density = _iterate_hf_equations(
            _density,
            h1_dense,
            v2_idx,
            v2_val,
            w3_idx,
            w3_val,
            npart,
            mix,
            occupied_orbitals,
            diagonalizer,
            davidson_max_iter,
        )

        dE = jnp.abs(energy - prev_energy)

        if verbose:
            print(f"Iter {i}: E={energy:.8f}, dE={dE:.6e}, dRho={diff_density:.6e}")

        if diff_density < eps:
            converged = True
            break

        prev_energy = energy

    check_aufbau = check_aufbau and converged and diagonalizer == "davidson"
    if keep_all_orbitals or check_aufbau:
        fock_2b, fock_3b = _build_2b_and_3b_fock_matrices(
            _density, v2_idx, v2_val, w3_idx, w3_val
        )
        fock = _build_full_fock_matrix(h1_dense, fock_2b, fock_3b)
        evals, all_orbitals = jnp.linalg.eigh(fock)
        if check_aufbau:
            # Davidson follows the previous occupied orbitals and can settle on a self-consistent
            # determinant that leaves a lower Fock level empty. Tr(F rho) equals the sum of the npart
            # lowest eigenvalues only if rho occupies a lowest-npart subspace (ties allowed).
            excess = jnp.real(jnp.einsum("ij,ji->", fock, _density)) - jnp.sum(evals[:npart])
            if excess > AUFBAU_TOL * eps * jnp.maximum(1.0, jnp.max(jnp.abs(fock))):
                warnings.warn("Davidson HF converged to a density that is not an aufbau (lowest-npart) "
                              "state of its Fock matrix; returning converged=False", stacklevel=2)
                converged = False
    orbs = all_orbitals if keep_all_orbitals else occupied_orbitals

    return energy, orbs, converged


# Functions below this are private, they are not guaranteed to be stable between versions of NuLattice


def _adjoint(x: Array) -> Array:
    """
    takes the hermitian conjugate of a matrix, i.e., transposes the last two axes and conjugates

    :param x: matrix (or stack of matrices) to be conjugated
    :type x:  jax.Array((...,:,:), dtype=float or complex)
    :return:  hermitian conjugate of x
    :rtype:   jax.Array((...,:,:), dtype=float or complex)
    """
    return jnp.swapaxes(jnp.conj(x), -1, -2)


def _make_hermitian(x: Array) -> Array:
    """
    symmetrizes a matrix, i.e., returns its hermitian part

    :param x: matrix to be symmetrized
    :type x:  jax.Array((:,:), dtype=float or complex)
    :return:  (x + x^dagger)/2
    :rtype:   jax.Array((:,:), dtype=float or complex)
    """
    return 0.5 * (x + _adjoint(x))


@jax.jit
def _contract_2nf_fused(indices: Array, values: Array, density: Array) -> Array:
    """
    Contract the sparse two-body interaction with a one-body density.

    Each stored matrix element <pq|v|rs> contributes the four antisymmetric
    combinations obtained from the permutations P(pq) and P(rs).

    :param indices: index tuples [p,q,r,s] of the stored two-body matrix elements
    :type indices:  jax.Array((num_ele,4), dtype=int)
    :param values:  two-body matrix elements belonging to indices
    :type values:   jax.Array((num_ele,), dtype=float or complex)
    :param density: square density matrix
    :type density:  jax.Array((:,:), dtype=float or complex)
    :return:        one-body operator of the same shape as the density matrix
    :rtype:         jax.Array((:,:), dtype=float or complex)
    """
    p, q, r, s = (indices[:, i] for i in range(4))
    n = density.shape[0]
    dtype = jnp.result_type(values.dtype, density.dtype)
    res = jnp.zeros((n, n), dtype=dtype)
    res = res.at[p, r].add(+values * density[s, q])
    res = res.at[q, r].add(-values * density[s, p])
    res = res.at[p, s].add(-values * density[r, q])
    res = res.at[q, s].add(+values * density[r, p])
    return res


@jax.jit
def _contract_3nf_fused(indices: Array, values: Array, density: Array) -> Array:
    """
    Contract the sparse three-body interaction with two densities.

    Each stored matrix element contributes the 36 antisymmetric combinations of
    the ket (abc) and bra (def) single-particle states. Of these, pairs are
    identical because the two densities commute under relabeling, so only 18
    terms are written out and the matrix elements are multiplied by two.

    :param indices: index tuples [a,b,c,d,e,f] of the stored three-body matrix elements
    :type indices:  jax.Array((num_ele,6), dtype=int)
    :param values:  three-body matrix elements belonging to indices
    :type values:   jax.Array((num_ele,), dtype=float or complex)
    :param density: square density matrix
    :type density:  jax.Array((:,:), dtype=float or complex)
    :return:        one-body operator of the same shape as the density matrix
    :rtype:         jax.Array((:,:), dtype=float or complex)
    """
    a, b, c, d, e, f = (indices[:, i] for i in range(6))
    n = density.shape[0]
    dtype = jnp.result_type(values.dtype, density.dtype)
    v2 = values * 2.0
    res = jnp.zeros((n, n), dtype=dtype)

    res = res.at[a, d].add(
        v2 * (density[e, b] * density[f, c] - density[e, c] * density[f, b])
    )
    res = res.at[b, d].add(
        v2 * (density[e, c] * density[f, a] - density[e, a] * density[f, c])
    )
    res = res.at[c, d].add(
        v2 * (density[e, a] * density[f, b] - density[e, b] * density[f, a])
    )

    res = res.at[a, e].add(
        v2 * (density[f, b] * density[d, c] - density[f, c] * density[d, b])
    )
    res = res.at[b, e].add(
        v2 * (density[f, c] * density[d, a] - density[f, a] * density[d, c])
    )
    res = res.at[c, e].add(
        v2 * (density[f, a] * density[d, b] - density[f, b] * density[d, a])
    )

    res = res.at[a, f].add(
        v2 * (density[d, b] * density[e, c] - density[d, c] * density[e, b])
    )
    res = res.at[b, f].add(
        v2 * (density[d, c] * density[e, a] - density[d, a] * density[e, c])
    )
    res = res.at[c, f].add(
        v2 * (density[d, a] * density[e, b] - density[d, b] * density[e, a])
    )
    return res


def _build_2b_and_3b_fock_matrices(
    density: Array,
    v2_idx: Array,
    v2_val: Array,
    w3_idx: Array,
    w3_val: Array,
) -> tuple[Array, Array]:
    """
    contracts the two- and three-body interactions with the density to get the
    corresponding one-body (Fock) matrices

    Both results are explicitly symmetrized to remove the small hermiticity
    violations caused by the sparse storage and the scatter-adds.

    :param density: square density matrix
    :type density:  jax.Array((:,:), dtype=float or complex)
    :param v2_idx:  index tuples [p,q,r,s] of the two-body matrix elements
    :type v2_idx:   jax.Array((:,4), dtype=int)
    :param v2_val:  two-body matrix elements belonging to v2_idx
    :type v2_val:   jax.Array((:,), dtype=float or complex)
    :param w3_idx:  index tuples [a,b,c,d,e,f] of the three-body matrix elements
    :type w3_idx:   jax.Array((:,6), dtype=int)
    :param w3_val:  three-body matrix elements belonging to w3_idx
    :type w3_val:   jax.Array((:,), dtype=float or complex)
    :returns:       * **fock_2b** (*jax.Array((:,:), dtype=float or complex)*) -- two-body
                      interaction contracted with one density
                    * **fock_3b** (*jax.Array((:,:), dtype=float or complex)*) -- three-body
                      interaction contracted with two densities
    :rtype:         tuple[jax.Array, jax.Array]
    """
    fock_2b = _make_hermitian(_contract_2nf_fused(v2_idx, v2_val, density))
    fock_3b = _make_hermitian(_contract_3nf_fused(w3_idx, w3_val, density))
    return fock_2b, fock_3b


def _build_full_fock_matrix(
    h1: Array,
    fock_2b: Array,
    fock_3b: Array,
) -> Array:
    """
    assembles the Hartree-Fock Hamiltonian from its one-, two-, and three-body pieces

    :param h1:      dense one-body matrix elements
    :type h1:       jax.Array((:,:), dtype=float or complex)
    :param fock_2b: two-body interaction contracted with one density
    :type fock_2b:  jax.Array((:,:), dtype=float or complex)
    :param fock_3b: three-body interaction contracted with two densities
    :type fock_3b:  jax.Array((:,:), dtype=float or complex)
    :return:        hermitian Hartree-Fock Hamiltonian
    :rtype:         jax.Array((:,:), dtype=float or complex)
    """
    return _make_hermitian(h1 + fock_2b + 0.5 * fock_3b)


def _compute_hf_energy_from_fock_matrices(
    density: Array,
    h1: Array,
    fock_2b: Array,
    fock_3b: Array,
) -> Array:
    """
    computes the Hartree-Fock energy from the already contracted Fock matrices

    The pieces enter with the weights 1, 1/2, and 1/6, so that no double
    counting of the interaction energy occurs.

    :param density: square density matrix
    :type density:  jax.Array((:,:), dtype=float or complex)
    :param h1:      dense one-body matrix elements
    :type h1:       jax.Array((:,:), dtype=float or complex)
    :param fock_2b: two-body interaction contracted with one density
    :type fock_2b:  jax.Array((:,:), dtype=float or complex)
    :param fock_3b: three-body interaction contracted with two densities
    :type fock_3b:  jax.Array((:,:), dtype=float or complex)
    :return:        Hartree-Fock energy
    :rtype:         jax.Array((), dtype=float)
    """

    e_h1 = jnp.einsum("ij,ji->", h1, density)
    e_2b = jnp.einsum("ij,ji->", fock_2b, density)
    e_3b = jnp.einsum("ij,ji->", fock_3b, density)
    return jnp.real(e_h1 + 0.5 * e_2b + (1.0 / 6.0) * e_3b)


@partial(
    jax.jit,
    static_argnames=(
        "number_of_particles",
        "diagonalizer",
    ),
)
def _iterate_hf_equations(
    density: Array,
    h1: Array,
    v2_idx: Array,
    v2_val: Array,
    w3_idx: Array,
    w3_val: Array,
    number_of_particles: int,
    mixing_param: float,
    prev_vecs: Array,
    diagonalizer: EigenSolver,
    davidson_max_iter: int,
) -> tuple[Array, Array, Array, Array]:
    """
    Performs one iteration of the Hartree-Fock procedure

    The returned energy is the one belonging to the incoming density, i.e., it
    is evaluated before the Fock matrix is diagonalized and the density is
    updated.

    :param density:             square density matrix
    :type density:              jax.Array((:,:), dtype=float or complex)
    :param h1:                  dense one-body matrix elements
    :type h1:                   jax.Array((:,:), dtype=float or complex)
    :param v2_idx:              index tuples [p,q,r,s] of the two-body matrix elements
    :type v2_idx:               jax.Array((:,4), dtype=int)
    :param v2_val:              two-body matrix elements belonging to v2_idx
    :type v2_val:               jax.Array((:,), dtype=float or complex)
    :param w3_idx:              index tuples [a,b,c,d,e,f] of the three-body matrix elements
    :type w3_idx:               jax.Array((:,6), dtype=int)
    :param w3_val:              three-body matrix elements belonging to w3_idx
    :type w3_val:               jax.Array((:,), dtype=float or complex)
    :param number_of_particles: number of occupied single-particle states
    :type number_of_particles:  int
    :param mixing_param:        returned density is mixing_param*new_density
                                + (1-mixing_param)*old_density
    :type mixing_param:         float
    :param prev_vecs:           occupied orbitals of the previous iteration, used to warm-start Davidson
    :type prev_vecs:            jax.Array((:,number_of_particles), dtype=float or complex)
    :param diagonalizer:        eigensolver to be used, either "dense" or "davidson"
    :type diagonalizer:         EigenSolver
    :param davidson_max_iter:   number of subspace expansion steps taken by the Davidson solver
    :type davidson_max_iter:    int
    :returns:                   * **occupied_orbitals** (*jax.Array((:,number_of_particles),
                                  dtype=float or complex)*) -- the number_of_particles lowest
                                  orbitals of the Fock matrix
                                * **energy** (*jax.Array((), dtype=float)*) -- HF energy of the
                                  incoming density
                                * **mixed_density** (*jax.Array((:,:), dtype=float or complex)*) --
                                  updated density after mixing with the incoming one
                                * **residual_density** (*jax.Array((), dtype=float)*) -- summed
                                  absolute change of the unmixed density
    :rtype:                     tuple[jax.Array, jax.Array, jax.Array, jax.Array]
    """
    fock_2b, fock_3b = _build_2b_and_3b_fock_matrices(
        density, v2_idx, v2_val, w3_idx, w3_val
    )
    fock = _build_full_fock_matrix(h1, fock_2b, fock_3b)
    energy = _compute_hf_energy_from_fock_matrices(density, h1, fock_2b, fock_3b)

    _, orbitals = (
        jnp.linalg.eigh(fock)
        if diagonalizer == "dense"
        else davidson_eigh(fock, number_of_particles, prev_vecs, davidson_max_iter)
    )
    occupied_orbitals = orbitals[:, :number_of_particles]

    new_density = occupied_orbitals @ _adjoint(occupied_orbitals)

    mixed_density = (1.0 - mixing_param) * density + mixing_param * new_density
    residual_density = jnp.sum(jnp.abs(mixed_density - density)) / mixing_param

    return occupied_orbitals, energy, mixed_density, residual_density


def _list_hermiticity_error(indices, values, nbody):
    """
    relative deviation from hermiticity of the operator stored as an index/value list

    Each stored element <bra|O|ket> enters the contractions through its
    antisymmetrized combinations, so the bra and ket index tuples are sorted
    (with the sign of the permutation) and elements with a repeated index drop
    out. The summed canonical elements must satisfy O(bra,ket) = conj O(ket,bra);
    then the Fock matrix of every Hermitian density is Hermitian.

    :param indices: index tuples of the stored elements, bra indices first
    :type indices:  array-like of shape (num_ele, 2*nbody)
    :param values:  stored matrix elements
    :type values:   array-like of shape (num_ele,)
    :param nbody:   number of bra (and ket) indices
    :type nbody:    int
    :return:        ``max |O(bra,ket) - conj O(ket,bra)| / max(1, max |O|)``
    :rtype:         float
    """
    idx = np.asarray(indices).astype(np.int64)
    val = np.asarray(values)
    if len(val) == 0:
        return 0.0

    def canonical(block):
        order = np.argsort(block, axis=1, kind="stable")
        ordered = np.take_along_axis(block, order, axis=1)
        inversions = np.zeros(len(block), dtype=int)
        for i in range(nbody):
            for j in range(i + 1, nbody):
                inversions += order[:, i] > order[:, j]
        sign = np.where(inversions % 2 == 0, 1.0, -1.0)
        if nbody > 1:
            sign[np.any(ordered[:, 1:] == ordered[:, :-1], axis=1)] = 0.0
        return ordered, sign

    bra, sign_bra = canonical(idx[:, :nbody])
    ket, sign_ket = canonical(idx[:, nbody:])
    elem = val * sign_bra * sign_ket
    keep = elem != 0
    if not keep.any():
        return 0.0
    rows = np.concatenate([np.hstack([bra, ket])[keep], np.hstack([ket, bra])[keep]])
    diffs = np.concatenate([elem[keep], -np.conj(elem[keep])])
    _, inverse = np.unique(rows, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    total = np.zeros(inverse.max() + 1, dtype=np.result_type(diffs.dtype, np.complex128))
    np.add.at(total, inverse, diffs)
    return float(np.max(np.abs(total)) / max(1.0, np.max(np.abs(elem))))


def _matrix_hermiticity_error(matrix, block=1024):
    """
    relative deviation from hermiticity of a square matrix, computed on the host in row blocks
    (no full-size temporaries)

    :param matrix: square matrix
    :type matrix:  array-like of shape (n, n)
    :param block:  number of rows compared at a time
    :type block:   int
    :return:       ``max |M - M^dagger| / max(1, max |M|)``
    :rtype:        float
    """
    m = np.asarray(matrix)
    err, scale = 0.0, 1.0
    for start in range(0, m.shape[0], block):
        rows = m[start:start + block]
        err = max(err, float(np.max(np.abs(rows - m[:, start:start + block].conj().T))))
        scale = max(scale, float(np.max(np.abs(rows))))
    return err / scale


def _prepare_inputs(
    op1: OneBodyOperator,
    op2: TwoBodyOperator,
    op3: ThreeBodyOperator,
    density: Array,
    sm: ShardingManager | None,
    dtype=jnp.float64,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """
    converts the operators and the density into the plain arrays used by the
    Hartree-Fock iteration and, if requested, distributes them over devices

    :param op1:     one-body operator, convertible to a dense matrix via op1.to_dense()
    :type op1:      OneBodyOperator
    :param op2:     sparse two-body operator
    :type op2:      TwoBodyOperator
    :param op3:     sparse three-body operator
    :type op3:      ThreeBodyOperator
    :param density: square density matrix
    :type density:  jax.Array((:,:), dtype=float or complex)
    :param sm:      sharding manager used to distribute the arrays, or None for a single device
    :type sm:       ShardingManager or None
    :param dtype:   data type used for the arrays
    :type dtype:    jax.numpy.dtype
    :returns:       * **h1** (*jax.Array((:,:), dtype=float or complex)*) -- dense one-body
                      matrix elements
                    * **v2_idx** (*jax.Array((:,4), dtype=int)*) -- index tuples of the two-body
                      matrix elements
                    * **v2_val** (*jax.Array((:,), dtype=float or complex)*) -- two-body matrix
                      elements belonging to v2_idx
                    * **w3_idx** (*jax.Array((:,6), dtype=int)*) -- index tuples of the three-body
                      matrix elements
                    * **w3_val** (*jax.Array((:,), dtype=float or complex)*) -- three-body matrix
                      elements belonging to w3_idx
                    * **density** (*jax.Array((:,:), dtype=float or complex)*) -- density matrix
    :rtype:         tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]
    """
    v2_idx, v2_val = op2.to_jax_indices_and_values()
    w3_idx, w3_val = op3.to_jax_indices_and_values()

    if sm is not None:
        if not (sm.num_nodes == 1 or sm.num_gpus == 1):
            raise ValueError(f"HF needs a one-dimensional mesh, got {sm.num_nodes} x {sm.num_gpus}; "
                             "use ShardingManager(1, N) for HF")
        h1 = sm.prepare(op1.to_dense(), rank=0)
        density = sm.prepare(density, rank=0)
        v2_idx = sm.prepare(v2_idx)
        v2_val = sm.prepare(v2_val)
        w3_idx = sm.prepare(w3_idx)
        w3_val = sm.prepare(w3_val)
    else:
        h1 = jnp.asarray(op1.to_dense())
        density = jnp.asarray(density)

    return h1, v2_idx, v2_val, w3_idx, w3_val, density


def _guess_occupied_orbitals_from_density(density: Array, npart: int) -> Array:
    """
    extracts a set of npart occupied orbitals from a density matrix

    The density is a projector onto the occupied space, so applying it to a
    random trial basis and orthonormalizing the result gives vectors that span
    that space. The vectors with eigenvalue close to one are kept; a few extra
    trial vectors (CONDITION_NUMBER) are used to keep the QR decomposition well
    conditioned. These orbitals serve as the initial guess for the Davidson
    solver.

    :param density: square density matrix, assumed to be a projector
    :type density:  jax.Array((:,:), dtype=float or complex)
    :param npart:   number of occupied single-particle states
    :type npart:    int
    :return:        orthonormal orbitals spanning the occupied space of density
    :rtype:         jax.Array((:,npart), dtype=float or complex)
    """
    # We generate a random matrix P that serve as trial basis to get the eigenvectors of dens
    # P has the size npart + CONDITION_NUMBER, where CONDITION_NUMBER ensures numerical stability
    dim = len(density)
    key = jax.random.key(42)
    CONDITION_NUMBER = 5
    CONDITION_NUMBER = min(CONDITION_NUMBER, dim - npart)  # Make sure we stay in bounds
    P = jax.random.normal(
        key, shape=(dim, npart + CONDITION_NUMBER), dtype=density.dtype
    )

    # We project out the eigenbasis of the density from P
    # This works because the density is a projector,
    # specifically a projector onto the space of occupied states
    X = density @ P

    # We take the resulting vectors and perform a QR decomposition
    # to get the orthogonal vectors Q
    Q, _ = jnp.linalg.qr(X)

    # # This code will shuffle the vectors in Q
    # # This can be used to test that the filter below is working
    # perm = jax.random.permutation(key, npart + CONDITION_NUMBER)
    # Q = Q[:, perm]

    # We compute the eigenvalues of the density matrix from Q
    # They are on the diagonal of the resulting matrix
    eigenvalues = jnp.diag(jnp.conjugate(jnp.transpose(Q)) @ density @ Q)
    # print(eigenvalues)

    # We loop over the eigenvalues once and find the ones that are nonzero
    indices = jnp.zeros(shape=(npart), dtype=int)
    count = 0
    for i in range(npart + CONDITION_NUMBER):
        if eigenvalues[i] > 0.75:
            if count >= npart:
                print(
                    f"Warning: Found more than npart={npart} eigenvectors of density matrix with nonzero eigenvalues."
                )
                print("Something might be wrong!")
                break
            indices = indices.at[count].set(i)
            count += 1
    if count != npart:
        print(
            f"Warning: Found only {count} (which is less than npart={npart}) eigenvectors of density matrix with nonzero eigenvalues."
        )
        print("Something might be wrong!")

    # We get the occupied orbitals from the eigenvalues that are nonzero
    occupied_orbitals = jnp.asarray(Q[:, indices])

    # # This code can be used to double-check that we actually get the eigenvalues we think
    # vals_final = jnp.conjugate(jnp.transpose(occupied_orbitals)) @ density @ occupied_orbitals
    # print(jnp.diag(vals_final))

    return occupied_orbitals


def _contract_3nf(op3: ThreeBodyOperator, density: Array) -> Array:
    """
    takes a sparse three-body operator and contracts it with two densities to get a one-body operator

    :param op3:     sparse three-body operator
    :type op3:      ThreeBodyOperator
    :param density: square density matrix
    :type density:  jax.Array((:,:), dtype=float or complex)
    :return:        one-body operator of the same shape as the density matrix
    :rtype:         jax.Array((:,:), dtype=float or complex)
    """
    w3_idx, w3_val = op3.to_jax_indices_and_values()

    return _contract_3nf_fused(w3_idx, w3_val, density)


def _contract_2nf(op2: TwoBodyOperator, density: Array) -> Array:
    """
    takes a sparse two-body operator and contracts it with the density to get a one-body operator

    :param op2:     sparse two-body operator
    :type op2:      TwoBodyOperator
    :param density: square density matrix
    :type density:  jax.Array((:,:), dtype=float or complex)
    :return:        one-body operator of the same shape as the density matrix
    :rtype:         jax.Array((:,:), dtype=float or complex)
    """
    v2_idx, v2_val = op2.to_jax_indices_and_values()

    return _contract_2nf_fused(v2_idx, v2_val, density)


def _HF_iter(
    op1: OneBodyOperator | None,
    op2: TwoBodyOperator | None,
    op3: ThreeBodyOperator | None,
    density: Array,
    mix: float = 0.5,
) -> tuple[Array, Array, Array]:
    """
    Performs one iteration of the Hartree-Fock procedure using dense diagonalization

    This is the straightforward reference implementation kept for testing; the
    production path goes through _iterate_hf_equations.

    Any operator given as None is replaced by an empty operator of the
    appropriate rank by HF_energy and make_HF_ham, i.e., it does not contribute.

    :param op1:     one-body operator, convertible to a dense matrix via op1.to_dense()
    :type op1:      OneBodyOperator or None
    :param op2:     sparse two-body operator
    :type op2:      TwoBodyOperator or None
    :param op3:     sparse three-body operator
    :type op3:      ThreeBodyOperator or None
    :param density: density matrix (same shape as the dense form of op1)
    :type density:  jax.Array((:,:), dtype=float or complex)
    :param mix:     returned density matrix is mix*new_density + (1-mix)*old_density
    :type mix:      float
    :returns:       * **energy** (*jax.Array((), dtype=float)*) -- HF energy of the incoming
                      density
                    * **mixed_density** (*jax.Array((:,:), dtype=float or complex)*) -- updated
                      density after mixing with the incoming one
                    * **orbitals** (*jax.Array((:,:), dtype=float or complex)*) -- transformation
                      matrix that diagonalizes the HF Hamiltonian
    :rtype:         tuple[jax.Array, jax.Array, jax.Array]
    """
    npart = round(jnp.real(jnp.trace(density)))

    energy = HF_energy(op1, op2, op3, density)
    fock = make_HF_ham(op1, op2, op3, density)
    _, orbitals = jnp.linalg.eigh(fock)
    occupied_orbitals = orbitals[:, 0:npart]
    new_density = occupied_orbitals @ jnp.conjugate(jnp.transpose(occupied_orbitals))

    mixed_density = mix * new_density + (1.0 - mix) * density

    return energy, mixed_density, orbitals
