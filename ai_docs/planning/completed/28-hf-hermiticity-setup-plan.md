@../../AGENTS.md
@planning.md
@../development-style.md
@../unit-tests.md

# HF hermiticity check at setup plan

## Goal

The hermiticity check of step 11-hf-hermiticity builds the full Fock matrix
and its adjoint in every HF iteration; this raises the compiled temp memory
of the iteration from about 3.2 to 5.1 n^2 doubles, so Davidson HF of O16 at
L = 20 (a point of the HPC paper) no longer fits one GCD. Decided by Matthias
(2026-11-30): check the operator lists and the initial density once at setup
instead (host, O(number of stored elements)), with the same ValueError, and
drop the per-iteration check in JAX. The reference keeps its per-iteration
check.

The list check sorts the bra and ket index tuples of each stored element
(with the permutation sign; elements with a repeated index drop out, as in the
antisymmetrized contractions), sums equal canonical elements and requires
O(bra, ket) = conj O(ket, bra). This holds if and only if the Fock matrix of
every Hermitian density is Hermitian, so it is slightly stricter than the
per-iteration check, which only probes the densities that occur.

## Dependencies

- 27-sharding-error-context-plan.md

## Implementation steps

### 1. Tests: compiled iteration temp memory below 4 n^2 doubles; non-Hermitian initial density rejected

**COMPLETED**

### 2. Check operator lists and initial density in `solve_HF`; remove the per-iteration check

**COMPLETED**
