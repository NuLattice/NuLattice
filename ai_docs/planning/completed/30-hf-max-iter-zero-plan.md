@../../AGENTS.md
@planning.md
@../development-style.md
@../unit-tests.md

# HF max_iter = 0 plan

## Goal

`solve_HF(..., max_iter=0)` raises UnboundLocalError in the reference and in
JAX (the loop never runs). Decided by Matthias (2026-11-30): fix both; with
no iteration, return the initial state: the energy of the initial density,
its natural orbitals (eigenvectors of the density, largest occupation first,
so that the first A columns span the occupied space) and converged = False.
The reference fix is made on the upstream-side branch `fix/hf-max-iter-zero`
(based on `fix/hf-density-index-order`, whose HF code `_reference` mirrors)
and imported unchanged here.

## Dependencies

- 29-davidson-no-preconditioner-plan.md

## Implementation steps

### 1. Tests: max_iter = 0 returns the initial state (reference and JAX)

**COMPLETED**

### 2. Import the reference fix from `fix/hf-max-iter-zero`

**COMPLETED**

### 3. JAX: return the initial state for max_iter < 1

**COMPLETED**
