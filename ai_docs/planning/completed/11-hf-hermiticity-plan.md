@../../AGENTS.md
@planning.md
@../development-style.md
@../unit-tests.md

# HF hermiticity check plan

## Goal

`solve_HF` silently symmetrizes the two- and three-body mean fields and the
full Fock matrix, so a non-Hermitian input (e.g. a two-body list without the
Hermitian partners of its elements) is solved as (V + V^dagger)/2 without
notice. The reference raises `ValueError` when max|F − F^dagger| exceeds a
relative tolerance (1e-10) before symmetrizing (hf-fix 3435a36); do the same.

## Dependencies

- 10-hf-convergence-plan.md

## Implementation steps

### 1. Tests

**COMPLETED**

Two-body list missing Hermitian partners → `ValueError` (dense and
Davidson); the reference raises for the same input; Hermitian input passes.

### 2. Check the Fock matrix before symmetrizing

**COMPLETED**

Compute the relative hermiticity error inside the jitted iteration, return
it, raise in the Python loop; symmetrize afterwards as before.
