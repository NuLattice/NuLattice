@../../AGENTS.md
@planning.md
@../development-style.md
@../unit-tests.md

# Davidson without preconditioner plan

## Goal

The HPC paper describes the Davidson eigensolver without preconditioning.
The systematic check B4p (job 6016631, 72 on/off pairs; notes in the
migration workspace) found the diagonal preconditioner (D - theta)^-1 R
leaves the time per iteration and the converged energies unchanged, but
needs more outer HF iterations in 20 of 72 pairs (fewer in 2), and one case
converges only without it. Decided by Matthias (2026-11-30): expand the
subspace by the plain residuals, Y = R.

## Dependencies

- 28-hf-hermiticity-setup-plan.md

## Implementation steps

### 1. Test: one expansion step equals a Rayleigh-Ritz oracle in span{X, R}

### 2. Use Y = R in `davidson_eigh`
