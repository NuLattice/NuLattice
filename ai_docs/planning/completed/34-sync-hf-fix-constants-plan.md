@../../AGENTS.md
@planning.md
@../development-style.md
@../unit-tests.md

# Sync the hf-fix constants change plan

## Goal

`fix/hf-density-index-order` gained one commit after the sync of step 4.02
(f425530): `constants_NLEFT` uses g_A = 1.287 again (as upstream main and the
NLEFT two-nucleon code) and the CODATA hbar*c, and two examples use it. Bring
it into the migration branch, both into the optimized tree and into the numpy
reference `NuLattice/_reference/`, as in step 4.02. Decided by Matthias
(2026-12-07).

## Dependencies

- 33-hf-memory-test-cpu-plan.md

## Implementation steps

### 1. Merge `fix/hf-density-index-order` (f425530)

**COMPLETED**

Merge the branch unchanged.

### 2. Mirror the same diff into `_reference`

**COMPLETED**

Apply `git diff de2e26e f425530 -- NuLattice/` to `NuLattice/_reference/`
unchanged. The full suite stays green.
