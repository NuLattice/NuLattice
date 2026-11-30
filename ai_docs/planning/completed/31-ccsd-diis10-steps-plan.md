@../../AGENTS.md
@planning.md
@../development-style.md
@../unit-tests.md

# CCSD per-step comparison with max_diis = 10 plan

## Goal

`test_energy_per_iteration_matches_reference` compares the CCSD energies of
steps 0..12 with the reference (rel 1e-10). With max_diis = 10 the two codes
agree to round-off up to step 10, and from the first DIIS extrapolation with
ten stored vectors (step 11) they differ by 4e-10 ... 2.4e-5 relative: the
DIIS matrix has condition ~1.7e14 and amplifies round-off (CC-17; with
max_diis 4 and 6 every step agrees to 1e-15, and converged results agree).
Decided by Matthias (2026-11-30): for max_diis = 10 compare only the steps
before the first extrapolation (0..10), tolerance unchanged; the max_diis = 4
cases keep all 13 steps.

## Dependencies

- 30-hf-max-iter-zero-plan.md

## Implementation steps

### 1. Test update: steps 0..10 for max_diis = 10

**COMPLETED**
