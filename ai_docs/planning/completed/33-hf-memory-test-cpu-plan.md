@../../AGENTS.md
@planning.md
@../development-style.md
@../unit-tests.md

# HF iteration memory test on the CPU backend plan

## Goal

`test_iteration_has_no_full_size_hermiticity_temporaries` reads XLA's
temp-memory estimate of the compiled HF iteration on the default backend.
When the suite runs on a GPU node the estimate comes from the GPU backend
(5.00 n^2 at n = 512, limit 4.5; CPU 4.06), so the test fails although the
real GPU memory is unchanged (Davidson HF O16 L = 20: 49.17 GB). Decided by
Matthias (2026-12-01): always compile the iteration for the CPU backend in
this test (inputs on the CPU device); limit unchanged.

## Dependencies

- 32-ccsd-complex-deuteron-plan.md

## Implementation steps

### 1. Test update: CPU inputs for the memory estimate

**COMPLETED**
