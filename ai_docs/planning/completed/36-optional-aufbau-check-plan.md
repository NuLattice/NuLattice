@../../AGENTS.md
@planning.md
@../development-style.md
@../unit-tests.md

# Optional aufbau check in solve_HF plan

## Goal

After a converged Davidson run, `solve_HF` builds the full Fock matrix and
diagonalizes it densely to check that the density is an aufbau state. On one
MI250X GCD this check does not fit at L = 20 (O16, Ne20, He4: out of device
memory after convergence, while the iterations fit), it sets the peak memory
of Davidson runs at smaller L, and it dominates the wall time of a converged
run from L = 16 on. Decided by Matthias (2026-12-10): make the check optional
with a flag `check_aufbau` (default True, i.e. unchanged behavior); with
False, `solve_HF` returns what the Davidson solver gives.

## Dependencies

- 35-merge-v1.3-plan.md

## Implementation steps

### 1. Tests for the flag

**COMPLETED**

- Signature parity: `check_aufbau` is a documented JAX-only parameter of
  `solve_HF`, appended after the reference parameters.
- 3H trap with `check_aufbau=False`: no warning, `converged=True`, and the
  same energy and occupied orbitals as the guarded run.
- With `check_aufbau=False` (and `keep_all_orbitals=False`) no full Fock
  matrix is built after the loop; with the default it is.

### 2. Add the flag

**COMPLETED**

Append `check_aufbau: bool = True` to `solve_HF` and skip the check when it
is False. Docstrings updated.
