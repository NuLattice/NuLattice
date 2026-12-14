@../../AGENTS.md
@planning.md
@../development-style.md
@../unit-tests.md

# Davidson aufbau guard plan

## Goal

The Davidson eigensolver follows the previous occupied orbitals and can
settle on a self-consistent determinant that leaves a lower Fock level empty
(3H on the test-suite Hamiltonian: `converged=True` with the lowest level
empty). Keep Davidson as the default and add a guard: when a Davidson run
has converged, compare with the aufbau occupation of the dense spectrum of
the final Fock matrix; if the occupied space is not a lowest-A subspace
(beyond a tolerance tied to `eps`), warn and return `converged=False`. No
fallback iteration; the preconditioner is unchanged. Degenerate levels at
the Fermi surface (ties) must not be flagged.

## Dependencies

- 11-hf-hermiticity-plan.md

## Implementation steps

### 1. Tests

**COMPLETED**

3H trap → warning and `converged=False` (with and without
`keep_all_orbitals`); He4/O16 contacts + 3NF and a complex smeared + OPE case
still converge to the dense energy; kinetic-only 2H/3H/6Li (tied Fermi
levels) still converge.

### 2. Guard after the HF loop

**COMPLETED**

