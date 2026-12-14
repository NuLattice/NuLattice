@../../AGENTS.md
@planning.md
@../development-style.md
@../unit-tests.md

# CCSD stopping rule in the reference plan

## Goal

Mirror the upstream-side fix `fix/ccsd-stopping-rule` into
`NuLattice/_reference/` (and the numpy CCM copy): `ccsd_solver` stops only when
the relative energy change is below `eps` and the largest change of the
unmixed amplitude update is below the new keyword `eps_t` (default 1e-8).
The energy-only rule stops early when the iteration turns or converges
slowly (O16 L=2, mixing 0.5, max_diis 4: error 1.4e-5).

## Dependencies

- 6-upstream-bug-fixes-reference-plan.md

## Implementation steps

### 1. Tests against `_reference`

**COMPLETED**

Regression case above (|E − E*| < 1e-6), `eps_t` keyword and default,
`ccs=True` and default-parameter results unchanged on He4 L=2.

### 2. Mirror the upstream commit

**COMPLETED**

Apply the upstream commit unchanged to `_reference` and to the numpy copy.
