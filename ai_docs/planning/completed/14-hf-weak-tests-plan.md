@../../AGENTS.md
@planning.md
@../development-style.md
@../unit-tests.md

# Weak HF tests plan

## Goal

Two existing HF tests cannot fail for the defects they are meant to catch:
the large-lattice stationarity test builds the Fock matrix from a fixed
density, diagonalizes it and checks that the resulting eigenspace commutes
with that same matrix (true by construction); the Davidson solver test starts
from the exact solution. Replace them with checks on the solver's own output:
[F(rho), rho] = 0 and the aufbau property for the converged density, and a
Davidson run that starts away from the solution. Test changes only; a library
defect they expose is handled separately.

## Dependencies

- 13-complex-from-list-plan.md

## Implementation steps

### 1. Stationarity and aufbau on the solver's converged density (large lattice)

**COMPLETED**

### 2. Davidson test from a rotated start density

**COMPLETED**
