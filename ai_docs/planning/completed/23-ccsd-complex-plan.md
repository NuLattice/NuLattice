@../../AGENTS.md
@planning.md
@../development-style.md
@../unit-tests.md

# Complex CCSD plan

## Goal

The reference CCSD supports complex Hamiltonians (`dtype` follows the inputs;
complex conjugates in the energy, the T1/T2 diagrams and the DIIS products);
the JAX CCSD drops imaginary parts or omits the conjugates (CC-4, CC-8).
Bring the JAX CCSD in line: complex values kept through setup and solver,
conjugates where the reference has them, complex-safe DIIS.

## Dependencies

- 22-ccsd-solver-semantics-plan.md

## Implementation steps

### 1. Test correction

**COMPLETED**

The complex normal-ordering comparison must call the reference with
`dtype=complex` (otherwise the reference itself drops Im).

### 2. Complex values through setup and solver (dtype plumbing)

**COMPLETED**

### 3. Conjugates in energy, T1 and T2 diagrams as in the reference

**COMPLETED**

### 4. Complex-safe DIIS

**COMPLETED**
