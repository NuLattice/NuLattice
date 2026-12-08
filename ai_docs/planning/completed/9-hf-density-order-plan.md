@../../AGENTS.md
@planning.md
@../development-style.md
@../unit-tests.md

# HF density index order plan

## Goal

Fix the JAX HF contractions for complex densities. With
`dens[p,q] = <a+_q a_p>` (the convention `C C^dagger` the code builds), the
fused two- and three-body kernels read the density transposed, which is
invisible for real densities but gives wrong mean fields, energies and
converged determinants for complex ones (same defect as fixed in the
reference by hf-fix 6ec9daa/b64a99f). `make_HF_ham` also drops the imaginary
part of a complex one-body operator when the density is real (hf-fix
a26a0f2).

## Dependencies

- 8-hf-signature-plan.md

## Implementation steps

### 1. Tests with an independent oracle

**COMPLETED**

Exact Fock-space expectation values (N=8, A=3, random complex Hermitian
T/V, real W): `HF_energy` of random complex determinants; the solver's
converged determinant is the exact HF minimum. Two- and three-body mean
fields vs `_reference` for a random complex Hermitian density;
`make_HF_ham` with complex T and a real density.

### 2. Two-body kernel index order

**COMPLETED**


### 3. Three-body kernel index order

**COMPLETED**


### 4. `make_HF_ham` dtype

**COMPLETED**

