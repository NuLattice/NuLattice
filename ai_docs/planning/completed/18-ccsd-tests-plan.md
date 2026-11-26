@../../AGENTS.md
@planning.md
@../development-style.md
@../unit-tests.md

# CCSD comparison tests plan

## Goal

Prove, function by function, that the JAX CCSD equals the numpy reference
`NuLattice._reference.CCM` on inputs that exercise every block and diagram, and
find every discrepancy. Tests only: no library change in this step; failures are
expected and each is recorded, decided by an independent oracle and fixed in
the following steps. Tolerances are fixed here with a stated reason and never
loosened.

## Dependencies

- 17-ccsd-restructure-plan.md

## Implementation steps

### 1. Shared helpers

**COMPLETED**

Block densification, the sparse argument format of `t1Iter`/`t2Iter`, named
Hamiltonians (contacts ± NNN 3NF, smeared contact, smeared + one-pion exchange),
and the deuteron exact-diagonalization oracle.

### 2. Setup level

**COMPLETED**

`get_all_interactions`, `get_fock_matrices`, `get_ref_energy`,
`get_norm_ordered_ham`, `get_norm_ord_int` vs the reference dense path;
closed/open shells, on-site and non-local interactions; sizing edge cases.

### 3. Three-body level

**COMPLETED**

`get_3NF`, `get_3NF_fock`, `get_3NF_Eref`, `get_3NF_tbme` on a synthetic dense
operator with interleaved holes.

### 4. One iteration and energy

**COMPLETED**

`t1Iter`/`t2Iter` on random blocks, each block alone, vs the reference dense and
sparse paths; antisymmetry; `ccsd_energy`; complex Hermitian blocks.

### 5. Solver level

**COMPLETED**

Deuteron oracle; energies per iteration; converged energies and amplitudes;
stopping rule (`eps_t`); initial amplitudes; CCS; divergence path; return type.

### 6. Regression

**COMPLETED**

Committed example outputs (figure 5, L=3).
