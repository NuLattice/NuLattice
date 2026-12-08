@../../AGENTS.md
@planning.md
@../development-style.md
@../unit-tests.md

# Sync with upstream and the HF fix branch plan

## Goal

Bring the upstream changes since `90c60de` (PRs #13/#14: CCSD normal-ordering
fix and `t2initial`, 3NF HF block 7, few-body fix, machine-precision checks)
and the nine commits of `fix/hf-density-index-order` (HF density index order,
complex promotion, Fock dtype, hermiticity check, mixing-independent
convergence, g_A/ħc constants, `sparse1b_to_list`) into the migration branch,
both into the numpy modules that still live in the optimized tree and into the
numpy reference `NuLattice/_reference/`.

## Dependencies

- 3-reference-isolation-plan.md

## Implementation steps

### 1. Merge `fix/hf-density-index-order`

**COMPLETED**

Merge the branch unchanged. Conflicts only in `NuLattice/HF/hartree_fock.py`;
keep the JAX version there (its fixes are ported separately with tests).

### 2. Mirror the same diff into `_reference`

**COMPLETED**

Apply `git diff 90c60de fix/hf-density-index-order -- NuLattice/` to
`NuLattice/_reference/` unchanged. The isolation test and the existing suite
stay green.
