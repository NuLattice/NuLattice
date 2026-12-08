@../../AGENTS.md
@planning.md
@../development-style.md
@../unit-tests.md

# Merge NuLattice v1.3 plan

## Goal

Upstream `main` was tagged v1.3 (3c33481): upstream `main` 3ba5f84 plus
NuLattice/NuLattice#15-#18 (the hf-fix, the four reference CCSD/3NF fixes,
the CCSD stopping rule, `solve_HF` for `max_iter < 1`) and #19 (version
number 1.3). The migration branch has the content of #15-#18 but not the
commits of #16-#18 (the stack brought them into `_reference` with its own
commits), so the PR of the migration into upstream `main` conflicts in
three files. Merge v1.3 into the migration branch so that this PR has no
conflicts. Decided by Matthias (2026-12-08).

## Dependencies

- 34-sync-hf-fix-constants-plan.md

## Implementation steps

### 1. Merge the v1.3 tag (3c33481)

**COMPLETED**

Merge with a merge commit. The conflicts in `NuLattice/CCM/coupled_cluster.py`,
`NuLattice/CCM/three_body_utils.py` and `NuLattice/HF/hartree_fock.py` keep the
migration branch's version (the JAX code; the NumPy v1.3 code of these files
is in `NuLattice/_reference/`). The only file the merge changes is
`docs/source/conf.py` (`release = '1.3'`).

### 2. Checks

**COMPLETED**

`NuLattice/_reference/` equals `NuLattice/` of v1.3 once the import rewrite
of step 4.01 is undone. The full suite stays green.
