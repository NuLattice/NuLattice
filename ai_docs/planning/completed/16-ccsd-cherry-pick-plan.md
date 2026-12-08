@../../AGENTS.md
@planning.md
@../development-style.md
@../unit-tests.md

# Bring in the JAX CCSD plan

## Goal

Bring Vivek Booshan's JAX CCSD into the migration branch unchanged by
cherry-picking `acbc35b` ("pull in the new ccsd logic"; whole `NuLattice/CCM`
tree), keeping his authorship. The optimized `NuLattice/CCM` numpy copy is
replaced by his files; the numpy reference stays in `NuLattice/_reference/CCM`
(independent since the reference isolation step). Restructuring to the
upstream layout, the comparison tests and the fixes follow in the next steps.

## Dependencies

- 15-sharding-errors-plan.md

## Implementation steps

### 1. Cherry-pick `acbc35b`

**COMPLETED**

Conflicts in `coupled_cluster.py` and `three_body_utils.py` are resolved by
taking his files wholesale. The isolation test and the existing suite stay
green.
