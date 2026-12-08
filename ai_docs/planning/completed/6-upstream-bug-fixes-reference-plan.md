@../../../AGENTS.md
@../planning.md
@../../development-style.md
@../../unit-tests.md

# Upstream CCSD bug fixes in the reference plan

## Goal

Mirror the four fixes of the upstream-side branch `fix/ccsd-upstream-bugs`
into `NuLattice/_reference/` (and the numpy copies still in the optimized
tree): `get_3NF` files (p,h,h)|(h,h,h) elements into `w_phh_hhh`;
`sparse_to_list_3body` returns its list; `ccsd_solver` returns the last
iterate on divergence/NaN; dense CCSD normal ordering with a 3NF no longer
crashes. The upstream branch carries only the fixes; the tests live here.

## Dependencies

- 5-test-plumbing-plan.md

## Implementation steps

### 1. Tests against `_reference`

**COMPLETED**

One test per defect; all fail before the mirror.

### 2. Mirror the upstream commits

**COMPLETED**

Apply each upstream commit unchanged to `_reference` and to the numpy copy.
