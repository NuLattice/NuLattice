@../../AGENTS.md
@planning.md
@../development-style.md
@../unit-tests.md

# CCSD three-body reorder sign plan

## Goal

`get_3NF` reorders a ket/bra of type (h,p,p) or (h,h,p) with the cyclic
permutations [1,2,0] and [2,0,1], which are even, but applies sign -1, so
half of the entries of every mixed 3-body block have the wrong sign (CC-5).
Invisible for on-site contact 3NFs on closed shells, wrong in general.

## Dependencies

- 20-ccsd-amplitude-diagrams-plan.md

## Implementation steps

### 1. Sign +1 for the cyclic reorders (CC-5)

**COMPLETED**
