@../../AGENTS.md
@planning.md
@../development-style.md
@../unit-tests.md

# CCSD interaction setup fixes plan

## Goal

Fix the JAX CCSD setup defects found by the comparison tests:
`get_all_interactions` drops two-body elements whose ket or bra pair is stored
hole-first (the list stores i1<i2 by global index; the reference swaps (h,p) to
(p,h) with a sign), which empties or truncates v_phph, v_phhh and v_ppph for
every non-on-site interaction and every partially filled reference (CC-1); it
sizes its lookup tables by the largest index in the interaction instead of the
number of states (crash for an interaction that never touches the highest state
or is empty, CC-2); and `get_norm_ord_int` passes legacy lists where operator
objects are expected (crash, CC-3).

## Dependencies

- 18-ccsd-tests-plan.md

## Implementation steps

### 1. Swap (h,p)-ordered pairs before classifying (CC-1)

**COMPLETED**

### 2. Size the lookup tables by the number of states (CC-2)

**COMPLETED**

### 3. Build operators from the lattice lists in `get_norm_ord_int` (CC-3)

**COMPLETED**
