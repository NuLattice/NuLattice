@../../AGENTS.md
@planning.md
@../development-style.md
@../unit-tests.md

# CCSD amplitude diagram fixes plan

## Goal

Fix the two JAX amplitude diagrams that differ from the reference: the
v_pphh·t2 term of the X_hh intermediate in `t1Iter` lacks the factor 1/2
(CC-6) and the v_phph·t2 ring diagram of `t2Iter` has the wrong sign (CC-7).

## Dependencies

- 19-ccsd-interactions-plan.md

## Implementation steps

### 1. Factor 1/2 in X_hh (CC-6)

**COMPLETED**

### 2. Sign of the v_phph ring diagram (CC-7)

**COMPLETED**
