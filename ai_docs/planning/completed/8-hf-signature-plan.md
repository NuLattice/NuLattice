@../../AGENTS.md
@planning.md
@../development-style.md
@../unit-tests.md

# HF signature plan

## Goal

Restore the reference interface of the public JAX HF functions: the
reference call `solve_HF(op1, op2, op3, dens, mix, eps, max_iter, verbose)`
keeps its meaning (today `davidson_max_iter` sits before `verbose`), and the
reference parameter names `nstat`, `hole`, `dens` are used again in
`init_density`, `HF_energy`, `make_HF_ham`, `solve_HF`. Documented
exceptions: `w3_sparse` removed (operator objects), JAX-only parameters
(`davidson_max_iter`, `sm`, `diagonalizer`, `keep_all_orbitals`) appended.

## Dependencies

- 7-stopping-rule-reference-plan.md

## Implementation steps

### 1. Signature-parity test

**COMPLETED**

Reusable helper (`tests/helpers/signatures.py`) and a test comparing the
public functions with `_reference`: JAX-only parameters last; reference
parameter names and order.

### 2. Move `davidson_max_iter` after `verbose`

**COMPLETED**


### 3. Rename the public parameters to the reference names

**COMPLETED**

Signatures, bodies and docstrings; private helpers unchanged.
