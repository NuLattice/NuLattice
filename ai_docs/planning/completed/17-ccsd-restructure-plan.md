@../../AGENTS.md
@planning.md
@../development-style.md
@../unit-tests.md

# CCSD restructure plan

## Goal

Move the JAX CCSD into the upstream module layout with the reference names,
parameter names and argument order, without changing any numbers:
`setup.py` and `t1Iter`/`t2Iter` move into `coupled_cluster.py`, the chunked
T2 kernels into `ccDgrams.py`; `setup.py`, `amplitudes.py` and
`CCM/__init__.py` are removed; `get_norm_ordered_int` becomes
`get_norm_ord_int`; parameters follow the reference (`thisL, holes, myTkin,
mycontact, my3body`; `t2Iter` order; `dtype=None`; `ccsd_solver` gets the
`t2initial` and `eps_t` slots, implemented in the solver-semantics step).
Documented exceptions: no `sparse`/`sparse_*` flags (operator objects), `sm`
and the T2 sharding arguments appended, JAX-only helpers. Upstream module
headers are restored; Vivek Booshan is added to the authors of
`coupled_cluster.py` and `ccDgrams.py`.

## Dependencies

- 16-ccsd-cherry-pick-plan.md

## Implementation steps

### 1. Tests

**COMPLETED**

Layout and signature parity with `_reference` (helper extended to jitted
functions); CCSD energies of contact cases bit-identical to the
cherry-picked state.

### 2. Moves and renames

**COMPLETED**


### 3. Author credit

**COMPLETED**

