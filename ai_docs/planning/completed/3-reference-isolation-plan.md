@../../AGENTS.md
@planning.md
@../development-style.md
@../unit-tests.md

# Reference isolation plan

## Goal

Make the numpy reference implementation in `NuLattice/_reference/` self-contained:
importing any `_reference` module must not load the optimized (JAX) modules of
`NuLattice`. Today several `_reference` modules import `NuLattice.CCM`,
`NuLattice.lattice`, `NuLattice.constants` and `NuLattice.operators`, so the
reference silently depends on the optimized tree (e.g. `_reference/CCM` uses the
optimized `CCM/ccDgrams.py`). Comparison tests between the reference and the
JAX code are only meaningful if the two are independent.

## Dependencies

None.

## Implementation steps

### 1. Isolation test

**COMPLETED**

Add `tests/NuLattice/_reference/test_isolation.py`: import every module under
`NuLattice/_reference/` in a fresh interpreter and assert that no `NuLattice.*`
module outside `_reference` is loaded (the package `NuLattice` itself is
allowed). Fails today.

### 2. Rewrite the `_reference` imports

**COMPLETED**

Rewrite `import`/`from` statements of `NuLattice.{CCM,lattice,constants,
operators,IMSRG}` inside `NuLattice/_reference/` to `NuLattice._reference.*`
(one mechanical `sed`; only import lines change). The isolation test passes and
the existing test suite stays green.
