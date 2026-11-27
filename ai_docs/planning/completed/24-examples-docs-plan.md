@../../AGENTS.md
@planning.md
@../development-style.md
@../unit-tests.md

# Examples and docs plan

## Goal

Make the examples, benchmarks, notebooks and docs run with the migrated API
(minimal edits only): HF scripts pass operator objects (`from_list`, `None` for
an absent term) instead of legacy lists; CCSD scripts drop the removed
`sparse=` keyword; the deuteron benchmark imports `pAB`/`pIJ` from the numpy
reference; the HF benchmark's assert works with numpy 2.5 (`np.round`);
`docs/requirements.txt` gets jax; Sphinx pages list only existing functions.

## Dependencies

- 23-ccsd-complex-plan.md

## Implementation steps

### 1. HF example and benchmark

**COMPLETED**

### 2. CCSD examples, reproduction scripts and benchmarks

**COMPLETED**

### 3. Notebooks (same code-cell edits)

**COMPLETED**

### 4. Docs

**COMPLETED**
