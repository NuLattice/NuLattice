@../../AGENTS.md
@planning.md
@../development-style.md
@../unit-tests.md

# Docs API pages and docstring formatting plan

## Goal

`solve_HF` and the other Hartree-Fock functions take `OneBodyOperator`,
`TwoBodyOperator`, and `ThreeBodyOperator`, but the v2.0 documentation does
not say how to build them: `operators/jax_adapters.py`,
`utils/_jax_types.py`, and `HF/davidson.py` have no page. In addition,
several docstrings do not render correctly (parameter lists run together,
broken lists, LaTeX formulas printed as text). Requested by Matthias
(2026-12-15).

## Dependencies

- 38-docs-authors-plan.md

## Implementation steps

No code changes, only docstrings and `docs/source`. Check for every step:
`make html` and `make latexpdf` build.

### 1. Docstring formatting

**COMPLETED**

Fix the docstrings that Sphinx warns about and those that render wrongly
without a warning. Docstrings that `_reference` shares get the same fix.
Check: no docstring warnings; no literal `:param` or `$` in the output; the
code without docstrings is unchanged.

### 2. Pages for the undocumented modules

**COMPLETED**

Add `HF.davidson` to the Hartree Fock section, `operators.jax_adapters` to
the Operators section, and a Utilities section with `utils._jax_types`.
Show constructor parameters and base classes of classes. Check: every
module in `NuLattice` (without `_reference`) has a page, and every function
and class in them is listed.

### 3. Docstrings lost in the JAX migration

**COMPLETED**

Port the docstrings of the CCSD setup functions, `t2Iter`, and the
three-body utilities from `_reference` and adapt them to the JAX versions
(operator types, no `sparse` option). Document the Pauli spin and isospin
operators, also in `_reference`. Decided by Matthias (2026-12-15):
`constants`, `constants_NLEFT`, and `references` get no docstrings, and the
docstring of `t2_final_step` stays as it is.

### 4. Smaller docstring problems

**COMPLETED**

`nstast` and `mylist` in the FCI module, `spinL`, `min_val` of
`shortRangeV_3body`, `state` of `site2index`; docstrings for `error_dot`
and `cond_sharding_constraint`. Shared docstrings also in `_reference`.

### 5. Check for garbled text

**COMPLETED**

Read the docstrings, the HTML, and the PDF for garbled text and fix what
turns up.
