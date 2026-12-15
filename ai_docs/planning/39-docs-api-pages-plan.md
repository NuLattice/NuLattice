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

Fix the docstrings that Sphinx warns about and those that render wrongly
without a warning. Docstrings that `_reference` shares get the same fix.
Check: no docstring warnings; no literal `:param` or `$` in the output; the
code without docstrings is unchanged.

### 2. Pages for the undocumented modules

Add `HF.davidson` to the Hartree Fock section, `operators.jax_adapters` to
the Operators section, and a Utilities section with `utils._jax_types`.
Show constructor parameters and base classes of classes. Check: every
module in `NuLattice` (without `_reference`) has a page, and every function
and class in them is listed.
