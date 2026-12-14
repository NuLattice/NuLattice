@../../AGENTS.md
@planning.md
@../development-style.md
@../unit-tests.md

# Docs author list and version 2.0 plan

## Goal

The title page of the documentation PDF (`make latexpdf`) lists five authors
(`author` in `docs/source/conf.py`, also used for `copyright`), and Vivek
Booshan is missing. Decided by Matthias (2026-12-13): the title page and the
copyright line say "The NuLattice authors" (as LICENSE), and a separate
Authors page at the end of the documentation lists all authors in
alphabetical order by last name, including Vivek Booshan.

## Dependencies

- 37-requirements-script-plan.md

## Implementation steps

### 1. Authors page and title-page author

**COMPLETED**

Set `author` and `copyright` in `docs/source/conf.py` to "The NuLattice
authors"; add `docs/source/authors.rst` and list it last in the toctree of
`docs/source/index.rst`. Check: `make latexpdf` and `make html` build; the
PDF title page shows "The NuLattice authors" and the Authors chapter comes
after the API reference.

### 2. Version number 2.0

**COMPLETED**

Added by Matthias (2026-12-14): set `release` in `docs/source/conf.py` to
2.0 (the JAX migration is NuLattice v2). Check: the PDF title page shows
"Release 2.0".
