@../../AGENTS.md
@planning.md
@../development-style.md
@../unit-tests.md

# Test plumbing plan

## Goal

Provide the minimum shared test infrastructure for the reference-vs-JAX
comparison tests of the following steps: plain `pytest` works from the repo
root, a `multidevice` marker exists, and shared helpers build the test
Hamiltonians (lattice contacts with and without the NNN three-body contact,
smeared contact, one-pion exchange, random complex Hermitian operators on a
small Fock space) and run code on forced host devices in a subprocess. Only
what the tests use is added. Budget: fast tier < ~2 min, full suite < ~10 min
on a laptop CPU.

## Dependencies

- 4-sync-hf-fix-plan.md

## Implementation steps

### 1. pytest configuration

**COMPLETED**

`pythonpath = .` and the `multidevice` marker in `pytest.ini`.

### 2. Shared helpers

**COMPLETED**

`tests/helpers/`: Hamiltonian builders (from the numpy reference modules, so
both implementations receive identical inputs), reference-state holes, and a
subprocess runner with `XLA_FLAGS=--xla_force_host_platform_device_count=N`.
Further helpers are added by the steps that first need them.
