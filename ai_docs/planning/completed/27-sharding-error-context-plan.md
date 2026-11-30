@../../AGENTS.md
@planning.md
@../development-style.md
@../unit-tests.md

# Sharding error context plan

## Goal

A size that the device mesh does not divide raises JAX's own `ValueError`
from `jax.device_put` (mesh, partition spec, axis, divisor, full shape), which
does not say which NuLattice quantity is meant or what to do. Decided by
Matthias (2026-11-30): `ShardingManager.prepare` checks the sharded axes
itself and raises a `ValueError` that names the axis, its length and the
number of devices, says that CCSD shards the particle and hole state axes and
HF the operator matrix-element lists, and tells the user to choose a mesh that
divides them (padding is not implemented). Same exception type as before.

## Dependencies

- 26-ccsd-setup-device-copy-plan.md

## Implementation steps

### 1. Tests: the message names the quantities and the remedy

**COMPLETED**

### 2. Check the sharded axes in `prepare` before placing the array

**COMPLETED**
