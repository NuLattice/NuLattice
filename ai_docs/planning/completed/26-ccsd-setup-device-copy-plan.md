@../../AGENTS.md
@planning.md
@../development-style.md
@../unit-tests.md

# CCSD setup device copy plan

## Goal

`get_fock_matrices` takes the trace of the dense numpy block `v_phph` with
`jnp.einsum`. Under jax 0.7.1 this puts two copies of the block on the device
(one under jax 0.5.0); for the largest HPC-paper points (block 32.5 GB) the
CCSD setup then runs out of GCD memory. Put the block on the device once
(`jax.device_put`) before the trace. No change to results.

Decided by Matthias (2026-11-30): a `fix:` without a preceding test (the
effect is GPU memory only); the evidence goes into the commit message.

## Dependencies

- 25-ref-20Ne-plan.md

## Implementation steps

### 1. `jax.device_put(v_phph)` before the phph trace

**COMPLETED**
