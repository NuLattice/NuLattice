@../../AGENTS.md
@planning.md
@../development-style.md
@../unit-tests.md

# Sharding errors plan

## Goal

Sizes that the device mesh does not divide must give a clear `ValueError`
(padding is planned separately and not implemented now). With the pinned jax
0.7.1, `ShardingManager.prepare` already raises such a `ValueError` from
`jax.device_put` / `jax.make_array_from_callback`, naming the mesh, the
partition spec, the dimension, the required divisor and the full shape
(checked); no change is needed there, the tests pin this behaviour. HF keeps its
restriction to one-dimensional meshes, but the `assert` in `_prepare_inputs`
(stripped under `python -O`) becomes a `ValueError` that tells the user to use
`ShardingManager(1, N)`.

## Dependencies

- 14-hf-weak-tests-plan.md

## Implementation steps

### 1. Tests on forced host devices

**COMPLETED**

Non-divisible axes (1D and 2D meshes, particle- and hole-like sizes, HF element
count) raise `ValueError`; divisible and replicated arrays are placed; HF sharded
equals unsharded; HF with a 2D mesh raises `ValueError`.

### 2. HF: `assert` → `ValueError`

**COMPLETED**

