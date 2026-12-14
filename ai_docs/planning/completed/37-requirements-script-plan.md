@../../AGENTS.md
@planning.md
@../development-style.md
@../unit-tests.md

# Device-count script for sharded CCSD plan

## Goal

The NuLattice HPC paper says that NuLattice includes a `requirements.py`
utility that enumerates the device counts compatible with the square
virtual mesh and the tensor dimensions of sharded CCSD. The script exists
only as `examples/requirements.py` on the `jax` branch of
vivek-booshan/NuLattice (0372bbf). Decided by Matthias (2026-12-12): port
it to `examples/requirements.py`, and fix what gives wrong results:

- `ccsd_solver` with `ShardingManager(q, q)` needs both the number of
  particle states and the number of hole states to be divisible by q;
  the script checks only the particle states.
- The shard length per particle axis on a q x q mesh is n_virt / q; the
  script prints n_virt / q^2.
- The memory report lists tensors that NuLattice does not have (tensor
  hypercontraction factors, without the 8-byte factor; V_mmhh; V_pph);
  those lines go.

## Dependencies

- 36-optional-aufbau-check-plan.md

## Implementation steps

### 1. Import the script

**COMPLETED**

Copy `examples/requirements.py` from vivek-booshan/NuLattice `jax`
(0372bbf) unchanged, with Vivek Booshan as author.

### 2. Expose the enumeration

**COMPLETED**

Move the loop over nodes and GPUs per node into a function that returns
the compatible configurations, with unchanged behavior, so that tests can
call it.

### 3. Tests

**COMPLETED**

- The configurations are exactly the square device counts q^2 (nodes x
  GPUs per node, at most 8 per node) for which q divides both the
  particle and the hole states, with shard length n_virt / q.
- On forced host devices, `ccsd_solver` with `ShardingManager(q, q)` runs
  exactly for the meshes the script lists (cases that fail on the hole
  axis, fail on the particle axis, and pass).

### 4. Fix the script

**COMPLETED**

Require the hole states to be divisible by q, print the per-axis shard
length, drop the report lines for tensors NuLattice does not have, and
describe the script in `examples/README.md`.
