@../../AGENTS.md
@planning.md
@../development-style.md
@../unit-tests.md

# CCSD solver semantics plan

## Goal

Make the JAX `ccsd_solver` follow the reference solver's numerics and
interface (decided: interfaces and numerics as upstream, implementation
internals such as the deque DIIS storage kept): initial amplitudes
`t1initial`/`t2initial` honoured (CC-11), mixing
t = mixing·t_old + (1 − mixing)·t_new (CC-10), relative energy criterion
|ΔE|/|E| (CC-15), DIIS with max_diis − 1 error vectors (CC-9), the `eps_t`
stopping rule on the unmixed amplitude update, return of the last iterate on
divergence/NaN (CC-12) and of the energy as an array (CC-13). Tests are in
`tests/NuLattice/CCM/test_ccsd_solver.py`.

## Dependencies

- 21-ccsd-3nf-sign-plan.md

## Implementation steps

### 1. Initial amplitudes (CC-11)

**COMPLETED**

### 2. Mixing convention (CC-10)

**COMPLETED**

### 3. Relative energy criterion (CC-15)

**COMPLETED**

### 4. DIIS subspace size (CC-9)

**COMPLETED**

### 5. Amplitude stopping rule `eps_t`

**COMPLETED**

### 6. Divergence/NaN returns the last iterate (CC-12)

**COMPLETED**

### 7. Energy returned as array (CC-13)

**COMPLETED**
