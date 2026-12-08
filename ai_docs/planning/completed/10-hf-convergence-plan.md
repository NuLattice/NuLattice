@../../AGENTS.md
@planning.md
@../development-style.md
@../unit-tests.md

# HF convergence criterion plan

## Goal

Make the JAX HF stopping criterion the reference's: the summed absolute
change of the **unmixed** density, Σ|ρ_new − ρ_old| (hf-fix 97bbc31). The JAX
code measures the change of the mixed density, i.e. mix·Σ|ρ_new − ρ_old|,
so it stops earlier for small mixing and the meaning of `eps` depends on
`mix`.

Not changed: `solve_HF(max_iter=0)` raises `UnboundLocalError` in both the
JAX code and the reference (VERIFIED), so the two agree; changing it is not
part of this step.

## Dependencies

- 9-hf-density-order-plan.md

## Implementation steps

### 1. Tests

**COMPLETED**

First-iteration density change independent of `mix` and equal to the
reference's; iteration count equal to the reference (dense eigensolver);
converged energy independent of `mix`; `max_iter=1` returns
`converged=False`.

### 2. Divide the residual by the mixing parameter

**COMPLETED**

