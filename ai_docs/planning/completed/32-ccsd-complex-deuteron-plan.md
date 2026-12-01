@../../AGENTS.md
@planning.md
@../development-style.md
@../unit-tests.md

# Converging complex deuteron test plan

## Goal

`test_deuteron_complex_equals_exact_diagonalization` (smeared contact +
one-pion exchange, L = 2) fails because CCSD does not converge on it in
either code (CC-16/CC-18; the reference also diverges with the OPE scaled
down to 0.1, delta 0 and 0.5). Decided by Matthias (2026-11-30): use the
smeared deuteron with random single-particle phases instead,
T_pq e^{i(phi_p - phi_q)}, V_pqrs e^{i(phi_p + phi_q - phi_r - phi_s)}: complex
Hermitian, complex amplitudes, same spectrum as the real smeared case; the
reference converges in 35 iterations to exact diagonalization (1.4e-10).
Tolerances unchanged.

## Dependencies

- 31-ccsd-diis10-steps-plan.md

## Implementation steps

### 1. Test update: phase-transformed smeared deuteron vs exact diagonalization

**COMPLETED**
