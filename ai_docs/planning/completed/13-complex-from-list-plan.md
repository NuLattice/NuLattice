@../../AGENTS.md
@planning.md
@../development-style.md
@../unit-tests.md

# Complex-safe operator from_list plan

## Goal

`OneBodyOperator/TwoBodyOperator/ThreeBodyOperator.from_list` read the legacy
list into a float64 array, so a list with complex matrix elements (e.g. the
one-pion-exchange interactions) cannot be converted (TypeError). Take the value
dtype from the input: complex values stay complex, real (or integer) values
give float64 as before. Only this; other operator-type changes are deferred.

## Dependencies

- 12-davidson-aufbau-guard-plan.md

## Implementation steps

### 1. Tests

**COMPLETED**

Complex Python and numpy values survive `from_list`; real and integer lists
still give float64; `jax_adapters.one_body_from_list` round trip.

### 2. Value dtype from the input in `from_list`

**COMPLETED**

