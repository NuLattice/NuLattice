"""Build JAX operator objects from legacy lists without changing the value dtype.

Uses the operator constructors directly, so complex values stay complex
independently of the behaviour of the from_list class methods.
"""

import numpy as np

from NuLattice.utils._jax_types import OneBodyOperator, ThreeBodyOperator, TwoBodyOperator


def _build(cls, elements, rank, nstat):
    if not elements:
        return None
    indices = np.array([[int(x) for x in row[:rank]] for row in elements], dtype=np.int32)
    values = np.array([row[rank] for row in elements])
    return cls(indices, values, nstat)


def jax_operators(t_list, v_list, w_list, nstat):
    """(OneBodyOperator, TwoBodyOperator, ThreeBodyOperator) from lists; empty lists give None."""
    return (
        _build(OneBodyOperator, t_list, 2, nstat),
        _build(TwoBodyOperator, v_list, 4, nstat),
        _build(ThreeBodyOperator, w_list, 6, nstat),
    )
