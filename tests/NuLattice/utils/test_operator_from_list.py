"""Operator.from_list keeps the value dtype of the legacy list (complex values stay complex)."""

import numpy as np
import pytest

from NuLattice.operators import jax_adapters
from NuLattice.utils._jax_types import OneBodyOperator, ThreeBodyOperator, TwoBodyOperator
from tests.helpers import hamiltonians

N = 8


@pytest.fixture(scope="module")
def complex_lists():
    """Random complex Hermitian one- and two-body lists and a real three-body list on 8 states."""
    return hamiltonians.random_complex_hamiltonian(N, seed=5)


@pytest.mark.parametrize("cls, position", [(OneBodyOperator, 0), (TwoBodyOperator, 1)], ids=["one", "two"])
def test_from_list_keeps_complex_values(complex_lists, cls, position):
    """Complex values (Python and numpy complex) survive from_list with their imaginary parts."""
    elements = complex_lists[position]
    rank = len(elements[0]) - 1
    expected = np.array([row[rank] for row in elements])
    for values in (elements, [[*row[:rank], np.complex128(row[rank])] for row in elements]):
        op = cls.from_list(values, N)
        np.testing.assert_array_equal(np.asarray(op.values), expected)
        np.testing.assert_array_equal(np.asarray(op.indices), np.array([row[:rank] for row in elements]))


def test_from_list_real_values_stay_float64(complex_lists):
    """Real lists (float or integer values) still give float64 values, as before."""
    w = complex_lists[2]
    op = ThreeBodyOperator.from_list(w, N)
    assert np.asarray(op.values).dtype == np.float64
    np.testing.assert_array_equal(np.asarray(op.values), np.array([row[6] for row in w]))
    integer_valued = OneBodyOperator.from_list([[0, 1, 2], [1, 0, 2]], N)
    assert np.asarray(integer_valued.values).dtype == np.float64


def test_jax_adapters_one_body_round_trip(complex_lists):
    """one_body_from_list -> to_list returns the complex list unchanged."""
    t = complex_lists[0]
    op = jax_adapters.one_body_from_list(t, N)
    back = op.to_list()
    assert sorted((int(a), int(b), complex(v)) for a, b, v in back) == sorted((a, b, complex(v)) for a, b, v in t)
