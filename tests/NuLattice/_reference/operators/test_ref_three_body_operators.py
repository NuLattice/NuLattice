import numpy as np
import scipy.sparse as sp

from NuLattice._reference.operators import three_body_operators as tbo


def test_sparse_to_list_3body_returns_matrix_entries():
    """sparse_to_list_3body returns [a,b,c,d,e,f,v] for every stored entry (row = abc, col = def)."""
    my_l, dim = 1, 4
    n = dim**3
    rng = np.random.default_rng(0)
    matrix = sp.csr_array((rng.standard_normal(7), (rng.integers(0, n, 7), rng.integers(0, n, 7))), shape=(n, n))
    matrix.sum_duplicates()
    coo = matrix.tocoo()
    expected = sorted(
        [i % dim, (i // dim) % dim, i // dim**2, j % dim, (j // dim) % dim, j // dim**2, v]
        for i, j, v in zip(coo.row, coo.col, coo.data)
    )
    result = tbo.sparse_to_list_3body(matrix, my_l)
    assert result is not None
    assert sorted([int(x) for x in row[:6]] + [row[6]] for row in result) == expected
