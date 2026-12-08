import itertools

import numpy as np
import pytest

from NuLattice._reference.CCM import three_body_utils as tbu

BLOCK_NAMES = ["w_ppp_pph", "w_ppp_phh", "w_pph_pph", "w_ppp_hhh", "w_pph_phh",
               "w_pph_hhh", "w_phh_phh", "w_phh_hhh", "w_hhh_hhh"]
NSTAT = 8
HOLES = [0, 2, 3, 6]  # interleaved with the particles 1, 4, 5, 7
PARTICLES = [i for i in range(NSTAT) if i not in HOLES]


def _perm_sign(perm):
    """Sign of a permutation of range(len(perm))."""
    sign, perm = 1, list(perm)
    for i in range(len(perm)):
        while perm[i] != i:
            j = perm[i]
            perm[i], perm[j] = perm[j], perm[i]
            sign = -sign
    return sign


@pytest.fixture(scope="module")
def synthetic_three_body():
    """Random real-symmetric 3-body operator on 8 states as (list, dense antisymmetric tensor)."""
    rng = np.random.default_rng(3)
    trip = list(itertools.combinations(range(NSTAT), 3))
    m = rng.standard_normal((len(trip), len(trip)))
    m = 0.5 * (m + m.T)
    elements = [[*k, *b, m[i, j]] for i, k in enumerate(trip) for j, b in enumerate(trip)]
    dense = np.zeros((NSTAT,) * 6)
    for i, k in enumerate(trip):
        for j, b in enumerate(trip):
            for pk in itertools.permutations(range(3)):
                for pb in itertools.permutations(range(3)):
                    index = tuple(k[x] for x in pk) + tuple(b[x] for x in pb)
                    dense[index] = _perm_sign(pk) * _perm_sign(pb) * m[i, j]
    return elements, dense


@pytest.mark.parametrize("block", range(len(BLOCK_NAMES)), ids=BLOCK_NAMES)
def test_get_3NF_blocks_match_antisymmetric_tensor(synthetic_three_body, block):
    """Every get_3NF block equals the antisymmetrized dense tensor (holes interleaved with particles).

    Tolerance 1e-12: pure data movement and signs, no arithmetic.
    """
    elements, dense = synthetic_three_body
    result = tbu.get_3NF(PARTICLES, HOLES, elements)[block]
    name = BLOCK_NAMES[block]
    spaces = [PARTICLES if t == "p" else HOLES for t in name[2:5] + name[6:9]]
    expected = dense[np.ix_(*spaces)]
    got = np.zeros(expected.shape)
    for *index, value in result:
        got[tuple(int(x) for x in index)] += value
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-12)
