"""ref_20Ne_gs: Ne20 lattice reference state of five alpha clusters (one per site)."""

import pytest

from NuLattice import lattice, references

SITES = {(0, 0, 0), (0, 0, 1), (0, 0, 2), (1, 0, 1), (0, 1, 1)}


@pytest.mark.parametrize("L", [3, 4])
def test_ref_20Ne_gs_maps_to_20_distinct_holes(L):
    """On L = 3 and 4 the reference state gives 20 distinct hole indices."""
    holes = references.reference_to_holes(references.ref_20Ne_gs, lattice.get_sp_basis(L))
    assert len(holes) == 20
    assert len(set(holes)) == 20


def test_ref_20Ne_gs_is_five_alpha_clusters():
    """Each of the five sites holds all four spin-isospin states (an alpha cluster), in the order of ref_4He_gs."""
    ref = references.ref_20Ne_gs
    assert len(ref) == 20
    assert {tuple(s[:3]) for s in ref} == SITES
    alpha_order = [s[3:] for s in references.ref_4He_gs]
    for k in range(5):
        cluster = ref[4 * k: 4 * k + 4]
        assert len({tuple(s[:3]) for s in cluster}) == 1
        assert [s[3:] for s in cluster] == alpha_order
