"""CCSD module layout and signatures match the reference (upstream) layout.

Decided interface: same module locations, names, parameter names and order as
NuLattice._reference.CCM; documented exceptions are data-structure changes (operator
objects instead of lists/sparse matrices, so no `sparse`/`sparse_*` flags), JAX-only
parameters appended at the end, and JAX-only helpers.
"""

import importlib

import pytest

from NuLattice._reference.CCM import coupled_cluster as reference_cc
from NuLattice._reference.CCM import three_body_utils as reference_tbu
from tests.helpers import signatures

jax_cc = importlib.import_module("NuLattice.CCM.coupled_cluster")
jax_tbu = importlib.import_module("NuLattice.CCM.three_body_utils")

NO_CHANGE = {"removed": set(), "appended": set(), "renamed": {}}
CC_EXCEPTIONS = {
    "get_fock_matrices": NO_CHANGE,
    "get_all_interactions": {"removed": {"sparse"}, "appended": set(), "renamed": {}},
    "ccsd_energy": NO_CHANGE,
    "get_ref_energy": NO_CHANGE,
    "t1Init": NO_CHANGE,
    "t2Init": NO_CHANGE,
    # the reference passes precomputed v_ppph intermediates, the JAX code the sparse v_ppph operator
    "t1Iter": {"removed": {"sparse", "dtype"}, "appended": set(), "renamed": {"v_ppph_results": "v_ppph"}},
    "t2Iter": {"removed": {"sparse", "dtype"}, "appended": {"shard_pphh", "shard_phph"},
               "renamed": {"v_ppph_results": "v_ppph"}},
    "ccsd_solver": {"removed": {"sparse"}, "appended": {"sm"}, "renamed": {}},
    "get_norm_ord_int": {"removed": {"sparse"}, "appended": {"dtype"}, "renamed": {}},
    "get_norm_ordered_ham": {"removed": {"sparse"}, "appended": set(), "renamed": {}},
}
CC_JAX_ONLY = {"error_dot"}
TBU_EXCEPTIONS = {
    "get_3NF": NO_CHANGE,
    "get_3NF_Eref": NO_CHANGE,
    "get_3NF_fock": NO_CHANGE,
    "get_3NF_tbme": {"removed": {"sparse_pppp", "sparse_ppph"}, "appended": set(), "renamed": {}},
}
TBU_REFERENCE_ONLY = {"order_state"}
TBU_JAX_ONLY = {"expand_permutations_kernel"}
CCDGRAMS_KERNELS = {"add_AB", "add_IJ", "add_AB_IJ", "cond_sharding_constraint", "t2_X", "t2_H2_ppph",
                    "t2_H2_pppp", "t2_final_step", "t2_H2_dense_part1", "t2_H2_dense_part2", "t2_H2_dense_part3"}

CASES = [(jax_cc, reference_cc, name, exc) for name, exc in CC_EXCEPTIONS.items()] + [
    (jax_tbu, reference_tbu, name, exc) for name, exc in TBU_EXCEPTIONS.items()
]
IDS = [f"{jax_mod.__name__.split('.')[-1]}.{name}" for jax_mod, _, name, _ in CASES]


def test_public_functions_are_documented():
    """Public CCSD functions are shared with the reference or documented exceptions."""
    assert signatures.public_functions(reference_cc) == set(CC_EXCEPTIONS)
    assert signatures.public_functions(jax_cc) == set(CC_EXCEPTIONS) | CC_JAX_ONLY
    assert signatures.public_functions(reference_tbu) == set(TBU_EXCEPTIONS) | TBU_REFERENCE_ONLY
    assert signatures.public_functions(jax_tbu) == set(TBU_EXCEPTIONS) | TBU_JAX_ONLY


def test_kernels_live_in_ccDgrams():
    """The chunked T2 kernels are in NuLattice.CCM.ccDgrams; the setup/amplitudes modules are gone."""
    ccdgrams = importlib.import_module("NuLattice.CCM.ccDgrams")
    assert CCDGRAMS_KERNELS <= signatures.public_functions(ccdgrams)
    for gone in ("NuLattice.CCM.setup", "NuLattice.CCM.amplitudes"):
        with pytest.raises(ModuleNotFoundError):
            importlib.import_module(gone)


@pytest.mark.parametrize("jax_mod, reference_mod, name, exc", CASES, ids=IDS)
def test_jax_only_parameters_come_last(jax_mod, reference_mod, name, exc):
    """JAX-only parameters follow all reference parameters."""
    params = signatures.parameter_names(getattr(jax_mod, name))
    assert signatures.appended_after_reference(params, exc["appended"]), params


@pytest.mark.parametrize("jax_mod, reference_mod, name, exc", CASES, ids=IDS)
def test_reference_parameter_names_and_order(jax_mod, reference_mod, name, exc):
    """The non-JAX-only parameters equal the reference parameters (removals and renames documented)."""
    expected = [exc["renamed"].get(p, p) for p in signatures.parameter_names(getattr(reference_mod, name))
                if p not in exc["removed"]]
    params = signatures.parameter_names(getattr(jax_mod, name))
    assert signatures.reference_part(params, exc["appended"]) == expected
