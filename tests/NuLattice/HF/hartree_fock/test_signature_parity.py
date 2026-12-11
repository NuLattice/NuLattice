import pytest

from NuLattice.HF import hartree_fock as jax_hf
from NuLattice._reference.HF import hartree_fock as reference_hf
from tests.helpers import signatures

# Documented interface differences of the JAX HF module (decisions in the migration plan):
# removed: reference parameters dropped with the data-structure change (operator objects);
# appended: JAX-only parameters, allowed only after all reference parameters.
EXCEPTIONS = {
    "HF_energy": {"removed": {"w3_sparse"}, "appended": set()},
    "init_density": {"removed": set(), "appended": set()},
    "make_HF_ham": {"removed": set(), "appended": set()},
    "solve_HF": {"removed": set(), "appended": {"davidson_max_iter", "sm", "diagonalizer", "keep_all_orbitals",
                                                "check_aufbau"}},
}
# Public in the reference, private in the JAX module by decision.
REFERENCE_ONLY = {"HF_iter", "contract_2nf", "contract_3nf", "contract_3nf_sparse", "get_1body_matrix"}
# Public only in the JAX module.
JAX_ONLY = {"evaluate_slater_determinant_expectation_value"}


def test_public_functions_are_documented():
    """Every public function is either shared with the reference or a documented exception."""
    assert signatures.public_functions(reference_hf) == set(EXCEPTIONS) | REFERENCE_ONLY
    assert signatures.public_functions(jax_hf) == set(EXCEPTIONS) | JAX_ONLY


@pytest.mark.parametrize("name", sorted(EXCEPTIONS))
def test_jax_only_parameters_come_last(name):
    """JAX-only parameters follow all reference parameters, so positional reference calls keep their meaning."""
    jax_params = signatures.parameter_names(getattr(jax_hf, name))
    assert signatures.appended_after_reference(jax_params, EXCEPTIONS[name]["appended"]), jax_params


@pytest.mark.parametrize("name", sorted(EXCEPTIONS))
def test_reference_parameter_names_and_order(name):
    """The non-JAX-only parameters equal the reference parameters (minus documented removals), in order."""
    reference_params = [
        p for p in signatures.parameter_names(getattr(reference_hf, name)) if p not in EXCEPTIONS[name]["removed"]
    ]
    jax_params = signatures.parameter_names(getattr(jax_hf, name))
    assert signatures.reference_part(jax_params, EXCEPTIONS[name]["appended"]) == reference_params
