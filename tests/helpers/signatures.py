"""Compare public function signatures of an optimized module with its _reference twin.

Used by the signature-parity tests: reference parameters must come first, with the
same names and order; documented exceptions list removed and appended parameters.
"""

import inspect


def public_functions(module):
    """Names of the public functions defined in module itself (not imported, no leading underscore)."""
    return {
        name
        for name, func in inspect.getmembers(module, inspect.isfunction)
        if func.__module__ == module.__name__ and not name.startswith("_")
    }


def parameter_names(func):
    """Parameter names of func in declaration order."""
    return list(inspect.signature(func).parameters)


def appended_after_reference(jax_params, appended):
    """True if every parameter in `appended` comes after all other parameters of jax_params."""
    own = [i for i, p in enumerate(jax_params) if p not in appended]
    extra = [i for i, p in enumerate(jax_params) if p in appended]
    return not own or not extra or max(own) < min(extra)


def reference_part(jax_params, appended):
    """The jax parameters that are not documented JAX-only additions, in order."""
    return [p for p in jax_params if p not in appended]
