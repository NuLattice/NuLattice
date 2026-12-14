import pathlib
import subprocess
import sys

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
REFERENCE_MODULES = sorted(
    ".".join(path.relative_to(REPO_ROOT).with_suffix("").parts)
    for path in (REPO_ROOT / "NuLattice" / "_reference").rglob("*.py")
)

PROBE = (
    "import importlib, sys; importlib.import_module({module!r}); "
    "print(sorted(m for m in sys.modules if m.startswith('NuLattice.') "
    "and not m.startswith('NuLattice._reference')))"
)


def test_reference_modules_found():
    """The module discovery finds the reference tree (guards against a vacuous pass)."""
    assert "NuLattice._reference.CCM.coupled_cluster" in REFERENCE_MODULES
    assert "NuLattice._reference.HF.hartree_fock" in REFERENCE_MODULES


@pytest.mark.parametrize("module", REFERENCE_MODULES)
def test_reference_module_is_isolated(module):
    """Importing a _reference module in a fresh interpreter loads no optimized NuLattice module."""
    result = subprocess.run(
        [sys.executable, "-c", PROBE.format(module=module)],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]", f"{module} loads {result.stdout.strip()}"
