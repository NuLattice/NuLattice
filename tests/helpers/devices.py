"""Run code on several forced CPU host devices in a fresh interpreter.

The number of host devices is fixed when jax initializes, so multi-device
checks cannot run inside the pytest process; they run in a subprocess.
"""

import os
import pathlib
import subprocess
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


def run_on_host_devices(code, n_devices, timeout=600):
    """Run python `code` with n_devices forced host devices; return the CompletedProcess."""
    env = dict(os.environ)
    flags = env.get("XLA_FLAGS", "")
    # first: XLA ignores flags after an unrecognized token, e.g. a stray "intra_op_parallelism_threads=4"
    env["XLA_FLAGS"] = f"--xla_force_host_platform_device_count={n_devices} {flags}".strip()
    env["JAX_PLATFORMS"] = "cpu"
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(REPO_ROOT), env.get("PYTHONPATH")]))
    return subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        env=env,
        timeout=timeout,
    )
