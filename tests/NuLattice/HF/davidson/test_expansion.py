"""Davidson expands its subspace by the plain residuals (no preconditioner), as the HPC paper describes."""

import jax.numpy as jnp
import numpy as np

from NuLattice.HF.davidson import _qr_with_completion, davidson_eigh


def test_one_step_expands_by_plain_residuals():
    """After one expansion step (max_iter=1) the Ritz values equal a numpy Rayleigh-Ritz oracle in
    span{X, R}: X = lowest Ritz vectors of the starting subspace, R = HX - X theta (rel 1e-10). The
    diagonal of H varies strongly, so a diagonal preconditioner would span a different subspace."""
    rng = np.random.default_rng(7)
    n, k = 40, 3
    a = rng.standard_normal((n, n))
    h = 0.5 * (a + a.T) + np.diag(np.linspace(-20.0, 20.0, n))
    guess = rng.standard_normal((n, k))

    start = np.zeros((n, 2 * k))
    start[:, :k] = guess
    start = np.asarray(_qr_with_completion(jnp.asarray(start)))
    theta, u = np.linalg.eigh(start.T @ h @ start)
    x = start @ u[:, :k]
    r = h @ x - x * theta[:k]
    basis, _ = np.linalg.qr(np.hstack([x, r]))
    expected = np.linalg.eigvalsh(basis.T @ h @ basis)[:k]

    vals, _ = davidson_eigh(jnp.asarray(h), k, jnp.asarray(guess), 1)
    np.testing.assert_allclose(np.asarray(vals), expected, rtol=1e-10)
