import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from jax.flatten_util import ravel_pytree

from fvmc import VState
from fvmc.hilbert import SpinSector
from fvmc.model import RBM
from fvmc.optimizer import minsr, sr


@pytest.mark.parametrize("dtype", [jnp.float64, jnp.complex128])
def test_sr_direction(dtype):
    """Compare parameter-space SR and MinSR with the same dense normal equations."""
    x = SpinSector(3).enumerate()
    model = RBM(dtype=dtype)
    state = VState.init(model, x, key=jax.random.key(0))
    params = state.params
    vector, unpack = ravel_pytree(params)
    w = jnp.arange(len(x), dtype=float)
    w /= w.sum()
    sqrtw = jnp.sqrt(w)

    def coordinates(p):
        logpsi = model.apply({"params": unpack(p)}, x)
        return jnp.stack((logpsi.real, logpsi.imag)[: model.n_coords], axis=1)

    jac = jax.jacfwd(coordinates)(vector)
    jac -= jnp.einsum("n,ncp->cp", w, jac)
    tangent = (sqrtw[:, None, None] * jac).reshape(-1, vector.size)
    residual = jnp.sin(jnp.arange(len(x) * model.n_coords)).reshape(len(x), -1)
    residual = sqrtw[:, None] * (residual - w @ residual)
    shift = 0.1
    metric = tangent.T @ tangent + shift * np.eye(vector.size)
    ref = np.linalg.solve(metric, 2 * tangent.T @ residual.ravel())

    for method, optimizer in (
        ("SR", sr(optax.identity(), shift=shift)),
        ("MinSR", minsr(optax.identity(), shift=shift, mu=0)),
    ):
        updated, _, score = optimizer.update(
            state, optimizer.init(params), x, sqrtw, residual, backward=3
        )
        assert score.shape == w.shape and jnp.all(score >= 0)
        np.testing.assert_allclose(ravel_pytree(updated)[0] - vector, ref, atol=1e-7)

        if method == "MinSR":
            # Compare MinSR contributions with the explicit centered Jacobian.
            coeff = (2 * residual.ravel() - tangent @ ref) / shift
            terms = jnp.einsum(
                "icp,ic->ip", tangent.reshape(jac.shape), coeff.reshape(residual.shape)
            )
            expected = jnp.sum((terms - w[:, None] * ref) ** 2, axis=1)
            np.testing.assert_allclose(score, expected, atol=1e-8)
