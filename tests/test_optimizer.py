import jax
import jax.numpy as jnp
import numpy as np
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
    params = VState.init(model, x, key=jax.random.key(0)).params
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

    for optimizer in (sr(shift=shift), minsr(shift=shift, mu=0)):
        step, _ = optimizer.update(
            residual, optimizer.init(params), params, model=model, x=x, sqrtw=sqrtw, backward=3
        )
        np.testing.assert_allclose(ravel_pytree(step)[0], ref, atol=1e-7)
