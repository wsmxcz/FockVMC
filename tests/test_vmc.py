import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from jax.flatten_util import ravel_pytree

from fvmc import VMC, Batch, VState, expect, load
from fvmc.hilbert import SpinSector
from fvmc.model import RBM
from fvmc.operator import SpinHamiltonian
from fvmc.optimizer import grad, minsr
from fvmc.sampler import ExactSampler, MCSampler
from fvmc.utils import Logger


def test_variational_update():
    """Check the exact energy and update against the Rayleigh quotient."""
    sector = SpinSector(3)
    ham = SpinHamiltonian(sector, [[0, 1], [1, 2]], 1.0, field=np.tile([0.2, 0.15, 0.3], (3, 1)))
    x = sector.enumerate()
    matrix = ham.matrix(x).toarray()
    state = VState.init(RBM(), x, key=jax.random.key(0))
    vector, unpack = ravel_pytree(state.params)

    def energy(p):
        psi = jnp.exp(state.model.apply({"params": unpack(p)}, x))
        return (jnp.vdot(psi, matrix @ psi) / jnp.vdot(psi, psi)).real

    value, force = jax.value_and_grad(energy)(vector)
    sampler = ExactSampler(x)
    obs = expect(state, sampler, {"energy": ham})["obs"]["energy"]
    np.testing.assert_allclose(obs["mean"], value, atol=1e-11)

    optimizer = grad(optax.sgd(0.01))
    vmc = VMC.init(state, ham, sampler, optimizer, batch=Batch(forward=3, backward=3))
    vmc.step()
    np.testing.assert_allclose(ravel_pytree(state.params)[0], vector - 0.01 * force, atol=1e-11)


@pytest.mark.parametrize("beta", [None, 0.5])
def test_restart(tmp_path, beta):
    """A resumed run must reproduce the next sampled update and log step."""
    sector = SpinSector(4, total=0)
    ham = SpinHamiltonian(sector, [[0, 1], [1, 2], [2, 3]], 1.0)
    x = sector.enumerate()
    state = VState.init(RBM(), x, key=jax.random.key(0))
    proposal = sector if beta is None else ham
    sampler = MCSampler.init(
        proposal, state, key=jax.random.key(1), x=x, thermal_steps=0, alpha=None, beta=beta
    )
    vmc = VMC.init(state, ham, sampler, minsr(optax.sgd(0.01)))
    vmc.run(1, path=tmp_path)
    restored = load(tmp_path)
    vmc.step()
    restored.run(1, path=tmp_path)
    np.testing.assert_array_equal(restored.sampler.alpha, vmc.sampler.alpha)
    np.testing.assert_array_equal(restored.sampler.x, vmc.sampler.x)
    np.testing.assert_allclose(
        ravel_pytree(restored.state.params)[0], ravel_pytree(state.params)[0], atol=1e-11
    )
    np.testing.assert_array_equal(Logger(tmp_path / "history.jsonl").read()["step"], [0, 1])
