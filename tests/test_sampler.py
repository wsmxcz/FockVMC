import jax
import jax.numpy as jnp
import numpy as np

from fvmc import Batch, VState
from fvmc.hilbert import FermionSector, SpinSector
from fvmc.model import RBM
from fvmc.operator import Hubbard, SpinHamiltonian
from fvmc.sampler import HamSampler, MCSampler
from fvmc.utils import stats


def test_importance_sampling():
    """Check stationary chains, measurement densities, and importance weights."""
    sector = FermionSector(6, (1, 1))
    ham = Hubbard(sector, [[0, 1], [1, 2]], u=0.5)
    basis = sector.enumerate()
    matrix = ham.matrix(basis).toarray()
    wxy = np.abs(matrix - np.diag(np.diag(matrix)))
    d = wxy.sum(axis=1)
    model = RBM(sector, alpha=0, dtype=jnp.float64)
    state = VState.init(model, basis, key=jax.random.key(0))
    params = state.params
    params["visible"] = params["visible"].at[0].set(0.5 * np.log(2))
    # Relative amplitudes are 1 or 2, so equilibrium populations are integers.
    occ = np.any(basis == 0, axis=1)
    psi = 1.0 + occ
    born = psi**2 / np.sum(psi**2)
    lookup = {tuple(x): i for i, x in enumerate(basis)}
    for proposal, alpha in ((sector, 2.0), (ham, 1.0)):
        rho = r = psi**2
        if proposal is ham:
            rho = d * psi**alpha
            r = 0.5 * (rho + wxy @ psi**alpha)
        x = np.repeat(basis, 128 * np.rint(rho).astype(int), axis=0)
        args = {"x": x, "key": jax.random.key(1), "thermal_steps": 0, "discard_steps": 0}
        sampler = (
            HamSampler.init(ham, state, alpha=alpha, **args)
            if proposal is ham
            else MCSampler.init(sector, state, **args)
        )
        samples, logpsi, logr, _, _ = sampler.measure(state, {})

        # Independent chains start at equilibrium; no burn-in or time-series fit.
        for data, ref in ((sampler.x, rho), (samples, r)):
            index = np.array([lookup[tuple(y)] for y in np.asarray(data)])
            p = ref / ref.sum()
            freq = np.bincount(index, minlength=len(basis)) / len(x)
            error = 6 * np.sqrt(p * (1 - p) / len(x)) + 1 / len(x)
            np.testing.assert_array_less(np.abs(freq - p), error)
        np.testing.assert_allclose(
            logr,
            np.log(r[index]) - 0.5 * alpha * np.log(2),
            atol=1e-12,
        )

        logpsi, logr = map(np.asarray, (logpsi, logr))
        w = np.exp(2 * logpsi.real - logr)
        w /= w.sum()
        ref = born @ occ
        mean = w @ occ[index]
        error = 6 * np.sqrt(np.sum(w**2 * (occ[index] - ref) ** 2)) + 1 / len(x)
        assert abs(mean - ref) < error


def test_chain_jackknife():
    """Compare jackknife errors with explicit deletion of whole chains."""
    sector = SpinSector(3, total=0.5)
    ham = SpinHamiltonian(sector, [[0, 1], [1, 2]], 1.0)
    basis = sector.enumerate()
    state = VState.init(RBM(), basis, key=jax.random.key(0))
    sampler = HamSampler.init(
        ham, state, x=basis, key=jax.random.key(2), thermal_steps=0, n_draws=6
    )
    ops = {"energy": ham}
    batch = Batch(forward=4, conns=8)
    _, logpsi, logr, actions, sampling = sampler.measure(state, ops, batch=batch)
    result, _, _ = stats.statistics(logpsi, logr, actions, sampling)
    info = result["sampling"]
    assert info["n_samples"] == info["n_draws"] * info["n_chains"] == 6 * len(basis)
    np.testing.assert_allclose(info["acceptance_rate"], sampling["n_accept"] / info["n_samples"])

    value, logscale = actions["energy"]
    psi = np.exp(logpsi - logr / 2)
    action = np.asarray(value[:, 0]) * np.exp(logscale - logr / 2)
    index = np.tile(np.arange(len(basis)), sampler.n_draws)
    means, variances = [], []
    for i in range(-1, len(basis)):
        u, v = psi[index != i], action[index != i]
        norm = np.vdot(u, u).real
        mean = np.vdot(u, v) / norm
        means.append(mean)
        variances.append(np.linalg.norm(v - mean * u) ** 2 / norm)
    obs = result["obs"]["energy"]
    np.testing.assert_allclose([obs["mean"], obs["var"]], [means[0], variances[0]], atol=1e-12)
    factor = np.sqrt(len(means) - 2)
    leave = np.array(means[1:])
    mcse = factor * (leave.real.std() + 1j * leave.imag.std())
    np.testing.assert_allclose(obs["mcse"], mcse, atol=1e-12)
    np.testing.assert_allclose(obs["var_mcse"], factor * np.std(variances[1:]), atol=1e-12)
