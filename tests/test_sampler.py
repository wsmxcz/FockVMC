import jax
import jax.numpy as jnp
import numpy as np

from fvmc import Batch, VState
from fvmc.hilbert import FermionSector, SpinSector
from fvmc.model import RBM
from fvmc.operator import Hubbard, SpinHamiltonian
from fvmc.sampler import MCSampler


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
    for alpha, beta in ((2.0, None), (1.0, None), (1.0, 0.0), (1.0, 0.25), (1.0, 0.5), (1.0, 1.0)):
        proposal = sector if beta is None else ham
        rho = r = psi**alpha
        if proposal is ham:
            rho = d * psi**alpha
            r = (1 - beta) * rho + beta * (wxy @ psi**alpha)
        x = np.repeat(basis, 128 * np.rint(rho).astype(int), axis=0)
        args = {"x": x, "key": jax.random.key(1), "thermal_steps": 0, "discard_steps": 0}
        sampler = MCSampler.init(proposal, state, alpha=alpha, beta=beta, **args)
        _, samples, sqrtw, _, _ = sampler.measure(state, {"energy": ham}, optimize=True)

        # Independent chains start at equilibrium; no burn-in or time-series fit.
        for data, ref in ((sampler.x, rho), (samples, r)):
            index = np.array([lookup[tuple(y)] for y in np.asarray(data)])
            p = ref / ref.sum()
            freq = np.bincount(index, minlength=len(basis)) / len(x)
            error = 6 * np.sqrt(p * (1 - p) / len(x)) + 1 / len(x)
            np.testing.assert_array_less(np.abs(freq - p), error)
        w = psi[index] ** 2 / r[index]
        w /= w.sum()
        np.testing.assert_allclose(sqrtw**2, w, atol=1e-12)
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
    sampler = MCSampler.init(ham, state, x=basis, key=jax.random.key(2), thermal_steps=0, n_draws=6)
    ops = {"energy": ham}
    batch = Batch(forward=4, conns=8)
    result, samples, sqrtw, _, _ = sampler.measure(state, ops, batch=batch, optimize=True)
    info = result["sampling"]
    assert info["n_samples"] == info["n_draws"] * info["n_chains"] == 6 * len(basis)
    assert 0 <= info["acceptance_rate"] <= 1

    lookup = {tuple(x): i for i, x in enumerate(np.asarray(basis))}
    rows = [lookup[tuple(x)] for x in np.asarray(samples)]
    amplitudes = np.exp(np.asarray(state(basis)))
    action = (ham.matrix(basis) @ amplitudes)[rows] * np.asarray(sqrtw) / np.abs(amplitudes[rows])
    psi = amplitudes[rows] * np.asarray(sqrtw) / np.abs(amplitudes[rows])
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
