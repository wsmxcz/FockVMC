from __future__ import annotations

from typing import Any

import jax
import numpy as np


def estimate(
    logpsi: np.ndarray | jax.Array,
    logr: np.ndarray | jax.Array,
    actions: dict[str, tuple],
    *,
    n_chains: int,
    n_coords: int,
) -> tuple:
    """Use a common scale for ψ/√r and Oψ/√r, including Oψ at nodes."""
    xp = logpsi.__array_namespace__()
    dtype = xp.result_type(float)
    half_logr = 0.5 * logr.astype(dtype, copy=False)
    logabs = logpsi.real.astype(dtype, copy=False) - half_logr
    shift = logabs.max()
    amplitude = xp.exp(logabs - shift)
    phase = xp.exp(1j * logpsi.imag)
    psi = amplitude * phase
    weights = amplitude**2

    def per_chain(x):
        return x.reshape(-1, n_chains or 1, *x.shape[1:]).sum(axis=0)

    chain_weights = per_chain(weights)
    total = chain_weights.sum()
    residual = None
    sqrtw = None
    if n_coords:
        norm = xp.sqrt(total)
        sqrtw = amplitude / norm

    diagnostics = {}
    if n_chains:
        diagnostics["ess_weight"] = total**2 / xp.sum(weights**2)
        diagnostics["w_max"] = weights.max() / total
    if n_chains > 1:
        denom = total - chain_weights
        denom = xp.where(denom > 0, denom, xp.nan)
        factor = xp.sqrt(n_chains - 1)

    obs = {}
    for name, (value, logscale) in actions.items():
        scale = xp.exp(logscale - half_logr - shift)
        action = value[:, 0] * scale
        source = psi if xp.iscomplexobj(action) else psi.real
        first = per_chain(source.conj() * action)
        mean = first.sum() / total
        delta = action - source * mean
        second = xp.abs(delta) ** 2
        has_noise = value.shape[1] == 2
        if has_noise:
            # Centering removes the weighted mean's own contraction noise.
            noise = (value[:, 1].real * scale) ** 2
            second -= noise
            correction = per_chain(weights * noise)
        second = per_chain(second)
        squared = second.sum()
        var = squared / total
        if has_noise:
            var += correction.sum() / total**2

        if n_chains > 1:
            # Jackknife over chains, measuring each omitted-chain shift from the full mean.
            mean_shift = (chain_weights * mean - first) / denom
            leave_var = (squared - second) / denom - xp.abs(mean_shift) ** 2
            if has_noise:
                leave_var += (correction.sum() - correction) / denom**2
            mcse = factor * xp.std(mean_shift.real)
            if xp.iscomplexobj(mean):
                mcse += 1j * factor * xp.std(mean_shift.imag)
            var_mcse = factor * xp.std(leave_var)
        else:
            missing = xp.nan if n_chains else 0
            if n_chains and xp.iscomplexobj(mean):
                missing = complex(xp.nan, xp.nan)
            mcse = xp.full_like(mean, missing)
            var_mcse = xp.full_like(var, xp.nan if n_chains else 0)
        obs[name] = {"mean": mean, "var": var, "mcse": mcse, "var_mcse": var_mcse}

        if n_coords and name == "energy":
            # Rotate (H − E)ψ into the local phase frame of ψ.
            rotated = phase.conj() * delta / norm
            rotated = xp.where(sqrtw > 0, rotated, 0)
            residual = xp.stack((rotated.real, rotated.imag)[:n_coords], axis=-1)

    return (obs, diagnostics, total), sqrtw, residual


def statistics(
    logpsi: np.ndarray | jax.Array,
    logr: np.ndarray | jax.Array,
    actions: dict[str, tuple],
    sampling: dict,
    *,
    n_coords: int = 0,
) -> tuple[dict[str, Any], Any, Any]:
    """Return host estimates and optional optimizer inputs on the original device."""
    n_chains = sampling["n_chains"]
    # Keep exact sums on the host and reduce chain samples on the device.
    reduce = estimate
    if n_chains:
        reduce = jax.jit(estimate, static_argnames=("n_chains", "n_coords"))
    result, sqrtw, residual = reduce(logpsi, logr, actions, n_chains=n_chains, n_coords=n_coords)
    (obs, diagnostics, total), sampling = jax.device_get((result, sampling))
    if n_chains:
        sampling["acceptance_rate"] = sampling.pop("n_accept") / sampling["n_samples"]
    else:
        del sampling["n_chains"]
    if not np.isfinite(total) or total <= 0:
        raise ValueError("measurements must have finite positive total weight")
    sampling.update(diagnostics)
    return {"obs": obs, "sampling": sampling}, sqrtw, residual
