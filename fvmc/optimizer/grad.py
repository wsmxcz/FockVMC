from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import optax
from numpy.typing import DTypeLike

from ..model import Model
from ..utils.batch import chunk


def grad(*, dtype: DTypeLike | None = None) -> optax.GradientTransformationExtraArgs:
    """Compute the energy gradient with respect to the real parameters."""
    dtype = jnp.result_type(dtype or float)

    def update_fn(
        residual: jax.Array,
        opt_state: optax.EmptyState,
        params: Any,
        *,
        model: Model,
        x: jax.Array,
        sqrtw: jax.Array,
        backward: int | None = None,
    ) -> tuple[Any, optax.EmptyState]:
        n_samples = len(x)
        size = min(n_samples, backward or n_samples) or 1
        cotangent = 2 * sqrtw[:, None] * residual
        if n_samples % size:
            cotangent = jnp.pad(cotangent, ((0, -n_samples % size), (0, 0)))

        def step(i, total):
            x_batch, cot_batch = (
                chunk((x, cotangent), i * size, size=size) if size < n_samples else (x, cotangent)
            )

            def coordinates(p):
                logpsi = model.apply({"params": p}, x_batch)
                return jnp.stack((logpsi.real, logpsi.imag)[: model.n_coords], axis=-1)

            value, pullback = jax.vjp(coordinates, params)
            batch_grad = pullback(cot_batch.astype(value.dtype))[0]
            return jax.tree.map(lambda a, g: a + g.astype(dtype), total, batch_grad)

        total = optax.tree.zeros_like(params, dtype=dtype)
        gradient = jax.lax.fori_loop(0, (n_samples + size - 1) // size, step, total)
        return optax.tree.cast_like(gradient, params), opt_state

    return optax.GradientTransformationExtraArgs(optax.init_empty_state, update_fn)
