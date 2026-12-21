from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import optax
from numpy.typing import DTypeLike

from ..utils.batch import chunk
from ..vstate import VState
from .base import Optimizer


def grad(tx: optax.GradientTransformation, *, dtype: DTypeLike | None = None) -> Optimizer:
    """Apply the Optax transformation to the real-parameter energy gradient."""
    dtype = jnp.result_type(dtype or float)

    @jax.jit(static_argnames="backward")
    def update(
        state: VState,
        opt_state: Any,
        x: jax.Array,
        sqrtw: jax.Array,
        residual: jax.Array,
        *,
        backward: int | None = None,
    ) -> tuple[Any, Any, jax.Array]:
        # Log derivatives are undefined at nodes.
        x = jnp.where(sqrtw[:, None] > 0, x, x[jnp.argmax(sqrtw)])
        model, params = state.model, state.params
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
        direction = jax.lax.fori_loop(0, (n_samples + size - 1) // size, step, total)
        direction = optax.tree.cast_like(direction, params)
        score = sqrtw**2 * jnp.sum(residual**2, axis=1)
        updates, tx_state = tx.update(direction, opt_state, params)
        return optax.apply_updates(params, updates), tx_state, score

    return Optimizer(tx.init, update)
