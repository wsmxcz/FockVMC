from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import jax.scipy.sparse.linalg as jsp_sparse
import optax
from numpy.typing import DTypeLike

from ..vstate import VState
from .base import Optimizer


def sr(
    tx: optax.GradientTransformation,
    *,
    shift: float = 1.0e-3,
    dtype: DTypeLike | None = None,
) -> Optimizer:
    """Solve in parameter space by matrix-free conjugate gradients.

    `shift` adds a multiple of the identity to the centered metric.
    """
    dtype = jnp.result_type(dtype or float)

    def init(params):
        return optax.tree.zeros_like(params), tx.init(params)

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
        guess, tx_state = opt_state
        model, params = state.model, state.params
        sqrtw = sqrtw.astype(dtype)
        coordinates, guess = optax.tree.cast((params, guess), dtype)

        def evaluate(q: Any) -> jax.Array:
            trial = VState(model, optax.tree.cast_like(q, params))
            logpsi, _ = trial.evaluate(x, size=backward)
            value = jnp.stack((logpsi.real, logpsi.imag)[: model.n_coords], axis=-1)
            return sqrtw[:, None] * value.astype(dtype)

        _, jvp = jax.linearize(evaluate, coordinates)
        vjp = jax.linear_transpose(jvp, coordinates)
        rhs = vjp(2 * residual.astype(dtype))[0]

        def metric(q: Any) -> Any:
            tangent = jvp(q)
            tangent -= sqrtw[:, None] * (sqrtw @ tangent)
            return optax.tree.add_scale(vjp(tangent)[0], shift, q)

        tol = 1.0e-4 if dtype == jnp.float32 else 1.0e-8
        direction, _ = jsp_sparse.cg(metric, rhs, x0=guess, tol=tol, atol=0, maxiter=64)
        direction = optax.tree.cast_like(direction, params)
        score = sqrtw**2 * jnp.sum(residual**2, axis=1)
        updates, tx_state = tx.update(direction, tx_state, params)
        return optax.apply_updates(params, updates), (direction, tx_state), score

    return Optimizer(init, update)
