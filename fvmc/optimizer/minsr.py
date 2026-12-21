from __future__ import annotations

from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsp_linalg
import jax.scipy.sparse.linalg as jsp_sparse
import optax
from numpy.typing import DTypeLike

from ..vstate import VState
from .base import Optimizer


def minsr(
    tx: optax.GradientTransformation,
    *,
    shift: float = 1.0e-3,
    mu: float = 0.95,
    nu: float = 0.0,
    dtype: DTypeLike | None = None,
) -> Optimizer:
    """Solve the regularized equations in sample space.

    | Parameter | Meaning |
    | --- | --- |
    | `tx` | Optax transformation applied to the MinSR direction. |
    | `shift` | Diagonal regularization. |
    | `mu` | Fraction of the previous direction used as the regularization center. |
    | `nu` | Decay factor for squared changes in direction. Zero disables diagonal scaling. |
    | `dtype` | Real precision of the linear solve. |
    """
    dtype = jnp.result_type(dtype or float)

    def init(params):
        history = optax.tree.zeros_like(params) if mu or nu else None
        variance = optax.tree.ones_like(params) if nu else None
        return history, variance, tx.init(params)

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
        history, variance, tx_state = opt_state
        model, params = state.model, state.params
        sqrtw = sqrtw.astype(dtype)
        gram, jvp = model.linearize(params, x, sqrtw=sqrtw, backward=backward, dtype=dtype)
        vjp = jax.linear_transpose(jvp, params)

        # Center both sample axes without forming the dense projector.
        n = model.n_coords
        gauge = jnp.kron(sqrtw[:, None], jnp.eye(n, dtype=dtype))
        modes = gram @ gauge
        modes -= 0.5 * gauge @ (gauge.T @ modes)
        gram -= modes @ gauge.T + gauge @ modes.T
        blocks = gram.reshape(len(x), n, len(x), n).diagonal(axis1=0, axis2=2)
        gram = gram.at[jnp.diag_indices(len(gram))].add(shift)
        solve = partial(jsp_linalg.cho_solve, jsp_linalg.cho_factor(gram, lower=True))

        rhs = 2 * residual.astype(dtype).ravel()
        if mu:
            center = optax.tree.scale(mu, history)
            tangent = jvp(center)
            rhs -= tangent - gauge @ (gauge.T @ tangent)

        if nu:
            inv_metric = jax.tree.map(lambda v: (v**0.25 + 1.0e-8) ** -2, variance)

            def metric(v: jax.Array) -> jax.Array:
                tangent = vjp(v - gauge @ (gauge.T @ v))[0]
                u = jvp(optax.tree.mul(inv_metric, tangent))
                return u - gauge @ (gauge.T @ u) + shift * v

            tol = 1.0e-6 if dtype == jnp.float32 else 1.0e-8
            coeff, _ = jsp_sparse.cg(metric, rhs, tol=tol, atol=0, M=solve)
        else:
            coeff = solve(rhs)

        # Squared centered normal-equation residual, up to the common shift².
        a = coeff.reshape(len(x), n)
        v = ((gram @ coeff if nu else rhs) - shift * coeff).reshape(a.shape)
        w = sqrtw**2
        score = jnp.einsum("ni,ijn,nj->n", a, blocks, a)
        score += w * (w * jnp.vdot(a, v) - 2 * (a * v).sum(axis=1))
        score = jnp.maximum(score, 0)

        direction = vjp(coeff - gauge @ (gauge.T @ coeff))[0]
        if nu:
            direction = optax.tree.mul(inv_metric, direction)
        if mu:
            direction = optax.tree.add(center, direction)
        if nu:
            variance = jax.tree.map(
                lambda v, d, p: nu * v + (d - p) ** 2, variance, direction, history
            )

        updates, tx_state = tx.update(direction, tx_state, params)
        history = direction if mu or nu else None
        return optax.apply_updates(params, updates), (history, variance, tx_state), score

    return Optimizer(init, update)
