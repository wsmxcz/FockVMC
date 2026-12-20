from __future__ import annotations

from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import jax.scipy.linalg as jsp_linalg
import jax.scipy.sparse.linalg as jsp_sparse
import optax
from numpy.typing import DTypeLike

from ..model import Model


def minsr(
    *,
    shift: float = 1.0e-3,
    mu: float = 0.95,
    nu: float = 0.0,
    dtype: DTypeLike | None = None,
) -> optax.GradientTransformationExtraArgs:
    """Solve the regularized equations in sample space.

    | Parameter | Meaning |
    | --- | --- |
    | `shift` | Diagonal regularization. |
    | `mu` | Fraction of the previous direction used as the regularization center. |
    | `nu` | Decay factor for squared changes in direction. Zero disables diagonal scaling. |
    | `dtype` | Real precision of the linear solve. |
    """
    dtype = jnp.result_type(dtype or float)

    init = optax.tree.zeros_like if mu else optax.init_empty_state

    def update_fn(
        residual: jax.Array,
        opt_state: Any,
        params: Any,
        *,
        model: Model,
        x: jax.Array,
        sqrtw: jax.Array,
        backward: int | None = None,
    ) -> tuple[Any, Any]:
        sqrtw = sqrtw.astype(dtype)
        gram, jvp = model.linearize(params, x, sqrtw=sqrtw, backward=backward, dtype=dtype)
        vjp = jax.linear_transpose(jvp, params)

        # Center both sample axes without forming the dense projector.
        gauge = jnp.kron(sqrtw[:, None], jnp.eye(model.n_coords, dtype=dtype))
        modes = gram @ gauge
        modes -= 0.5 * gauge @ (gauge.T @ modes)
        gram -= modes @ gauge.T + gauge @ modes.T
        gram = gram.at[jnp.diag_indices(len(gram))].add(shift)
        solve = partial(jsp_linalg.cho_solve, jsp_linalg.cho_factor(gram, lower=True))

        rhs = 2 * residual.astype(dtype).ravel()
        if mu:
            history = optax.tree.scale(mu, opt_state[0] if nu else opt_state)
            tangent = jvp(history)
            rhs -= tangent - gauge @ (gauge.T @ tangent)

        if nu:
            previous, variance = opt_state
            inv_metric = jax.tree.map(lambda v: (v**0.25 + 1.0e-8) ** -2, variance)

            def metric(v: jax.Array) -> jax.Array:
                tangent = vjp(v - gauge @ (gauge.T @ v))[0]
                u = jvp(optax.tree.mul(inv_metric, tangent))
                return u - gauge @ (gauge.T @ u) + shift * v

            tol = 1.0e-6 if dtype == jnp.float32 else 1.0e-8
            coeff, _ = jsp_sparse.cg(metric, rhs, tol=tol, atol=0, M=solve)
        else:
            coeff = solve(rhs)

        direction = vjp(coeff - gauge @ (gauge.T @ coeff))[0]
        if nu:
            direction = optax.tree.mul(inv_metric, direction)
        if mu:
            direction = optax.tree.add(history, direction)
        if nu:
            variance = jax.tree.map(
                lambda v, d, p: nu * v + (d - p) ** 2, variance, direction, previous
            )
            return direction, (direction, variance)
        return direction, direction if mu else opt_state

    return optax.GradientTransformationExtraArgs(
        (lambda p: (optax.tree.zeros_like(p), optax.tree.ones_like(p))) if nu else init,
        update_fn,
    )
