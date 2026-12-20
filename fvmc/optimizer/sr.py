from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import jax.scipy.sparse.linalg as jsp_sparse
import optax
from numpy.typing import DTypeLike

from ..model import Model
from ..vstate import VState


def sr(
    *,
    shift: float = 1.0e-3,
    dtype: DTypeLike | None = None,
) -> optax.GradientTransformationExtraArgs:
    """Solve in parameter space by matrix-free conjugate gradients.

    `shift` adds a multiple of the identity to the centered metric.
    """
    dtype = jnp.result_type(dtype or float)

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
        coordinates, guess = optax.tree.cast((params, opt_state), dtype)

        def evaluate(q: Any) -> jax.Array:
            state = VState(model, optax.tree.cast_like(q, params))
            logpsi, _ = state.evaluate(x, size=backward)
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
        return direction, direction

    return optax.GradientTransformationExtraArgs(optax.tree.zeros_like, update_fn)
