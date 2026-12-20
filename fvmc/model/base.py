from __future__ import annotations

from collections.abc import Callable
from dataclasses import field
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn
from numpy.typing import DTypeLike

from ..utils import batch


class Model(nn.Module):
    """Base class for log amplitudes with real trainable parameters."""

    dtype: DTypeLike = field(default_factory=lambda: jnp.result_type(float), kw_only=True)

    def __post_init__(self) -> None:
        super().__post_init__()
        object.__setattr__(self, "dtype", np.dtype(self.dtype))

    @property
    def n_coords(self) -> int:
        """Real coordinates per log coefficient in the tangent space."""
        return 2 if np.issubdtype(self.dtype, np.complexfloating) else 1

    def __call__(self, x: jax.Array) -> jax.Array:
        """Return complex logpsi[N], with -inf + 0j at nodes."""
        raise NotImplementedError

    def linearize(
        self,
        params: Any,
        x: jax.Array,
        *,
        sqrtw: jax.Array,
        backward: int | None = None,
        dtype: DTypeLike | None = None,
    ) -> tuple[jax.Array, Callable[[Any], jax.Array]]:
        """Return the Gram matrix `J @ J.T` and a function that maps `v` to `J @ v`.

        Each configuration contributes the derivatives of the log magnitude
        and, for a complex model, the phase. The rows of `J` are weighted by
        `sqrtw` and left uncentered.
        """
        dtype = jnp.result_type(dtype or float)
        n_coords = self.n_coords

        def coordinates(p: Any, xi: jax.Array) -> jax.Array:
            value = self.apply({"params": p}, xi[None])[0]
            return jnp.stack((value.real, value.imag)[:n_coords])

        derivative = jax.vmap(jax.jacrev(coordinates), in_axes=(None, 0))
        jac, _ = batch.apply(lambda x_batch: derivative(params, x_batch), x, size=backward)
        n_rows = len(x) * n_coords
        row_scale = jnp.repeat(sqrtw.astype(dtype), n_coords)[:, None]
        jac = jax.tree.map(lambda a: row_scale * a.reshape(n_rows, -1).astype(dtype), jac)
        gram = jax.tree.reduce(jnp.add, jax.tree.map(lambda a: a @ a.T, jac))

        def jvp(tangent: Any) -> jax.Array:
            return jax.tree.reduce(
                jnp.add,
                jax.tree.map(lambda a, h: a @ h.astype(dtype).reshape(-1), jac, tangent),
            )

        return gram, jvp
