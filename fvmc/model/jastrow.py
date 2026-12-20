from __future__ import annotations

from collections.abc import Callable
from dataclasses import field
from typing import Any

import jax
import jax.numpy as jnp
from flax import linen as nn
from numpy.typing import DTypeLike

from ..hilbert import FermionSector
from .base import Model


class Jastrow(Model):
    """Linear and pair correlations in the variables `2n - 1`.

    For site variables, use the input levels directly. For fermions, pass
    `sector` to convert occupied indices to a binary occupation vector.
    The default `dtype` is the JAX complex type.
    """

    sector: FermionSector | None = None
    dtype: DTypeLike = field(default_factory=lambda: jnp.result_type(complex), kw_only=True)

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        spin = 2 * (x if self.sector is None else self.sector.occ(x)) - 1
        i, j = jnp.triu_indices(spin.shape[-1], 1)
        components = (2,) if self.n_coords == 2 else ()
        dtype = jnp.result_type(float)
        pair = self.param("pair", nn.initializers.zeros, (i.size,) + components, dtype)
        bias = self.param("bias", nn.initializers.zeros, spin.shape[-1:] + components, dtype)
        if components:
            pair = jax.lax.complex(pair[..., 0], pair[..., 1])
            bias = jax.lax.complex(bias[..., 0], bias[..., 1])
        pair, bias = pair.astype(self.dtype), bias.astype(self.dtype)
        spin = spin.astype(pair.dtype)
        kernel = (
            jnp.zeros((spin.shape[1],) * 2, dtype=self.dtype)
            .at[i, j]
            .set(pair, unique_indices=True)
        )
        logpsi = spin @ bias + jnp.sum((spin @ kernel) * spin, axis=1)
        return logpsi.astype(jnp.result_type(complex))

    def linearize(
        self,
        params: Any,
        x: jax.Array,
        *,
        sqrtw: jax.Array,
        backward: int | None = None,
        dtype: DTypeLike | None = None,
    ) -> tuple[jax.Array, Callable[[Any], jax.Array]]:
        """Contract occupation features directly to form the Gram matrix and JVP."""
        dtype = jnp.result_type(dtype or float)
        spin = (2 * (x if self.sector is None else self.sector.occ(x)) - 1).astype(dtype)
        overlap = spin @ spin.T
        # Each unordered pair occurs twice in the squared spin overlap.
        gram = overlap + 0.5 * (overlap**2 - spin.shape[-1])
        sqrtw = sqrtw.astype(dtype)
        gram *= sqrtw[:, None] * sqrtw[None, :]
        i, j = jnp.triu_indices(spin.shape[-1], 1)

        def jvp(tangent: Any) -> jax.Array:
            pair = tangent["pair"].astype(dtype).reshape(len(i), self.n_coords)
            bias = tangent["bias"].astype(dtype).reshape(spin.shape[1], self.n_coords)
            kernel = jnp.zeros((spin.shape[1], spin.shape[1], self.n_coords), dtype=dtype)
            kernel = kernel.at[i, j].set(pair, unique_indices=True)
            value = spin @ bias + jnp.einsum("ni,ijc,nj->nc", spin, kernel, spin)
            return (sqrtw[:, None] * value).ravel()

        if self.n_coords == 2:
            gram = jnp.kron(gram, jnp.eye(2, dtype=dtype))
        return gram, jvp
