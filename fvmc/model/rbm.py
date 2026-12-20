from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import field
from typing import Any

import jax
import jax.numpy as jnp
from flax import linen as nn
from numpy.typing import DTypeLike

from ..hilbert import FermionSector
from .base import Model


class RBM(Model):
    """Restricted Boltzmann machine with `alpha` hidden units per visible unit (default 1).

    The input encoding, optional fermion `sector` and complex default
    `dtype` follow `Jastrow`.
    """

    sector: FermionSector | None = None
    alpha: int = 1  # Hidden units per input mode.
    dtype: DTypeLike = field(default_factory=lambda: jnp.result_type(complex), kw_only=True)

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        spin = 2 * (x if self.sector is None else self.sector.occ(x)) - 1
        n_visible = spin.shape[-1]
        components = (2,) if self.n_coords == 2 else ()
        dtype = jnp.result_type(float)
        kernel = self.param(
            "kernel",
            nn.initializers.normal(1.0e-2 / math.sqrt(n_visible * self.n_coords)),
            (n_visible, self.alpha * n_visible) + components,
            dtype,
        )
        hidden = self.param(
            "hidden", nn.initializers.zeros, (self.alpha * n_visible,) + components, dtype
        )
        visible = self.param("visible", nn.initializers.zeros, (n_visible,) + components, dtype)
        params = kernel, hidden, visible
        if components:
            params = jax.tree.map(lambda a: jax.lax.complex(a[..., 0], a[..., 1]), params)
        kernel, hidden, visible = (a.astype(self.dtype) for a in params)
        spin = spin.astype(kernel.dtype)
        z = spin @ kernel + hidden
        shift = jax.lax.stop_gradient(jnp.abs(z.real))
        cosh = 0.5 * (jnp.exp(z - shift) + jnp.exp(-z - shift))
        logpsi = spin @ visible + jnp.sum(shift + jnp.log(cosh), axis=-1)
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
        """Return the Gram and tangent map from shared weighted tanh fields."""
        dtype = jnp.result_type(dtype or float)
        spin = (2 * (x if self.sector is None else self.sector.occ(x)) - 1).astype(dtype)
        real = jnp.finfo(self.dtype).dtype
        kernel, hidden = params["kernel"].astype(real), params["hidden"].astype(real)
        if self.n_coords == 2:
            kernel = jax.lax.complex(kernel[..., 0], kernel[..., 1])
            hidden = jax.lax.complex(hidden[..., 0], hidden[..., 1])
        z = spin.astype(kernel.dtype) @ kernel + hidden
        sqrtw = sqrtw.astype(dtype)
        target = jnp.promote_types(dtype, jnp.complex64) if self.n_coords == 2 else dtype
        field = jnp.tanh(z).astype(target) * sqrtw[:, None]
        overlap = spin @ spin.T
        gram = (overlap + 1) * (field @ field.conj().T)
        gram += overlap * sqrtw[:, None] * sqrtw[None, :]

        def jvp(tangent: Any) -> jax.Array:
            tangent = jax.tree.map(lambda a: a.astype(dtype), tangent)
            if self.n_coords == 2:
                tangent = jax.tree.map(lambda a: jax.lax.complex(a[..., 0], a[..., 1]), tangent)
            value = sqrtw * (spin @ tangent["visible"])
            value += jnp.sum(field * (spin @ tangent["kernel"] + tangent["hidden"]), axis=-1)
            if self.n_coords == 2:
                return jnp.stack((value.real, value.imag), axis=-1).reshape(-1)
            return value.real

        if self.n_coords == 2:
            eye = jnp.eye(2, dtype=dtype)
            rotation = jnp.array([[0, -1], [1, 0]], dtype=dtype)
            gram = jnp.kron(gram.real, eye) + jnp.kron(gram.imag, rotation)
        return gram, jvp
