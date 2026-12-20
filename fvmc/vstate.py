from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Self

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike

from .model import Model
from .utils import tree
from .utils.batch import apply


@tree.register(dynamic=("params",), static=("model",))
@dataclass(slots=True, weakref_slot=True, eq=False)
class VState:
    """A wave function with a fixed model and a trainable parameter tree, `params`."""

    model: Model
    params: Any

    # Bind the callable PyTree as the first argument of the batched JIT kernel.
    evaluate = jax.jit(apply, static_argnames="size")

    @classmethod
    def init(cls, model: Model, x: ArrayLike, *, key: jax.Array, **kwargs: Any) -> Self:
        """Use `key` and the first row of `x` to initialize the model parameters.

        Pass model-specific options such as `reference` for Slater orbitals
        as additional keyword arguments.
        """
        x = jnp.asarray(x[:1], dtype=jnp.int32)
        return cls(model, model.init(key, x, **kwargs)["params"])

    def __call__(self, x: jax.Array) -> jax.Array:
        """Return one complex log amplitude per configuration."""
        return self.model.apply({"params": self.params}, x)
