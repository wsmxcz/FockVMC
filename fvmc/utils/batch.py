"""Explicit computation limits and fixed-shape array operations."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from math import prod
from typing import Any

import jax
import jax.numpy as jnp


@dataclass(frozen=True, slots=True)
class Batch:
    """Limit work per block independently of the number of samples.

    `forward` and `backward` count configurations per model and derivative
    evaluation, respectively. `conns` counts candidate connections per
    operator block. Set a limit to `None` to process that axis in one block.
    """

    forward: int | None = 4096  # Configurations per model evaluation.
    backward: int | None = 1024  # Configurations per derivative evaluation.
    conns: int | None = 262144  # Candidate connections per operator block.

    def __post_init__(self) -> None:
        for size in (self.forward, self.backward, self.conns):
            if size is not None and (type(size) is not int or size <= 0):
                raise ValueError("batch sizes must be positive integers or None")


def chunk(x: Any, start: jax.Array, *, size: int) -> Any:
    """Take a fixed number of rows, repeating the last row at the boundary."""
    index = start + jnp.arange(size, dtype=jnp.int32)
    return jax.tree.map(lambda a: jnp.asarray(a)[index], x)


def stream(x: Any, *, size: int | None = None) -> Iterator[tuple[Any, slice]]:
    """Yield unpadded host slices along the sample axis."""
    n = len(jax.tree.leaves(x)[0])
    width = size or n or 1
    for start in range(0, n, width):
        slc = slice(start, min(start + width, n))
        yield jax.tree.map(lambda a, slc=slc: a[slc], x), slc


def apply(
    fun: Callable[..., Any],
    *args: jax.Array,
    size: int | None = None,
    mask: jax.Array | None = None,
) -> tuple[Any, jax.Array]:
    """Evaluate batched arrays and count forward rows including padding."""
    shape = args[0].shape[:1] if mask is None else mask.shape
    n = prod(shape)
    width = min(n, size or n)
    if not n or (mask is None and width == n):
        return fun(*args), jnp.asarray(n)

    if mask is not None:
        args = tuple(jnp.asarray(a).reshape((n,) + a.shape[mask.ndim :]) for a in args)
        mask = mask.reshape(n)
        active = mask.sum(dtype=jnp.int32)
        # Pad with a valid configuration, even for models singular at zero.
        if width == n:
            index = jnp.where(mask, jnp.arange(n), jnp.argmax(mask))
        else:
            index = jnp.flatnonzero(mask, size=n, fill_value=jnp.argmax(mask)).astype(jnp.int32)
        spec = jax.eval_shape(fun, *(a[:width] for a in args))
        zeros = jax.tree.map(lambda a: jnp.zeros(a.shape, a.dtype), spec)

    def evaluate(start):
        if mask is None:
            return fun(*chunk(args, start, size=width))
        take = index if width == n else chunk(index, start, size=width)
        return jax.lax.cond(start < active, lambda: fun(*(a[take] for a in args)), lambda: zeros)

    if width == n:
        out = evaluate(0)
    else:
        starts = jnp.arange(0, n, width, dtype=jnp.int32)
        padded = len(starts) * width
        out = jax.lax.map(evaluate, starts)
        out = jax.tree.map(lambda a: a.reshape((padded,) + a.shape[2:])[:n], out)
        if mask is None:
            return out, jnp.asarray(padded)

    rank = slice(None) if width == n else jnp.cumsum(mask, dtype=jnp.int32) - 1

    def restore(a):
        valid = mask.reshape((n,) + (1,) * (a.ndim - 1))
        return jnp.where(valid, a[rank], 0).reshape(shape + a.shape[1:])

    count = ((active + width - 1) // width).astype(jnp.result_type(int)) * width
    return jax.tree.map(restore, out), count
