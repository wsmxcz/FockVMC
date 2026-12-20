from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike
from numpy.typing import DTypeLike

from ..hilbert import QuditSector
from ..utils import tree
from .base import Operator


@tree.register(dynamic=("sector", "terms"))
@dataclass(init=False, slots=True, eq=False, repr=False)
class LocalOperator(Operator):
    """Sum of local matrices on ordered site tuples.

    Each entry of `terms` is a pair `(sites, matrix)`. For `sites` of shape
    `(T, k)`, supply one square matrix of dimension `sector.dim ** k` or
    a stack of T such matrices. The first site is the most significant
    digit in the local basis. A fixed sum removes transitions that change it.
    """

    sector: QuditSector
    terms: tuple[tuple[jax.Array, ...], ...]

    def __init__(
        self,
        sector: QuditSector,
        terms: tuple[tuple[ArrayLike, ArrayLike], ...],
        *,
        dtype: DTypeLike | None = None,
    ) -> None:
        real_dtype = jnp.result_type(dtype or float)
        complex_dtype = np.promote_types(real_dtype, np.complex64)
        self.sector = sector
        dim = sector.dim
        groups = []
        rank = max((np.shape(site)[1] for site, _ in terms), default=0)
        for site, matrix in terms:
            site = np.asarray(site, dtype=np.int32, order="C")
            size = dim ** site.shape[1]
            matrix = np.asarray(
                matrix, dtype=complex_dtype if np.iscomplexobj(matrix) else real_dtype
            )
            matrix = np.broadcast_to(matrix, (site.shape[0], size, size)).copy()
            row = np.arange(size, dtype=np.int32)
            stride = dim ** np.arange(site.shape[1] - 1, -1, -1, dtype=np.int32)
            digits = row[:, None] // stride % dim
            if sector.n_sum is not None:
                # Project onto the fixed total before packing the local rows.
                total = digits.sum(axis=1)
                matrix[:, total[:, None] != total] = 0

            # Pack the off-diagonal rows to a common width for JAX.
            diagonal = np.diagonal(matrix, axis1=-2, axis2=-1).copy()
            matrix[:, row, row] = 0
            capacity = int(np.max(np.count_nonzero(matrix, axis=-1), initial=0))
            col = np.argsort(matrix == 0, axis=-1, stable=True)[..., :capacity]
            coeff = np.take_along_axis(matrix, col, axis=-1)
            pad = rank - site.shape[1]
            site = np.pad(site, ((0, 0), (0, pad)), constant_values=sector.n_sites)
            val = np.pad(digits, ((0, 0), (0, pad)))[col]
            groups.append((site, stride, diagonal, val, coeff))
        self.terms = jax.device_put(tuple(groups))

    @jax.jit
    def diag(self, x: jax.Array) -> jax.Array:
        value = jnp.zeros(len(x), dtype=self.terms[0][2].dtype if self.terms else float)
        for site, stride, diagonal, *_ in self.terms:
            row = x[:, site[:, : len(stride)]] @ stride
            value += diagonal[jnp.arange(len(site)), row].sum(axis=1)
        return value

    @jax.jit
    def conns(self, x: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Gather the replacements and coefficients for each occupied local basis state."""
        positions, targets, values = [], [], []
        for site, stride, _, val, coeff in self.terms:
            capacity = coeff.shape[-1]
            if not capacity:
                continue
            row = x[:, site[:, : len(stride)]] @ stride
            term = jnp.arange(len(site))
            positions.append(jnp.repeat(site, capacity, axis=0))
            targets.append(val[term, row].reshape(len(x), -1, site.shape[1]))
            values.append(coeff[term, row].reshape(len(x), -1))
        if not values:
            empty = jnp.empty((len(x), 0, 0), dtype=x.dtype)
            return empty, empty, jnp.empty((len(x), 0))
        val = jnp.concatenate(targets, axis=1)
        return (
            jnp.broadcast_to(jnp.concatenate(positions), val.shape),
            val,
            jnp.concatenate(values, axis=1),
        )
