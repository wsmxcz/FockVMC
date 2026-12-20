from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike
from numpy.typing import DTypeLike

from ..hilbert import BosonSector
from ..utils import tree
from .base import Hamiltonian


@tree.register(dynamic=("sector", "bond", "src", "dst", "hop", "u", "v", "mu"))
@dataclass(init=False, slots=True, eq=False, repr=False)
class BoseHubbard(Hamiltonian):
    """Boson hopping with amplitude `-t` and a local occupation cutoff set by the sector.

    Each site contributes `u * n * (n - 1) / 2 - mu * n`. The density coupling
    `v` acts across bonds. Specify `t` and `v` per bond and `u` and `mu` per
    site, or use scalars for uniform coefficients.
    """

    sector: BosonSector
    bond: jax.Array
    src: jax.Array
    dst: jax.Array
    hop: jax.Array
    u: jax.Array
    v: jax.Array
    mu: jax.Array

    def __init__(
        self,
        sector: BosonSector,
        bond: ArrayLike,
        t: ArrayLike,
        *,
        u: ArrayLike = 0.0,
        v: ArrayLike = 0.0,
        mu: ArrayLike = 0.0,
        dtype: DTypeLike | None = None,
    ) -> None:
        real_dtype = jnp.result_type(dtype or float)
        complex_dtype = np.promote_types(real_dtype, np.complex64)
        self.sector = sector
        bond = np.asarray(bond, dtype=np.int32, order="C").reshape(-1, 2)
        n_bonds = bond.shape[0]
        t, u, v, mu = (
            np.asarray(a, dtype=complex_dtype if np.iscomplexobj(a) else real_dtype)
            for a in (t, u, v, mu)
        )
        t = np.broadcast_to(t, (n_bonds,))
        u = np.broadcast_to(u, (sector.n_sites,))
        v = np.broadcast_to(v, (n_bonds,))
        mu = np.broadcast_to(mu, (sector.n_sites,))

        i, j = bond.T
        src, dst = np.r_[j, i], np.r_[i, j]
        hop = -np.r_[t.conj(), t]
        keep = (src != dst) & (hop != 0)
        self.bond, self.src, self.dst, self.hop, self.u, self.v, self.mu = jax.device_put(
            (bond, src[keep], dst[keep], hop[keep], u, v, mu)
        )

    @jax.jit
    def diag(self, x: jax.Array) -> jax.Array:
        occ = x.astype(self.u.real.dtype)
        value = 0.5 * jnp.sum(self.u * occ * (occ - 1.0), axis=1)
        value -= jnp.sum(self.mu * occ, axis=1)
        i, j = self.bond.T
        value += jnp.sum(self.v * occ[:, i] * occ[:, j], axis=1)
        return value

    @jax.jit
    def conns(self, x: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Weight each allowed hop i → j by √(n_i (n_j + 1))."""
        src, dst = x[:, self.src], x[:, self.dst]
        occupation_factor = jnp.where(
            dst < self.sector.n_max, src.astype(self.hop.real.dtype) * (dst + 1), 0
        )
        coeff = self.hop * jnp.sqrt(occupation_factor)
        val = jnp.stack((src - 1, dst + 1), axis=-1)
        pos = jnp.broadcast_to(jnp.stack((self.src, self.dst), axis=-1), val.shape)
        return pos, val, coeff
