from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike
from numpy.typing import DTypeLike

from ..hilbert import FermionSector
from ..utils import tree
from .base import Hamiltonian


@tree.register(dynamic=("sector", "bond", "src", "dst", "hop", "u", "v", "mu"))
@dataclass(init=False, slots=True, eq=False, repr=False)
class Hubbard(Hamiltonian):
    """Fermion hopping and density interactions on a graph.

    Each bond `(i, j)` contributes hopping from j to i with amplitude `-t`
    and its Hermitian conjugate. Scalar `u` couples distinct components at
    one site, `v` couples densities across a bond and `mu` enters as `-mu * n`.

    For C components, the broadcast shapes are `(n_bonds, C)` for `t`,
    `(n_sites, C, C)` for `u`, `(n_bonds, C, C)` for `v` and `(n_sites, C)` for `mu`.
    """

    sector: FermionSector
    bond: jax.Array
    src: jax.Array
    dst: jax.Array
    hop: jax.Array
    u: jax.Array
    v: jax.Array
    mu: jax.Array

    def __init__(
        self,
        sector: FermionSector,
        bond: ArrayLike,
        t: ArrayLike = 1.0,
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
        n_comp = len(sector.n_fermions)
        n_sites = sector.n_modes // n_comp
        t, u, v, mu = (
            np.asarray(a, dtype=complex_dtype if np.iscomplexobj(a) else real_dtype)
            for a in (t, u, v, mu)
        )
        t = np.broadcast_to(t, (n_bonds, n_comp))
        if u.ndim == 0:
            u = u * (1 - np.eye(n_comp, dtype=u.dtype))
        u = np.broadcast_to(u, (n_sites, n_comp, n_comp))
        v = np.broadcast_to(v, (n_bonds, n_comp, n_comp))
        mu = np.broadcast_to(mu, (n_sites, n_comp))

        # Store both directions of −t c†_i c_j and its Hermitian conjugate.
        i = (bond[:, 0, None] + np.arange(n_comp) * n_sites).reshape(-1)
        j = (bond[:, 1, None] + np.arange(n_comp) * n_sites).reshape(-1)
        src = np.concatenate((j, i)).astype(np.int32)
        dst = np.concatenate((i, j)).astype(np.int32)
        hop = -np.concatenate((t.conj().reshape(-1), t.reshape(-1)))
        allowed = (hop != 0) & (sector.shape[0] > 0)
        if sector.charge is not None:
            labels = np.asarray(sector.single_label)
            allowed &= labels[src] == labels[dst]
        self.bond, self.src, self.dst, self.hop, self.u, self.v, self.mu = jax.device_put(
            (bond, src[allowed], dst[allowed], hop[allowed], u, v, mu)
        )

    @jax.jit
    def diag(self, x: jax.Array) -> jax.Array:
        n_comp = len(self.sector.n_fermions)
        n_sites = self.sector.n_modes // n_comp
        occ = self.sector.occ(x).reshape(x.shape[0], n_comp, n_sites)
        occ = jnp.swapaxes(occ, 1, 2).astype(self.u.real.dtype)
        value = 0.5 * jnp.einsum("nst,bns,bnt->b", self.u, occ, occ)
        value -= jnp.einsum("ns,bns->b", self.mu, occ)
        i, j = self.bond.T
        value += jnp.einsum("est,bes,bet->b", self.v, occ[:, i], occ[:, j])
        return value

    @jax.jit
    def conns(self, x: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Move one fermion to an unoccupied mode in the same sector."""
        slots = jnp.full((len(x), self.sector.n_modes), -1, dtype=jnp.int32)
        slots = slots.at[jnp.arange(len(x))[:, None], x].set(
            jnp.arange(x.shape[1], dtype=jnp.int32)
        )
        pos = slots[:, self.src]
        valid = (pos >= 0) & (slots[:, self.dst] < 0)
        val = jnp.broadcast_to(self.dst, pos.shape)
        return pos[..., None], val[..., None], jnp.where(valid, self.hop, 0)
