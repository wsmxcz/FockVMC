from __future__ import annotations

from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike
from numpy.typing import DTypeLike

from ..hilbert import FermionSector
from ..utils import tree
from .base import Hamiltonian, Operator


@tree.register(dynamic=("sector",), static=("dtype",))
@dataclass(frozen=True, slots=True)
class S2(Operator):
    """Total spin squared in a fermion sector with fixed spin populations.

    A state of definite spin S has expectation S(S + 1). The optional
    `dtype` defaults to the JAX real type.
    """

    sector: FermionSector
    dtype: DTypeLike = field(default_factory=lambda: jnp.result_type(float), kw_only=True)

    def __post_init__(self) -> None:
        object.__setattr__(self, "dtype", jnp.result_type(self.dtype))
        if len(self.sector.n_fermions) != 2:
            raise ValueError("S2 requires two conserved spin sectors")

    @jax.jit
    def diag(self, x: jax.Array) -> jax.Array:
        n_orb = self.sector.n_modes // 2
        na, nb = self.sector.n_fermions
        occ = self.sector.occ(x).reshape(len(x), 2, n_orb)
        n_open = jnp.sum(occ[:, 0] ^ occ[:, 1], axis=1)
        sz = 0.5 * (na - nb)
        return sz * sz + 0.5 * n_open.astype(self.dtype)

    @jax.jit
    def conns(self, x: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Exchange opposite spins on singly occupied orbitals."""
        na, nb = self.sector.n_fermions
        n_orb = self.sector.n_modes // 2
        pos = jnp.indices((na, nb), dtype=jnp.int32).reshape(2, -1).T + jnp.array(
            [0, na], dtype=jnp.int32
        )
        i, j = x[:, pos[:, 0]], x[:, pos[:, 1]]
        a, b = j - n_orb, i + n_orb
        occ = self.sector.occ(x)
        idx = jnp.arange(len(x))[:, None]
        valid = ~occ[idx, a] & ~occ[idx, b]
        labels = self.sector.pair_label
        if labels is not None:
            valid &= labels[j * (j - 1) // 2 + i] == labels[b * (b - 1) // 2 + a]
        val = jnp.stack((a, b), axis=-1)
        return jnp.broadcast_to(pos, val.shape), val, -valid.astype(self.dtype)


@tree.register(dynamic=("sector", "diagonal", "terms"), static=("e0",))
@dataclass(init=False, slots=True, eq=False, repr=False)
class FermionHamiltonian(Hamiltonian):
    """Normal-ordered one- and two-body terms with constant offset `e0`.

    Each group in `terms` contains `(create, annihilate, coeff)`. The mode
    arrays have shape `(T, k)` for T terms of rank k = 1 or 2, with one
    coefficient per term. Both mode lists are strictly increasing. The
    lowest annihilation index acts first.
    """

    sector: FermionSector
    diagonal: tuple[jax.Array, jax.Array]
    terms: tuple[jax.Array, jax.Array, jax.Array]
    e0: float

    def __init__(
        self,
        sector: FermionSector,
        terms: tuple[tuple[ArrayLike, ArrayLike, ArrayLike], ...],
        *,
        e0: float = 0.0,
    ) -> None:
        self.sector = sector
        self.e0 = float(e0)
        n_modes = sector.n_modes
        n_orb = n_modes // len(sector.n_fermions)
        single_label, pair_label = jax.device_get((sector.single_label, sector.pair_label))
        modes, values = [], []
        for create, annihilate, coeff in terms:
            i = np.asarray(create, dtype=np.int32)
            a = np.asarray(annihilate, dtype=np.int32)
            if i.shape != a.shape or i.ndim != 2 or i.shape[1] not in (1, 2):
                raise ValueError("expected matching [T, 1] or [T, 2] index arrays")
            if i.shape[1] > sector.shape[0]:
                continue
            c = np.broadcast_to(coeff, (len(i),))
            if single_label is None:
                valid = np.all(i // n_orb == a // n_orb, axis=1)
            elif i.shape[1] == 1:
                valid = single_label[i[:, 0]] == single_label[a[:, 0]]
            else:
                p, q = i.T
                r, s = a.T
                valid = pair_label[q * (q - 1) // 2 + p] == pair_label[s * (s - 1) // 2 + r]
            keep = valid & (c != 0)
            if keep.any():
                modes.append(np.stack((i[keep], a[keep])))
                values.append(c[keep])

        # Pad only singles that share a batch with doubles.
        if not modes:
            modes.append(np.empty((2, 0, 1), dtype=np.int32))
            values.append(np.empty(0))
        rank = max(m.shape[-1] for m in modes)
        for k, m in enumerate(modes):
            if m.shape[-1] < rank:
                modes[k] = np.pad(m, ((0, 0), (0, 0), (0, 1)), constant_values=n_modes)
        holes, particles = np.concatenate(modes, axis=1)
        dtype = jnp.result_type(float, *(c.dtype for c in values))
        values = np.concatenate(values, dtype=dtype)
        diag = np.all(holes == particles, axis=1)
        self.diagonal, self.terms = jax.device_put(
            (
                (holes[diag], values[diag]),
                (holes[~diag], particles[~diag], values[~diag]),
            )
        )

    @jax.jit
    def diag(self, x: jax.Array) -> jax.Array:
        modes, coeff = self.diagonal
        occ = jnp.pad(self.sector.occ(x), ((0, 0), (0, 1)), constant_values=True)
        valid = jnp.all(occ[:, modes], axis=-1)
        return self.e0 + jnp.sum(jnp.where(valid, coeff, 0), axis=1)

    @jax.jit
    def conns(self, x: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Allow a spectator mode to appear in both index lists."""
        holes, particles, coeff = self.terms
        slots = jnp.full((len(x), self.sector.n_modes + 1), -1, dtype=jnp.int32)
        slots = slots.at[jnp.arange(len(x))[:, None], x].set(
            jnp.arange(x.shape[1], dtype=jnp.int32)
        )
        slots = slots.at[:, -1].set(x.shape[1])
        pos = slots[:, holes]
        reused = jnp.any(particles[:, :, None] == holes[:, None, :], axis=-1)
        valid = jnp.all((pos >= 0) & ((slots[:, particles] < 0) | reused), axis=-1)
        return pos, jnp.broadcast_to(particles, pos.shape), jnp.where(valid, coeff, 0)
