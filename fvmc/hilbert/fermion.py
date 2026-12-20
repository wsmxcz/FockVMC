from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from math import prod
from typing import TYPE_CHECKING, Self

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

from ..utils import tree

if TYPE_CHECKING:
    from pyscf.mcscf.casci import CASBase
    from pyscf.scf.hf import SCF


@tree.register(
    dynamic=("charge", "mod", "target", "prob", "step", "single_label", "pair_label"),
    static=("n_modes", "n_fermions", "shape", "start", "n_labels"),
)
@dataclass(frozen=True, slots=True, eq=False)
class FermionSector:
    """Divide `n_modes` into equal contiguous blocks with particle counts `n_fermions`.

    Each row lists occupied mode indices in increasing order. For additional
    conserved charges, supply `charge` of shape `(n_modes, d)` and vectors
    `target` and `mod` of length `d`. Each occupied-mode charge sum must
    equal its target exactly for modulus zero, or modulo the given integer
    for modulus two or greater.
    """

    n_modes: int
    n_fermions: tuple[int, ...]
    shape: tuple[int] = field(init=False)
    # Per-mode charges use canonical residues for cyclic components.
    charge: np.ndarray | jax.Array | None = field(default=None, kw_only=True)
    # Each charge component belongs to Z (0) or Z_m (m >= 2).
    mod: np.ndarray | jax.Array | None = field(default=None, kw_only=True)
    target: np.ndarray | jax.Array | None = field(default=None, kw_only=True)
    # Conditional occupancy probability for each reachable suffix.
    prob: jax.Array | None = field(default=None, init=False, repr=False)
    # Reachable suffixes after choosing an empty or occupied mode.
    step: jax.Array | None = field(default=None, init=False, repr=False)
    # Disjoint class IDs for modes and strict lower-triangular pairs.
    single_label: jax.Array | None = field(default=None, init=False, repr=False)
    pair_label: jax.Array | None = field(default=None, init=False, repr=False)
    start: int = field(default=0, init=False, repr=False)
    n_labels: int = field(default=0, init=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "shape", (sum(self.n_fermions),))
        if self.n_modes <= 0 or not self.n_fermions or self.n_modes % len(self.n_fermions):
            raise ValueError("n_modes must split into nonempty conserved blocks")
        n_orb = self.n_modes // len(self.n_fermions)
        if any(n < 0 or n > n_orb for n in self.n_fermions):
            raise ValueError("fermion numbers must fit in each conserved block")

        q, mod, target = self.charge, self.mod, self.target
        if q is None and mod is None and target is None:
            return
        if q is None or mod is None or target is None:
            raise ValueError("supply charge, mod and target together")
        q, mod, target = (np.asarray(a, dtype=np.int32) for a in (q, mod, target))
        if mod.ndim != 1 or q.shape != (self.n_modes, mod.size) or target.shape != mod.shape:
            raise ValueError("expected charge[M, d], mod[d] and target[d]")
        if np.any((mod < 0) | (mod == 1)):
            raise ValueError("mod must be zero or at least two")
        finite = mod > 0
        if finite.any():
            q, target = q.copy(), target.copy()
            q[:, finite] %= mod[finite]
            target[finite] %= mod[finite]

        # Count admissible completions for each remaining particle and charge state.
        logcount = [0.0]
        step = [(-1, -1)]
        suffix = {tuple(np.zeros(q.shape[1], dtype=q.dtype)): 0}
        for block in range(len(self.n_fermions) - 1, -1, -1):
            rows = [suffix] + [{} for _ in range(self.n_fermions[block])]
            for mode in range((block + 1) * n_orb - 1, block * n_orb - 1, -1):
                current = []
                for n in range(len(rows)):
                    terms = {a: [i, -1] for a, i in rows[n].items()}
                    if n:
                        for a, i in rows[n - 1].items():
                            a = np.asarray(a) + q[mode]
                            a[finite] %= mod[finite]
                            terms.setdefault(tuple(a), [-1, -1])[1] = i
                    row = {}
                    for a, (next_empty, next_occ) in terms.items():
                        row[a] = len(logcount)
                        logcount.append(
                            np.logaddexp(
                                logcount[next_empty] if next_empty >= 0 else -np.inf,
                                logcount[next_occ] if next_occ >= 0 else -np.inf,
                            )
                        )
                        step.append((next_empty, next_occ))
                    current.append(row)
                rows = current
            suffix = rows[self.n_fermions[block]]
        start = suffix.get(tuple(target))
        if start is None:
            raise ValueError("the requested charge sector is empty")

        # Keep only suffix states reached from the requested total charge.
        keep = np.zeros(len(logcount), dtype=bool)
        keep[start] = True
        for i in range(start, -1, -1):
            if keep[i]:
                for next_index in step[i]:
                    if next_index >= 0:
                        keep[next_index] = True
        index = np.full(len(logcount), -1, dtype=np.int32)
        index[keep] = np.arange(np.count_nonzero(keep), dtype=np.int32)
        step = np.asarray(step, dtype=np.int32)[keep]
        step = np.where(step >= 0, index[np.maximum(step, 0)], -1)
        logcount = np.asarray(logcount)[keep]
        prob = np.zeros_like(logcount)
        valid = step[:, 1] >= 0
        prob[valid] = np.exp(logcount[step[valid, 1]] - logcount[valid])
        start = int(index[start])

        block = np.arange(self.n_modes) // n_orb
        modes, single = np.unique(np.column_stack((block, q)), axis=0, return_inverse=True)
        j, i = np.tril_indices(self.n_modes, -1)
        total = q[i] + q[j]
        total[:, finite] %= mod[finite]
        pairs, pair = np.unique(
            np.column_stack((block[i], block[j], total)), axis=0, return_inverse=True
        )
        arrays = {
            "charge": q,
            "mod": mod,
            "target": target,
            "prob": prob,
            "step": step,
            "single_label": single.astype(np.int32),
            "pair_label": (pair + len(modes)).astype(np.int32),
        }
        for name, value in jax.device_put(arrays).items():
            object.__setattr__(self, name, value)
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "n_labels", len(modes) + len(pairs))

    @classmethod
    def pyscf(
        cls,
        source: SCF | CASBase,
        *,
        target: str | int | None = None,
    ) -> Self:
        """Use real restricted SCF/CAS orbitals with an optional point-group irrep."""
        mol = source.mol
        mo = np.asarray(source.mo_coeff)
        if mo.ndim != 2 or np.iscomplexobj(mo) or mo.shape[0] != mol.nao_nr():
            raise ValueError("pyscf requires real restricted spatial orbitals")
        if hasattr(source, "ncas"):
            mo = mo[:, source.ncore : source.ncore + source.ncas]
            n_fermions = tuple(source.nelecas)
        else:
            n_fermions = tuple(mol.nelec)
        n_orb = mo.shape[1]
        if target is None:
            return cls(2 * n_orb, n_fermions)

        from pyscf import symm

        group = symm.param.IRREP_ID_TABLE.get(mol.groupname)
        if group is None:
            raise ValueError("choose a finite D2h subgroup for additive point-group charges")
        target = group.get(target) if isinstance(target, str) else target
        if target not in group.values():
            raise ValueError("target must be an irrep of the molecule's finite point group")
        rank = (len(group) - 1).bit_length()
        if not rank:
            return cls(2 * n_orb, n_fermions)

        irrep = symm.label_orb_symm(mol, mol.irrep_id, mol.symm_orb, mo)
        bit = np.arange(rank, dtype=np.int32)
        charge = (np.asarray(irrep, dtype=np.int32)[:, None] >> bit) & 1
        return cls(
            2 * n_orb,
            n_fermions,
            charge=np.tile(charge, (2, 1)),
            mod=np.full(rank, 2, dtype=np.int32),
            target=(np.int32(target) >> bit) & 1,
        )

    def reference(self, n_samples: int = 1) -> np.ndarray:
        """Fill the lowest modes consistent with all conserved charges."""
        if self.charge is None:
            n_orb = self.n_modes // len(self.n_fermions)
            x = np.concatenate(
                [i * n_orb + np.arange(n, dtype=np.int32) for i, n in enumerate(self.n_fermions)]
            )
        else:
            step = np.asarray(self.step)
            index = self.start
            modes = []
            for mode in range(self.n_modes):
                empty, occupied = step[index]
                if occupied >= 0:
                    modes.append(mode)
                index = occupied if occupied >= 0 else empty
            x = np.asarray(modes, dtype=np.int32)
        return np.repeat(x[None], n_samples, axis=0)

    @jax.jit(static_argnames="n_samples")
    def random(self, n_samples: int, *, key: jax.Array) -> jax.Array:
        """Draw independent uniform configurations in the physical sector."""
        if self.charge is not None:
            index = jnp.full(n_samples, self.start, dtype=jnp.int32)

            def draw(
                carry: tuple[jax.Array, jax.Array], _: None
            ) -> tuple[tuple[jax.Array, jax.Array], jax.Array]:
                key, index = carry
                key, draw_key = jax.random.split(key)
                u = jax.random.uniform(draw_key, (n_samples,), dtype=self.prob.dtype)
                take = u < self.prob[index]
                return (key, self.step[index, take.astype(jnp.int32)]), take

            _, occ = jax.lax.scan(draw, (key, index), xs=None, length=self.n_modes)
            _, mode = jnp.nonzero(occ.T, size=n_samples * self.shape[0])
            return mode.astype(jnp.int32).reshape(n_samples, self.shape[0])

        n_orb = self.n_modes // len(self.n_fermions)
        out = []
        for block, count in enumerate(self.n_fermions):
            key, draw_key = jax.random.split(key)
            score = jax.random.uniform(draw_key, (n_samples, n_orb))
            _, occ_orb = jax.lax.top_k(score, count)
            out.append(jnp.sort(occ_orb, axis=-1) + block * n_orb)
        return jnp.concatenate(out, axis=1)

    def enumerate(self) -> np.ndarray:
        """Enumerate all configurations satisfying the particle and charge constraints."""
        if self.charge is not None:
            # Expand only prefixes with a nonempty suffix.
            step = np.asarray(self.step)
            index = np.array([self.start], dtype=np.int32)
            x = np.empty((1, self.shape[0]), dtype=np.int32)
            n_occ = np.zeros(1, dtype=np.int32)
            for mode in range(self.n_modes):
                parent, take = np.nonzero(step[index] >= 0)
                x, n_occ = x[parent], n_occ[parent]
                rows = np.flatnonzero(take)
                x[rows, n_occ[rows]] = mode
                n_occ += take
                index = step[index[parent], take]
            return x
        n_orb = self.n_modes // len(self.n_fermions)
        bases = [
            np.asarray(
                list(itertools.combinations(range(f * n_orb, (f + 1) * n_orb), count)),
                dtype=np.int32,
            )
            for f, count in enumerate(self.n_fermions)
        ]
        # Broadcast each component along its own Cartesian-product axis.
        shape = tuple(map(len, bases))
        x = np.empty(shape + self.shape, dtype=np.int32)
        start = 0
        for i, basis in enumerate(bases):
            stop = start + basis.shape[1]
            x[..., start:stop] = basis.reshape(
                (len(basis),) + (1,) * (len(bases) - i - 1) + (stop - start,)
            )
            start = stop
        return x.reshape((prod(shape),) + self.shape)

    @jax.jit
    def occ(self, x: jax.Array) -> jax.Array:
        """Return a Boolean occupation mask of shape `(..., n_modes)`."""
        shape = x.shape[:-1]
        x = x.reshape((prod(shape), self.shape[0]))
        idx = jnp.arange(prod(shape), dtype=jnp.int32)[:, None]
        occ = jnp.zeros((prod(shape), self.n_modes), dtype=jnp.bool_)
        return occ.at[idx, x].set(True).reshape(shape + (self.n_modes,))

    @jax.jit
    def vir(self, x: jax.Array, rank: ArrayLike | None = None) -> jax.Array:
        """Return unoccupied mode indices in ascending order, optionally at selected ranks."""
        n_occ = self.shape[0]
        n_vir = self.n_modes - n_occ
        if rank is None:
            # Count occupied modes before each virtual rank.
            shape = x.shape[:-1]
            x = x.reshape((prod(shape), n_occ))
            idx = jnp.arange(prod(shape), dtype=jnp.int32)[:, None]
            gap = x - jnp.arange(n_occ, dtype=jnp.int32)
            count = jnp.zeros((prod(shape), n_vir + 1), dtype=jnp.int32)
            count = count.at[idx, gap].add(1)
            vir = jnp.arange(n_vir, dtype=jnp.int32) + jnp.cumsum(
                count[:, :-1], axis=-1, dtype=jnp.int32
            )
            return vir.reshape(shape + (n_vir,))

        # Search x[i] - i without constructing the full complement.
        rank = jnp.atleast_1d(jnp.asarray(rank, dtype=jnp.int32))
        shape = jnp.broadcast_shapes(x.shape[:-1], rank.shape[:-1])
        rank = jnp.broadcast_to(rank, shape + rank.shape[-1:])
        if n_occ == 0:
            return rank
        x = jnp.broadcast_to(x, shape + (n_occ,))
        low = jnp.zeros_like(rank)
        high = jnp.full_like(rank, n_occ)
        for _ in range(n_occ.bit_length()):
            mid = (low + high) // 2
            gap = jnp.take_along_axis(x, jnp.minimum(mid, n_occ - 1), axis=-1) - mid
            right = (mid < n_occ) & (gap <= rank)
            low = jnp.where(right, mid + 1, low)
            high = jnp.where(right, high, mid)
        return rank + low

    @jax.jit
    def excite(self, x: jax.Array, pos: jax.Array, orb: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Replace one or two occupied modes and return the sorted row and fermionic sign.

        `pos` indexes slots in the occupied list and `orb` gives the new mode indices.
        In a batch mixing singles and doubles, pad a single with the pair
        `(n_occupied, n_modes)`.
        """
        n_occ = self.shape[0]
        k = pos.shape[-1]
        shape = jnp.broadcast_shapes(x.shape[:-1], pos.shape[:-1], orb.shape[:-1])
        x = jnp.broadcast_to(x, shape + (n_occ,))
        pos = jnp.broadcast_to(pos, shape + (k,))
        orb = jnp.broadcast_to(orb, shape + (k,))

        if k == 1:
            p = pos[..., 0]
            a = orb[..., 0]
            q = jnp.sum(x < a[..., None], axis=-1, dtype=jnp.int32)
            old_orb = jnp.take_along_axis(x, p[..., None], axis=-1)[..., 0]
            q -= old_orb < a
            sign = 1 - 2 * ((p + q) & 1)

            # Shift the interval between the removed and inserted positions once.
            index = jnp.arange(n_occ, dtype=jnp.int32)
            old = index - ((index > q[..., None]) & (index <= p[..., None]))
            old += (index >= p[..., None]) & (index < q[..., None])
            y = jnp.take_along_axis(x, old, axis=-1)
            y = jnp.where(index == q[..., None], a[..., None], y)
            return y, sign

        p0, p1 = pos[..., 0], pos[..., 1]
        a, b = orb[..., 0], orb[..., 1]
        hole = jnp.take_along_axis(x, pos, axis=-1, mode="fill", fill_value=self.n_modes)
        i, j = hole[..., 0], hole[..., 1]

        # Locate both targets after removing both occupied modes.
        q0 = jnp.sum(x < a[..., None], axis=-1, dtype=jnp.int32)
        q0 -= i < a
        q0 -= j < a
        q0 += b < a
        q1 = jnp.sum(x < b[..., None], axis=-1, dtype=jnp.int32)
        q1 -= i < b
        q1 -= j < b
        q1 += a < b
        parity = p0 + p1 + q0 + q1
        parity += p0 > p1
        parity += a > b
        sign = 1 - 2 * (parity & 1)

        # Gather surviving orbitals directly into their final positions.
        index = jnp.arange(n_occ, dtype=jnp.int32)
        survivor = index - (q0[..., None] < index) - (q1[..., None] < index)
        old = survivor + (jnp.minimum(p0, p1)[..., None] <= survivor).astype(jnp.int32)
        old += (jnp.maximum(p0, p1)[..., None] - 1 <= survivor).astype(jnp.int32)
        y = jnp.take_along_axis(x, jnp.clip(old, 0, n_occ - 1), axis=-1)
        y = jnp.where(index == q0[..., None], a[..., None], y)
        y = jnp.where(index == q1[..., None], b[..., None], y)
        return y, sign

    @jax.jit
    def propose(self, key: jax.Array, x: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Propose moves that preserve particle counts and charges.

        Pass one random key per row. The result contains the updated keys,
        proposed configurations and the log ratio of reverse to forward
        proposal probabilities.
        """
        key, draw_key = jax.vmap(jax.random.split, out_axes=1)(key)
        if self.charge is not None:
            n_configs, n_occ = x.shape
            n_vir = self.n_modes - n_occ
            if not n_occ or not n_vir:
                return key, x, jnp.zeros(n_configs)

            # The sentinel pair (i, n) represents the single excitation at i.
            hole_pairs, particle_pairs = (
                jnp.asarray(np.column_stack(np.tril_indices(n + 1, -1)[::-1]), dtype=jnp.int32)
                for n in (n_occ, n_vir)
            )
            idx = jnp.arange(n_configs, dtype=jnp.int32)

            def counts(
                x: jax.Array,
            ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
                vir = self.vir(x)
                labels = []
                for modes, table in ((x, hole_pairs), (vir, particle_pairs)):
                    pairs = table[: -modes.shape[1]]
                    i, j = modes[:, pairs[:, 0]], modes[:, pairs[:, 1]]
                    pair = self.pair_label[j * (j - 1) // 2 + i]
                    single = self.single_label[modes]
                    labels.append(jnp.concatenate((pair, single), axis=1))
                holes, particles = labels
                hist = jnp.zeros((n_configs, self.n_labels), dtype=jnp.int32)
                hist = hist.at[idx[:, None], particles].add(1)
                return vir, holes, particles, hist[idx[:, None], holes]

            # Decode one uniform neighbor index into a hole and a matching particle.
            vir, holes, particles, mass = counts(x)
            cumw = jnp.cumsum(mass, axis=1)
            degree = cumw[:, -1]
            draw = jax.vmap(
                lambda k, degree: jax.random.randint(k, (), 0, degree, dtype=degree.dtype)
            )(draw_key, jnp.maximum(degree, 1))
            h = jnp.sum(cumw <= draw[:, None], axis=1, dtype=jnp.int32)
            h = jnp.where(degree > 0, h, 0)
            rank = draw - cumw[idx, h] + mass[idx, h]
            match = particles == holes[idx, h, None]
            prefix = jnp.cumsum(match, axis=1, dtype=jnp.int32)
            v = jnp.sum(prefix <= rank[:, None], axis=1, dtype=jnp.int32)
            v = jnp.where(degree > 0, v, 0)
            orb = jnp.take_along_axis(
                vir, particle_pairs[v], axis=1, mode="fill", fill_value=self.n_modes
            )
            y, _ = self.excite(x, hole_pairs[h], orb)
            y = jnp.where((degree > 0)[:, None], y, x)
            reverse_degree = counts(y)[-1].sum(axis=1, dtype=degree.dtype)
            logq_ratio = jnp.log(jnp.maximum(degree, 1)) - jnp.log(jnp.maximum(reverse_degree, 1))
            return key, y, logq_ratio

        n_orb = self.n_modes // len(self.n_fermions)
        counts = np.asarray(self.n_fermions, dtype=np.int32)
        holes = n_orb - counts
        offsets = np.cumulative_sum(counts * holes, dtype=np.int32, include_initial=True)
        total = int(offsets[-1])
        correction = jnp.zeros(len(x))
        if not total:
            return key, x, correction

        # Each block contributes n_occ * n_vir equally likely singles.
        draw = jax.vmap(lambda k: jax.random.randint(k, (), 0, total, dtype=jnp.int32))(draw_key)
        block = jnp.sum(draw[:, None] >= jnp.asarray(offsets[1:]), axis=1, dtype=jnp.int32)
        local = draw - jnp.asarray(offsets)[block]
        start = jnp.asarray(np.cumulative_sum(counts, dtype=np.int32, include_initial=True))[block]
        pos, rank = jnp.divmod(local, jnp.asarray(holes)[block])
        orb = self.vir(x, (block * n_orb - start + rank)[:, None])
        y, _ = self.excite(x, (start + pos)[:, None], orb)
        return key, y, correction
