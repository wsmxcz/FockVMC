from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Self

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike
from numpy.typing import DTypeLike

from ..hilbert import FermionSector
from ..utils import tree
from ..utils.batch import Batch, chunk, stream
from ..vstate import VState
from .base import Hamiltonian

if TYPE_CHECKING:
    from pyscf.mcscf.casci import CASBase
    from pyscf.scf.hf import SCF


@tree.register(
    dynamic=("sector", "h", "eri", "fock", "singles", "doubles"),
    static=("e0", "eps"),
)
@dataclass(init=False, slots=True, eq=False, repr=False)
class Coulomb(Hamiltonian):
    """Electronic Hamiltonian with real spatial integrals in PySCF s4 order.

    `h[p, q]` is the one-electron matrix, `eri[pq, rs]` stores the integral
    (pq|rs) and `e0` is a constant energy offset.

    `eps` sets the proposal threshold. During stochastic contraction a coupling
    of magnitude below `eps` is retained with probability `abs(H_xy) / eps`
    and rescaled to magnitude `eps`. Deterministic contraction retains all
    nonzero couplings.
    """

    sector: FermionSector
    h: jax.Array
    eri: jax.Array
    e0: float
    eps: float
    fock: jax.Array  # Charge and spin kernels [2, L(L+1)/2, L].
    singles: jax.Array  # Occupied slots and virtual ranks [S, 2, rank].
    doubles: tuple  # Shared pair integrals and their hole and particle templates.

    def __init__(
        self,
        sector: FermionSector,
        h: ArrayLike,
        eri: ArrayLike,
        *,
        e0: float = 0.0,
        eps: float = 0.0,
        dtype: DTypeLike | None = None,
    ) -> None:
        if len(sector.n_fermions) != 2:
            raise ValueError("Coulomb requires two conserved mode blocks")
        n_orb = sector.n_modes // 2
        dtype = jnp.result_type(dtype or float)
        self.sector = sector
        self.h = jnp.asarray(h, dtype=dtype)
        self.eri = jnp.asarray(eri, dtype=dtype)
        self.e0, self.eps = float(e0), float(eps)
        n_pair = n_orb * (n_orb + 1) // 2
        if self.h.shape != (n_orb, n_orb) or self.eri.shape != (n_pair, n_pair):
            raise ValueError("expected spatial h[L, L] and s4-packed eri")
        if not 0 <= self.eps < np.inf:
            raise ValueError("eps must be finite and nonnegative")

        # Spatial pair addresses follow the s4 order, including the diagonal.
        i, a = np.tril_indices(n_orb)
        pair = np.empty((n_orb, n_orb), dtype=np.int32)
        pair[i, a] = pair[a, i] = np.arange(n_pair, dtype=np.int32)
        exchange = 0.5 * self.eri[pair[i], pair[a]]
        self.fock = jnp.stack((self.eri[:, pair.diagonal()] - exchange, exchange))

        na, nb = sector.n_fermions
        va, vb = n_orb - na, n_orb - nb
        spin_occ = np.arange(na + nb) >= na
        spin_vir = np.arange(va + vb) >= va
        single = np.argwhere(spin_occ[:, None] == spin_vir).astype(np.int32)[:, :, None]

        # Each active channel is a Cartesian product of hole and particle pairs.
        doubles = []
        labels = jax.device_get(sector.pair_label)
        previous = None
        pair = jnp.asarray(pair)
        for s, t in ((0, 0), (1, 1), (0, 1)):
            if s == t:
                j, i = np.tril_indices(sector.n_fermions[s], -1)
                b, a = np.tril_indices((va, vb)[s], -1)
            else:
                i, j = np.indices((na, nb), dtype=np.int32).reshape(2, -1)
                a, b = np.indices((va, vb), dtype=np.int32).reshape(2, -1)
            if not len(i) or not len(a):
                continue
            hole = np.column_stack((i + s * na, j + t * na))
            particle = np.column_stack((a + s * va, b + t * va))
            template = hole.astype(np.int32), particle.astype(np.int32)

            if s == t:
                j, i = np.tril_indices(n_orb, -1)
            else:
                i, j = np.indices((n_orb, n_orb), dtype=np.int32).reshape(2, -1)
            label = None
            if labels is not None:
                p, q = i + s * n_orb, j + t * n_orb
                label = labels[q * (q - 1) // 2 + p]
                # Use the first pair in each class to compare spin partitions up to relabeling.
                _, first, inverse = np.unique(label, return_index=True, return_inverse=True)
                label = first[inverse].astype(np.int32)
            if s == t and doubles and np.array_equal(previous, label):
                doubles[-1][1].append(template)
                continue
            previous = label
            i, j = jnp.asarray(i, dtype=jnp.int32), jnp.asarray(j, dtype=jnp.int32)
            value = self.eri[pair[i[:, None], i], pair[j[:, None], j]]
            if s == t:
                cross = pair[i[:, None], j]
                value -= self.eri[cross, cross.T]
            if label is not None:
                label = jnp.asarray(label)
                value = jnp.where(label[:, None] == label, value, 0)
            doubles.append((value, [template]))

        # The second slot of a single is an inert replacement in a mixed batch.
        if doubles:
            pad = np.array([na + nb, va + vb], dtype=np.int32)
            single = np.concatenate((single, np.broadcast_to(pad[:, None], single.shape)), axis=2)
        self.singles = jnp.asarray(single)
        self.doubles = tuple((table, jax.device_put(tuple(group))) for table, group in doubles)

    @classmethod
    def pyscf(
        cls,
        source: SCF | CASBase | str | Path,
        *,
        sector: FermionSector | None = None,
        eps: float = 0.0,
    ) -> Self:
        """Build from a restricted PySCF calculation with real orbitals or an FCIDUMP file.

        For a complete active space, the energy includes the frozen core.
        An explicit `sector` uses the same orbital space and spin populations
        as the source.
        """
        from pyscf import ao2mo
        from pyscf.tools import fcidump

        if isinstance(source, (str, Path)):
            data = fcidump.read(str(source))
            n_orb = int(data["NORB"])
            n_elec, ms2 = int(data["NELEC"]), int(data["MS2"])
            if (n_elec + ms2) % 2:
                raise ValueError("FCIDUMP NELEC and MS2 must have the same parity")
            n_fermions = ((n_elec + ms2) // 2, (n_elec - ms2) // 2)
            h, eri, e0 = data["H1"], data["H2"], data["ECORE"]
        else:
            mo = np.asarray(source.mo_coeff)
            if mo.ndim != 2 or np.iscomplexobj(mo) or mo.shape[0] != source.mol.nao_nr():
                raise ValueError("pyscf requires real restricted spatial orbitals")
            if hasattr(source, "ncas"):
                n_orb, n_fermions = source.ncas, tuple(source.nelecas)
                h, e0 = source.get_h1eff()
                eri = source.get_h2eff()
            else:
                n_orb, n_fermions = mo.shape[1], tuple(source.mol.nelec)
                h = mo.T @ source.get_hcore() @ mo
                eri = ao2mo.kernel(source.mol, mo)
                e0 = source.mol.energy_nuc()

        if sector is None:
            sector = FermionSector(2 * n_orb, n_fermions)
        elif sector.n_modes != 2 * n_orb or sector.n_fermions != n_fermions:
            raise ValueError("sector must match the source's orbitals and electron counts")
        return cls(sector, h, ao2mo.restore(4, eri, n_orb), e0=e0, eps=eps)

    @jax.jit
    def diag(self, x: jax.Array) -> jax.Array:
        n_orb = self.sector.n_modes // 2
        occ = self.sector.occ(x).reshape(len(x), 2, n_orb).astype(self.h.dtype)
        density, spin = occ[:, 0] + occ[:, 1], occ[:, 0] - occ[:, 1]
        i = np.arange(n_orb, dtype=np.int32)
        pair = i * (i + 3) // 2
        core = jnp.diag(self.h) + 0.5 * (density @ self.fock[0, pair].T)
        field = 0.5 * (spin @ self.fock[1, pair].T)
        return self.e0 + jnp.sum(density * core - spin * field, axis=1)

    @jax.jit
    def prepare(self, x: jax.Array) -> tuple:
        """Return virtual modes, diagonal energies, single couplings and pair indices.

        Charge and spin densities share one batched Fock contraction.
        """
        n_orb = self.sector.n_modes // 2
        up, down = self.sector.occ(x).reshape(len(x), 2, n_orb).astype(self.h.dtype).swapaxes(0, 1)
        density = jnp.stack((up + down, up - down))
        core, field = density @ self.fock.swapaxes(1, 2)
        i = np.arange(n_orb, dtype=np.int32)
        pair = i * (i + 3) // 2
        diag = self.e0 + jnp.sum(
            density[0] * (jnp.diag(self.h) + 0.5 * core[:, pair])
            - 0.5 * density[1] * field[:, pair],
            axis=1,
        )

        vir = self.sector.vir(x)
        pos, rank = self.singles[:, :, 0].T
        hole, particle = x[:, pos], vir[:, rank]
        i, a = hole % n_orb, particle % n_orb
        hi = jnp.maximum(i, a)
        pair = hi * (hi + 1) // 2 + jnp.minimum(i, a)
        exchange = jnp.take_along_axis(field, pair, axis=1)
        singles = self.h[i, a] + jnp.take_along_axis(core, pair, axis=1)
        singles += jnp.where(hole < n_orb, -exchange, exchange)
        labels = self.sector.single_label
        if labels is not None:
            singles = jnp.where(labels[hole] == labels[particle], singles, 0)

        # Pair tables use spatial indices within each spin block.
        occ_orb, vir_orb = x % n_orb, vir % n_orb
        indices = []
        for table, group in self.doubles:
            addresses = []
            for holes, particles in group:
                i, j = occ_orb[:, holes.T].swapaxes(0, 1)
                a, b = vir_orb[:, particles.T].swapaxes(0, 1)
                if len(table) == n_orb * n_orb:  # Opposite spins use ordered pairs.
                    addresses.append((i * n_orb + j, a * n_orb + b))
                else:
                    addresses.append((j * (j - 1) // 2 + i, b * (b - 1) // 2 + a))
            indices.append(tuple(addresses))
        vir = jnp.pad(vir, ((0, 0), (0, 1)), constant_values=self.sector.n_modes)
        return vir, diag, singles, tuple(indices)

    @jax.jit
    def propose(self, key: jax.Array, x: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Draw a screened single or double excitation with zero MH correction."""
        n_configs, n_singles = len(x), len(self.singles)
        if not n_singles:
            return key, x, 0.0
        idx = jnp.arange(n_configs, dtype=jnp.int32)
        vir, _, singles, indices = self.prepare(x)

        # Marginalize the longer axis in one matrix product per shared table.
        row = idx[:, None]
        singles = jnp.abs(singles)
        mass = [jnp.where(singles >= self.eps, singles, 0)]
        draws = []
        for (table, group), addresses in zip(self.doubles, indices, strict=True):
            w = jnp.abs(table)
            w = jnp.where(w >= self.eps, w, 0)
            axes = [(i, a) if i.shape[1] <= a.shape[1] else (a, i) for i, a in addresses]
            mask = jnp.zeros((n_configs, len(w)), w.dtype)
            masks = jnp.stack([mask.at[row, a].set(1) for _, a in axes])
            for (i, a), (holes, particles), sums in zip(axes, group, masks @ w.T, strict=True):
                mass.append(sums[row, i])
                draws.append((w, i, a, holes, particles))

        cumw = jnp.cumulative_sum(jnp.concatenate(mass, axis=1), axis=1, include_initial=True)
        key, draw_key = jax.vmap(jax.random.split, out_axes=1)(key)
        u = jax.vmap(lambda k: jax.random.uniform(k, (), dtype=self.h.dtype))(draw_key)
        u = jnp.minimum(u * cumw[:, -1], jnp.nextafter(cumw[:, -1], 0))
        p = jnp.sum(cumw[:, 1:] <= u[:, None], axis=1, dtype=jnp.int32)
        u -= cumw[idx, p]
        pos, rank = self.singles[jnp.minimum(p, n_singles - 1)].swapaxes(0, 1)
        offset = n_singles
        for w, i, a, holes, particles in draws:
            mask = ((p >= offset) & (p < offset + i.shape[1]))[:, None]
            first = jnp.clip(p - offset, 0, i.shape[1] - 1)
            cdf = jnp.cumsum(w[i[idx, first, None], a], axis=1)
            v = jnp.minimum(u, jnp.nextafter(cdf[:, -1], 0))
            second = jnp.sum(cdf <= v[:, None], axis=1, dtype=jnp.int32)
            if len(holes) > len(particles):
                first, second = second, first
            pos = jnp.where(mask, holes[first], pos)
            rank = jnp.where(mask, particles[second], rank)
            offset += i.shape[1]
        y, _ = self.sector.excite(x, pos, vir[row, rank])
        return key, jnp.where(cumw[:, -1, None] > 0, y, x), 0.0

    def excitations(self, *, size: int | None) -> tuple[int, int, int, Callable]:
        """Return block width, block count, excitations per row and a block evaluator.

        `block(singles, indices, i)` returns occupied slots, virtual ranks
        and coefficients. All rows share the same excitation templates.
        """
        shapes = [(len(self.singles), 1)]
        shapes.extend((len(i), len(a)) for _, group in self.doubles for i, a in group)
        width = int(np.max(shapes))
        if size is not None:
            # Round down so a block fits the connection budget.
            width = 1 << (min(width, size).bit_length() - 1)
        lengths = np.prod(shapes, axis=1)
        starts = np.cumulative_sum(
            (lengths + width - 1) // width, dtype=np.int32, include_initial=True
        )

        @jax.jit
        def block(ham, singles, indices, index):
            channel = jnp.sum(index >= starts[1:-1], dtype=jnp.int32)
            offset = (index - jnp.asarray(starts)[channel]) * width
            term = offset + jnp.arange(width, dtype=jnp.int32)

            def single():
                pos, rank = ham.singles[term].swapaxes(0, 1)
                return pos, rank, jnp.where(term < len(ham.singles), singles[:, term], 0)

            def double(table, holes, particles, i, a):
                p, q = divmod(term, len(particles))
                coeff = table[i[:, p], a[:, q]]
                return holes[p], particles[q], jnp.where(p < len(holes), coeff, 0)

            branches = [single]
            for (table, group), addresses in zip(ham.doubles, indices, strict=True):
                branches.extend(
                    partial(double, table, *pair, *addr)
                    for pair, addr in zip(group, addresses, strict=True)
                )
            return jax.lax.switch(channel, branches)

        return width, int(starts[-1]), int(lengths.sum()), partial(block, self)

    def elements(
        self,
        basis: jax.Array,
        *,
        size: int | None = Batch().conns,
    ) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Yield (row, y, coeff) for signed single and double excitations."""
        if not len(self.singles):
            return
        width, n_blocks, _, block = self.excitations(size=size)
        for x, slc in stream(basis, size=None if size is None else size // width):
            vir, _, singles, indices = self.prepare(x)
            for i in range(n_blocks):
                pos, rank, coeff = block(singles, indices, np.int32(i))
                coeff = np.asarray(coeff)
                flat = np.flatnonzero(coeff).astype(np.int32)
                if len(flat):
                    # Bound the number of compiled gather shapes.
                    capacity = min(coeff.size, 1 << (len(flat) - 1).bit_length())
                    padded = np.zeros(capacity, dtype=np.int32)
                    padded[: len(flat)] = flat
                    row, term = np.divmod(padded, width)
                    y, sign = self.sector.excite(x[row], pos[term], vir[row[:, None], rank[term]])
                    y, sign = jax.device_get((y, sign))
                    values = np.multiply(coeff.ravel()[flat], sign[: len(flat)], dtype=coeff.dtype)
                    yield slc.start + row[: len(flat)], y[: len(flat)], values

    @jax.jit(static_argnames="batch")
    def contract(
        self,
        state: VState,
        x: jax.Array,
        logpsi: jax.Array,
        *,
        batch: Batch = Batch(),
        alpha: jax.Array | None = None,
        key: jax.Array | None = None,
        stream_id: int = 0,
    ) -> tuple[
        tuple[jax.Array, jax.Array],
        tuple[jax.Array, jax.Array] | None,
        jax.Array,
    ]:
        """Return the scaled Hamiltonian action, proposal moments and forward count.

        With a key and eps > 0, retain each weak coupling with probability
        |H_xy| / eps and round its magnitude to eps. The optional second column
        is the square root of the estimated noise variance on the same scale.
        """
        n_samples = len(x)
        real = state.model.n_coords == 1
        if not self.eps:
            key = None
        if not len(self.singles):
            phase = jnp.cos(logpsi.imag) if real else jnp.exp(1j * logpsi.imag)
            moments = None
            if alpha is not None:
                moments = jnp.zeros_like(logpsi.real), jnp.full_like(logpsi.real, -jnp.inf)
            return ((self.diag(x) * phase)[:, None], logpsi.real), moments, jnp.asarray(0)

        width, n_blocks, total, block = self.excitations(size=batch.conns)
        limit = n_samples if batch.conns is None else batch.conns // width
        n_windows = (n_samples + limit - 1) // limit
        size = (n_samples + n_windows - 1) // n_windows
        capacity = min(batch.forward or size * width, size * total)
        slots = jnp.arange(capacity, dtype=jnp.int32)

        def window(start):
            x_batch, logpsi_x, keys = chunk((x, logpsi, key), start, size=size)
            if keys is not None:
                keys = jax.vmap(jax.random.fold_in, in_axes=(0, None))(keys, stream_id)
            vir, diag, singles, indices = self.prepare(x_batch)

            def advance(i, carry):
                acc, tail, seen = carry
                positions, ranks, coeffs = block(singles, indices, i)
                if keys is None:
                    active = coeffs != 0
                else:
                    u = jax.vmap(
                        lambda key: jax.random.uniform(
                            jax.random.fold_in(key, i), (width,), coeffs.dtype
                        )
                    )(keys)
                    active = jnp.abs(coeffs) > self.eps * u
                if n_samples % size:
                    active &= (start + jnp.arange(size) < n_samples)[:, None]

                # Scatter only retained addresses, preserving row order.
                active = active.ravel()
                end = jnp.cumsum(active, dtype=jnp.int32)
                target = jnp.where(active, end - 1, active.size)
                flat = jnp.arange(active.size, dtype=jnp.int32)
                selected = jnp.zeros_like(flat).at[target].set(flat, mode="drop")
                filled = (seen % capacity).astype(jnp.int32)
                count = filled + end[-1]

                def take(offset):
                    index = jnp.minimum(offset + slots, count - 1)
                    pick = selected[jnp.maximum(index - filled, 0)]
                    row, term = divmod(pick, width)
                    prev = index < filled
                    return (
                        jnp.where(prev, tail[0], row),
                        jnp.where(prev[:, None], tail[1], positions[term]),
                        jnp.where(prev[:, None], tail[2], ranks[term]),
                        jnp.where(prev, tail[3], coeffs.ravel()[pick]),
                    )

                def consume(j, acc):
                    action, logscale, noise, degree, moment = acc
                    offset = j * capacity
                    valid = offset + slots < count
                    row, pos, rank, coeff = take(offset)
                    y, sign = self.sector.excite(x_batch[row], pos, vir[row[:, None], rank])
                    logpsi_y = jnp.where(valid, state(y), -jnp.inf)
                    peak = jnp.maximum(logscale, jax.ops.segment_max(logpsi_y.real, row, size))
                    shift = jnp.where(peak == -jnp.inf, 0, peak)
                    delta = logscale - shift
                    logpsi_y -= shift[row]
                    psi = jnp.exp(logpsi_y)
                    if real:
                        psi = psi.real

                    weight = jnp.abs(coeff)
                    if keys is not None:
                        # Each retained weak edge contributes eps * gap * |ψ(y)|².
                        gap = jnp.maximum(self.eps - weight, 0)
                        noise = noise * jnp.exp(2 * delta) + jax.ops.segment_sum(
                            self.eps * gap * jnp.abs(psi) ** 2, row, size
                        )
                        coeff = jnp.copysign(jnp.maximum(weight, self.eps), coeff)
                    action = action * jnp.exp(delta) + jax.ops.segment_sum(
                        coeff * sign * psi, row, size
                    )

                    if alpha is not None:
                        weight = jnp.where(valid & (weight >= self.eps), weight, 0)
                        power = jnp.where(alpha == 0, 0, alpha * logpsi_y.real)
                        factor = jnp.exp(jnp.where(alpha == 0, 0, alpha * delta))
                        degree += jax.ops.segment_sum(weight, row, size)
                        moment = moment * factor + jax.ops.segment_sum(
                            weight * jnp.exp(power), row, size
                        )
                    return action, peak, noise, degree, moment

                # Flush the shared tail once, after all channels in the window.
                last = i == n_blocks - 1
                steps = (count + jnp.where(last, capacity - 1, 0)) // capacity
                acc = jax.lax.fori_loop(jnp.int32(0), steps, consume, acc)
                return acc, take(steps * capacity), seen + end[-1]

            action = jnp.zeros(
                size, dtype=jnp.result_type(diag, logpsi_x.real if real else logpsi_x)
            )
            peak = jnp.full_like(logpsi_x.real, -jnp.inf)
            noise = None if keys is None else jnp.zeros_like(action.real)
            degree = moment = None
            if alpha is not None:
                degree = moment = jnp.zeros(size, dtype=jnp.result_type(action.real, alpha))
            acc = action, peak, noise, degree, moment
            pos = jnp.zeros((capacity, self.singles.shape[-1]), jnp.int32)
            tail = (slots, pos, pos, jnp.zeros(capacity, self.h.dtype))
            acc, _, count = jax.lax.fori_loop(
                jnp.int32(0), jnp.int32(n_blocks), advance, (acc, tail, jnp.asarray(0))
            )

            action, peak, noise, degree, moment = acc
            moments = None
            if alpha is not None:
                moments = degree, jnp.log(moment) + jnp.where(alpha == 0, 0, alpha * peak)

            # The diagonal contributes to Hψ but not to the proposal measure.
            logscale = jnp.maximum(logpsi_x.real, peak)
            shift = jnp.where(logscale == -jnp.inf, 0, logscale)
            factor = jnp.exp(peak - shift)
            psi = jnp.exp(logpsi_x - shift)
            action = action * factor + diag * (psi.real if real else psi)
            value = action[:, None]
            if noise is not None:
                value = jnp.stack((action, jnp.sqrt(noise) * factor), axis=1)
            steps = (count + capacity - 1) // capacity
            return ((value, logscale), moments), steps * capacity

        output, forward_counts = jax.lax.map(window, jnp.arange(n_windows, dtype=jnp.int32) * size)
        action, moments = jax.tree.map(lambda a: a.reshape((-1,) + a.shape[2:])[:n_samples], output)
        return action, moments, forward_counts.sum()
