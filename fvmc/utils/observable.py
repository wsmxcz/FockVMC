"""Fermionic observables from normalized weights and cached log amplitudes."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike

from ..hilbert import FermionSector
from ..vstate import VState
from .batch import Batch


@jax.jit(static_argnames="batch")
def rdm1(
    state: VState,
    sector: FermionSector,
    x: ArrayLike,
    w: ArrayLike,
    logpsi: ArrayLike,
    *,
    batch: Batch = Batch(),
) -> jax.Array:
    """Return ⟨c†_fp c_fq⟩ with axes (f, p, q)."""
    counts = sector.n_fermions
    n_orb = sector.n_modes // len(counts)
    dtype = jnp.result_type(w, state.model.dtype)
    f, p = jnp.divmod(x, n_orb)
    rdm = jnp.zeros((len(counts), n_orb, n_orb), dtype=dtype).at[f, p, p].add(w[:, None])
    occ_comp = np.repeat(np.arange(len(counts)), counts)
    vir_comp = np.repeat(np.arange(len(counts)), n_orb - np.asarray(counts))
    i, a = np.nonzero(occ_comp[:, None] == vir_comp)
    if not len(i):
        return rdm
    pos, rank = jnp.asarray(i, jnp.int32), jnp.asarray(a, jnp.int32)
    vir = sector.vir(x)
    total = len(x) * len(i)
    size = min(batch.conns or total, total)
    single_label = sector.single_label

    def accumulate(k, rdm):
        index = k * size + jnp.arange(size, dtype=jnp.int32)
        row, term = jnp.divmod(index, len(i))
        slot = pos[term]
        p, q = x[row, slot], vir[row, rank[term]]
        valid = (index < total) & (w[row] > 0)
        if single_label is not None:
            valid &= single_label[p] == single_label[q]
        y, sign = sector.excite(x[row], slot[:, None], q[:, None])
        logpsi_y, _ = state.evaluate(y, size=batch.forward, mask=valid)
        value = w[row] * sign * jnp.exp(jnp.where(valid, logpsi_y - logpsi[row], -jnp.inf))
        if state.model.n_coords == 1:
            value = value.real
        return rdm.at[p // n_orb, p % n_orb, q % n_orb].add(value.astype(dtype))

    return jax.lax.fori_loop(0, (total + size - 1) // size, accumulate, rdm)


def rdm2(
    state: VState,
    sector: FermionSector,
    x: ArrayLike,
    w: ArrayLike,
    logpsi: ArrayLike,
    *,
    batch: Batch = Batch(),
) -> np.ndarray:
    """Return ⟨c†_fp c†_gq c_gs c_fr⟩ with axes (f, g, p, q, r, s)."""
    counts = sector.n_fermions
    n_comp = len(counts)
    n_orb = sector.n_modes // n_comp
    x, w, logpsi, single_label, pair_label = jax.device_get(
        (x, w, logpsi, sector.single_label, sector.pair_label)
    )
    active = w > 0
    x, w, logpsi = x[active], w[active], logpsi[active]
    rdm = np.zeros(
        (n_comp, n_comp) + (n_orb,) * 4,
        dtype=np.result_type(w.dtype, state.model.dtype),
    )

    # Direct and exchange contributions of occupied pairs.
    occ = np.zeros((len(x), sector.n_modes), dtype=bool)
    occ[np.arange(len(x))[:, None], x] = True
    density = (occ.T @ (w[:, None] * occ)).reshape(n_comp, n_orb, n_comp, n_orb).swapaxes(1, 2)
    p, q = np.indices((n_orb, n_orb))
    rdm[:, :, p, q, p, q] = density
    for f in range(n_comp):
        rdm[f, f, p, q, q, p] -= density[f, f]
    if not len(x) or x.shape[1] < 2 or x.shape[1] == sector.n_modes:
        return rdm

    # Group occupied slots and virtual ranks by their conserved components.
    vir = np.nonzero(~occ)[1].astype(np.int32).reshape(len(x), sector.n_modes - x.shape[1])
    occ_comp = np.repeat(np.arange(n_comp), counts)
    vir_comp = np.repeat(np.arange(n_comp), n_orb - np.asarray(counts))
    channels = [
        (np.flatnonzero(occ_comp == f)[:, None], np.flatnonzero(vir_comp == f)[:, None])
        for f in range(n_comp)
    ]
    i, j = np.triu_indices(len(occ_comp), 1)
    a, b = np.triu_indices(len(vir_comp), 1)
    for f in range(n_comp):
        for g in range(f, n_comp):
            src = (occ_comp[i] == f) & (occ_comp[j] == g)
            dst = (vir_comp[a] == f) & (vir_comp[b] == g)
            channels.append((np.column_stack((i[src], j[src])), np.column_stack((a[dst], b[dst]))))

    for pos, rank in channels:
        n_terms = len(pos) * len(rank)
        if not n_terms:
            continue
        total = len(x) * n_terms
        size = batch.conns or total
        is_single = pos.shape[1] == 1
        pos = pos.astype(np.int32)
        for start in range(0, total, size):
            row, term = np.divmod(np.arange(start, min(start + size, total)), n_terms)
            i, a = np.divmod(term, len(rank))
            slots = pos[i]
            src = x[row[:, None], slots]
            dst = vir[row[:, None], rank[a]]
            valid = None
            if pair_label is not None:
                if is_single:
                    valid = single_label[src[:, 0]] == single_label[dst[:, 0]]
                else:
                    p, q = src.T
                    r, s = dst.T
                    valid = pair_label[q * (q - 1) // 2 + p] == pair_label[s * (s - 1) // 2 + r]
            sources = x[row]
            y, sign = sector.excite(sources, slots, dst)
            logpsi_y, _ = state.evaluate(y, size=batch.forward, mask=valid)
            logpsi_y, sign = jax.device_get((logpsi_y, sign))
            if valid is not None:
                logpsi_y = np.where(valid, logpsi_y, -np.inf)
            value = w[row] * sign * np.exp(logpsi_y - logpsi[row])
            if state.model.n_coords == 1:
                value = value.real

            if is_single:
                # One forward evaluation serves every occupied spectator.
                f, p = np.divmod(src, n_orb)
                g, q = np.divmod(sources, n_orb)
                r, s = dst % n_orb, q
                value = value[:, None] * (sources != src)
            else:
                (f, g), (p, q) = np.divmod(src.T, n_orb)
                r, s = dst.T % n_orb
            np.add.at(rdm, (f, g, p, q, r, s), value)
            np.add.at(rdm, (g, f, q, p, s, r), value)
            exchange = -value * (f == g)
            np.add.at(rdm, (f, g, p, q, s, r), exchange)
            np.add.at(rdm, (g, f, q, p, r, s), exchange)
    return rdm


@jax.jit
def density_moments(
    sector: FermionSector,
    x: ArrayLike,
    w: ArrayLike,
) -> dict[str, jax.Array]:
    """Return ⟨n_p⟩ and ⟨n_p n_q⟩ summed over components."""
    occ = sector.occ(x).reshape(len(x), len(sector.n_fermions), -1).sum(axis=1, dtype=w.dtype)
    return {"density": w @ occ, "product": (w[:, None] * occ).T @ occ}


@jax.jit(static_argnames="batch")
def spin_correlation(
    state: VState,
    sector: FermionSector,
    x: ArrayLike,
    w: ArrayLike,
    logpsi: ArrayLike,
    *,
    batch: Batch = Batch(),
) -> jax.Array:
    """Return ⟨S_p · S_q⟩ including on-site spin fluctuations."""
    na, nb = sector.n_fermions
    n_orb = sector.n_modes // 2
    up, down = jnp.split(sector.occ(x), 2, axis=1)
    sz = 0.5 * (up.astype(w.dtype) - down.astype(w.dtype))
    corr = ((w[:, None] * sz).T @ sz).astype(jnp.result_type(w, state.model.dtype))
    corr = corr.at[jnp.diag_indices(n_orb)].add(0.5 * (w @ (up ^ down)))
    if not na or not nb:
        return corr
    total = len(x) * na * nb
    size = min(total, batch.conns or total)
    pair_label = sector.pair_label

    def accumulate(k, corr):
        index = k * size + jnp.arange(size, dtype=jnp.int32)
        row, term = jnp.divmod(index, na * nb)
        i, j = jnp.divmod(term, nb)
        p, q = x[row, i], x[row, na + j] - n_orb
        valid = (index < total) & (w[row] > 0) & ~up[row, q] & ~down[row, p]
        if pair_label is not None:
            a, b = n_orb + p, n_orb + q
            valid &= pair_label[b * (b - 1) // 2 + p] == pair_label[a * (a - 1) // 2 + q]
        y, sign = sector.excite(
            x[row], jnp.stack((i, na + j), axis=1), jnp.stack((q, n_orb + p), axis=1)
        )
        logpsi_y, _ = state.evaluate(y, size=batch.forward, mask=valid)
        value = -0.5 * w[row] * sign * jnp.exp(jnp.where(valid, logpsi_y - logpsi[row], -jnp.inf))
        if state.model.n_coords == 1:
            value = value.real
        value = value.astype(corr.dtype)
        return corr.at[p, q].add(value).at[q, p].add(value)

    return jax.lax.fori_loop(0, (total + size - 1) // size, accumulate, corr)
