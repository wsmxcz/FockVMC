from __future__ import annotations

from collections.abc import Iterator

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike
from scipy.sparse import csr_matrix, diags

from ..hilbert import FermionSector, QuditSector
from ..utils.batch import Batch, chunk, stream
from ..vstate import VState


class Operator:
    """Operator on the canonical configurations of a Hilbert sector."""

    __slots__ = ()
    sector: FermionSector | QuditSector

    def diag(self, x: jax.Array) -> jax.Array:
        """Return ⟨x|O|x⟩ for each configuration."""
        raise NotImplementedError

    def conns(self, x: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Return replacement positions, new values and coefficients before reordering.

        `pos` and `val` have shape `(B, K, R)` for B configurations, K connections
        and R replacements. `coeff` has shape `(B, K)` and vanishes for forbidden
        transitions. The sector supplies the fermionic sign. Operators with specialized
        connection storage can override elements, contract and propose directly.
        """
        raise NotImplementedError

    def elements(
        self,
        basis: jax.Array,
        *,
        size: int | None = Batch().conns,
    ) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Yield `(row, y, coeff)` for signed off-diagonal contributions to `O[x, y]`."""
        width = jax.eval_shape(self.conns, basis[:1])[2].shape[1]
        if not width:
            return
        for x, slc in stream(basis, size=None if size is None else max(1, size // width)):
            pos, val, coeff = self.conns(x)
            coeff = np.asarray(coeff)
            row, term = np.nonzero(coeff)
            if len(row):
                y, sign = self.sector.excite(x[row], pos[row, term], val[row, term])
                y, sign = jax.device_get((y, sign))
                yield row + slc.start, y, np.multiply(coeff[row, term], sign, dtype=coeff.dtype)

    def matrix(
        self,
        basis: ArrayLike,
        *,
        conns: int | None = Batch().conns,
    ) -> csr_matrix:
        """Assemble the operator projected onto the supplied basis."""
        x = jnp.asarray(basis, dtype=jnp.int32)
        diagonal = np.asarray(self.diag(x))
        if not x.shape[1]:
            return diags(diagonal, format="csr")

        # Treat each ordered configuration as one fixed-width lookup key.
        dtype = np.dtype((np.void, x.dtype.itemsize * x.shape[1]))
        labels = np.ascontiguousarray(basis, dtype=np.int32).view(dtype).ravel()
        order = labels.argsort()
        labels = labels[order]
        rows = [np.arange(len(x))]
        cols = rows.copy()
        values = [diagonal]
        for row, y, coeff in self.elements(x, size=conns):
            target = np.ascontiguousarray(y).view(dtype).ravel()
            pos = labels.searchsorted(target).clip(max=len(x) - 1)
            keep = labels[pos] == target
            rows.append(row[keep])
            cols.append(order[pos[keep]])
            values.append(coeff[keep])
        indices = np.concatenate(rows), np.concatenate(cols)
        matrix = csr_matrix((np.concatenate(values), indices), shape=(len(x), len(x)))
        matrix.eliminate_zeros()
        return matrix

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
        """Return the scaled action, optional proposal moments and forward count.

        `value[:, 0] * exp(logscale)` gives the action at each configuration.
        With `alpha`, the moments are the total outgoing proposal weight and
        the log of the weighted sum of neighboring amplitudes raised in
        magnitude to `alpha`. The forward count includes padding.
        """
        n_samples = len(x)
        real = state.model.n_coords == 1
        width = jax.eval_shape(self.conns, x[:1])[2].shape[1]
        if not width:
            phase = jnp.cos(logpsi.imag) if real else jnp.exp(1j * logpsi.imag)
            moments = None
            if alpha is not None:
                moments = jnp.zeros_like(logpsi.real), jnp.full_like(logpsi.real, -jnp.inf)
            return ((self.diag(x) * phase)[:, None], logpsi.real), moments, jnp.asarray(0)

        limit = n_samples if batch.conns is None else max(1, batch.conns // width)
        n_windows = (n_samples + limit - 1) // limit
        size = (n_samples + n_windows - 1) // n_windows
        capacity = min(batch.forward or size * width, size * width)
        slots = jnp.arange(capacity, dtype=jnp.int32)

        def window(start):
            x_batch, logpsi_x = chunk((x, logpsi), start, size=size)
            pos, val, coeff = self.conns(x_batch)
            if n_samples % size:
                coeff = jnp.where((start + jnp.arange(size) < n_samples)[:, None], coeff, 0)
            active = (coeff != 0).ravel()

            # Compact row-major addresses without expanding the replacement arrays.
            end = jnp.cumsum(active, dtype=jnp.int32)
            target = jnp.where(active, end - 1, active.size)
            flat = jnp.arange(active.size, dtype=jnp.int32)
            selected = jnp.zeros_like(flat).at[target].set(flat, mode="drop")
            count = end[-1]
            steps = (count + capacity - 1) // capacity

            def consume(j, acc):
                action, logscale, moment = acc
                index = j * capacity + slots
                valid = index < count
                row, term = divmod(selected[jnp.minimum(index, count - 1)], width)
                y, sign = self.sector.excite(x_batch[row], pos[row, term], val[row, term])
                logpsi_y = jnp.where(valid, state(y), -jnp.inf)
                peak = jnp.maximum(
                    logscale, jax.ops.segment_max(logpsi_y.real, row, size, indices_are_sorted=True)
                )
                shift = jnp.where(peak == -jnp.inf, 0, peak)
                delta = logscale - shift
                logpsi_y -= shift[row]
                psi = jnp.exp(logpsi_y)
                if real:
                    psi = psi.real
                coeff_y = coeff[row, term]
                action = action * jnp.exp(delta) + jax.ops.segment_sum(
                    coeff_y * sign * psi, row, size, indices_are_sorted=True
                )
                if alpha is not None:
                    weight = jnp.where(valid, jnp.abs(coeff_y), 0)
                    power = jnp.where(alpha == 0, 0, alpha * logpsi_y.real)
                    factor = jnp.exp(jnp.where(alpha == 0, 0, alpha * delta))
                    moment = moment * factor + jax.ops.segment_sum(
                        weight * jnp.exp(power), row, size, indices_are_sorted=True
                    )
                return action, peak, moment

            diag = self.diag(x_batch)
            action = jnp.zeros(
                size, dtype=jnp.result_type(diag, coeff, logpsi_x.real if real else logpsi_x)
            )
            peak = jnp.full_like(logpsi_x.real, -jnp.inf)
            moment = None
            if alpha is not None:
                moment = jnp.zeros(size, dtype=jnp.result_type(action.real, alpha))
            action, peak, moment = jax.lax.fori_loop(
                jnp.int32(0), steps, consume, (action, peak, moment)
            )
            moments = None
            if alpha is not None:
                degree = jnp.abs(coeff).sum(axis=1)
                moments = degree, jnp.log(moment) + jnp.where(alpha == 0, 0, alpha * peak)

            # The diagonal contributes to Oψ but not to the proposal measure.
            logscale = jnp.maximum(logpsi_x.real, peak)
            shift = jnp.where(logscale == -jnp.inf, 0, logscale)
            psi = jnp.exp(logpsi_x - shift)
            action = action * jnp.exp(peak - shift) + diag * (psi.real if real else psi)
            return ((action[:, None], logscale), moments), steps * capacity

        output, forward_counts = jax.lax.map(window, jnp.arange(n_windows, dtype=jnp.int32) * size)
        action, moments = jax.tree.map(lambda a: a.reshape((-1,) + a.shape[2:])[:n_samples], output)
        return action, moments, forward_counts.sum()


class Hamiltonian(Operator):
    """Hermitian coefficients with a symmetric nonnegative proposal measure."""

    __slots__ = ()

    @jax.jit
    def propose(self, key: jax.Array, x: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Return keys, proposed configurations and zero MH correction.

        The proposal weight is the sum of absolute term coefficients connecting
        the two configurations. Isolated configurations stay fixed.
        """
        key, draw_key = jax.vmap(jax.random.split, out_axes=1)(key)
        pos, val, coeff = self.conns(x)
        if not coeff.shape[1]:
            return key, x, 0.0
        cumw = jnp.cumsum(jnp.abs(coeff), axis=1)
        degree = cumw[:, -1]
        u = jax.vmap(lambda k: jax.random.uniform(k, (), dtype=degree.dtype))(draw_key)
        threshold = jnp.minimum(u * degree, jnp.nextafter(degree, 0))
        term = jnp.sum(cumw <= threshold[:, None], axis=1, dtype=jnp.int32)
        term = jnp.where(degree > 0, term, 0)
        idx = jnp.arange(len(x), dtype=jnp.int32)
        y, _ = self.sector.excite(x, pos[idx, term], val[idx, term])
        return key, jnp.where((degree > 0)[:, None], y, x), 0.0
