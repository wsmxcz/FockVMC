from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Self

import jax
import jax.numpy as jnp
from jax.typing import ArrayLike

from ..hilbert import FermionSector, QuditSector
from ..operator.base import Hamiltonian, Operator
from ..utils import stats, tree
from ..utils.batch import Batch
from ..vstate import VState
from .base import Sampler


@tree.register(
    dynamic=("proposal", "x", "key", "alpha"),
    static=("beta", "n_draws", "discard_steps", "adaptive"),
)
@dataclass(slots=True, eq=False)
class MCSampler(Sampler):
    """Run persistent chains with local or Hamiltonian proposals.

    Local moves sample |ψ|^α. Hamiltonian moves sample d |ψ|^α, where d is
    the sum of outgoing proposal weights. Each draw measures the source
    or its proposal independently of the Metropolis decision.
    """

    checkpoint_fields = ("x", "key", "alpha")

    proposal: FermionSector | QuditSector | Hamiltonian
    x: jax.Array
    key: jax.Array
    alpha: jax.Array
    beta: float | None
    adaptive: bool
    n_draws: int = 1
    discard_steps: int = 1

    @classmethod
    def init(
        cls,
        proposal: FermionSector | QuditSector | Hamiltonian,
        state: VState,
        *,
        key: jax.Array,
        alpha: float | None = 2.0,
        beta: float | None = None,
        x: ArrayLike | None = None,
        n_chains: int | None = None,
        n_draws: int = 1,
        thermal_steps: int = 128,
        discard_steps: int = 16,
        batch: Batch = Batch(),
    ) -> Self:
        """Split `key` across chains and thermalize at the current parameters.

        Set `alpha` in [0, 2] or use `None` to adapt from 2 using the energy residual.
        For Hamiltonian proposals, `beta` is the probability of measuring
        the proposed endpoint (default 0.5). With local proposals, leave
        `beta` unset to measure the chain before each transition.

        Pass `x` with one initial configuration per chain or set `n_chains` to
        draw initial configurations uniformly from the sector (1024 by default).

        `thermal_steps` runs once at initialization. Each measurement skips
        `discard_steps` transitions, then retains `n_draws` consecutive draws
        per chain. `batch.forward` limits the evaluation block during initialization.
        """
        if alpha is not None and not 0 <= alpha <= 2:
            raise ValueError("alpha must be in [0, 2]")
        if isinstance(proposal, Hamiltonian):
            sector = proposal.sector
            beta = 0.5 if beta is None else float(beta)
            if not 0 <= beta <= 1:
                raise ValueError("beta must be in [0, 1]")
        else:
            sector = proposal
            if beta is not None:
                raise ValueError("beta requires a Hamiltonian proposal")

        x_key, key = jax.random.split(key)
        if n_draws <= 0 or thermal_steps < 0 or discard_steps < 0:
            raise ValueError("require positive n_draws and nonnegative step counts")
        if x is None:
            n_chains = 1024 if n_chains is None else n_chains
            if n_chains <= 0:
                raise ValueError("n_chains must be positive")
            x = sector.random(n_chains, key=x_key)
        else:
            if n_chains is not None:
                raise ValueError("provide either n_chains or x")
            x = jnp.asarray(x, dtype=jnp.int32)
            if not len(x) or x.shape[1:] != sector.shape:
                raise ValueError(f"expected x of shape (n_chains, {sector.shape[0]})")
        key = jax.random.split(key, len(x))
        sampler = cls(
            proposal=proposal,
            beta=beta,
            x=x,
            key=key,
            alpha=jnp.asarray(2.0 if alpha is None else alpha, dtype=jnp.result_type(float)),
            adaptive=alpha is None,
            n_draws=n_draws,
            discard_steps=discard_steps,
        )
        if thermal_steps:
            sampler.x, sampler.key, *_ = sampler.step(
                state, n_draws=0, discard_steps=thermal_steps, forward=batch.forward
            )
        return sampler

    @jax.jit(static_argnames=("n_draws", "discard_steps", "forward"))
    def step(
        self,
        state: VState,
        *,
        n_draws: int,
        discard_steps: int,
        forward: int | None,
    ) -> tuple:
        """Return new chains and draw-major samples without mutating the sampler."""
        alpha, beta = self.alpha, self.beta
        n_keys = 4 if beta else 3
        logpsi, n_forward = state.evaluate(self.x, size=forward)

        def transition(carry: tuple, _: None) -> tuple:
            key, x, logpsi, n_forward = carry
            key, y, correction = self.proposal.propose(key, x)

            active = jnp.any(y != x, axis=-1)
            logpsi_y, count = state.evaluate(y, size=forward, mask=active)
            delta = logpsi_y.real - logpsi.real
            log_ratio = jnp.where(alpha == 0, 0, alpha * delta) + correction

            keys = jax.vmap(lambda k: jax.random.split(k, n_keys), out_axes=1)(key)
            key, accept_key, sample_key = keys[:3]
            u = jax.vmap(
                lambda k: jax.random.uniform(
                    k, (), dtype=log_ratio.dtype, minval=jnp.finfo(log_ratio.dtype).tiny
                )
            )(accept_key)
            accept = active & (jnp.log(u) < log_ratio)
            x_next = jnp.where(accept[:, None], y, x)
            logpsi_next = jnp.where(accept, logpsi_y, logpsi)
            carry = key, x_next, logpsi_next, n_forward + count

            # Measure the source or proposal independently of acceptance.
            sample, value = x, logpsi
            if beta:
                take = active & jax.vmap(jax.random.bernoulli, in_axes=(0, None))(keys[3], beta)
                sample = jnp.where(take[:, None], y, x)
                value = jnp.where(take, logpsi_y, logpsi)
            logabs = logpsi.real if self.adaptive else None
            return carry, ((sample, value, sample_key, logabs), accept.sum())

        carry = self.key, self.x, logpsi, n_forward
        if discard_steps:
            carry, _ = jax.lax.scan(transition, carry, None, length=discard_steps)
        carry, (samples, accepted) = jax.lax.scan(transition, carry, None, length=n_draws)
        key, x, _, n_forward = carry
        samples = jax.tree.map(lambda a: a.reshape(n_draws * len(x), *a.shape[2:]), samples)
        return x, key, samples, {"n_accept": accepted.sum(), "n_forward": n_forward}

    def measure(
        self,
        state: VState,
        ops: Mapping[str, Operator],
        *,
        batch: Batch = Batch(),
        optimize: bool = False,
    ) -> tuple:
        """Measure consecutive draws at fixed parameters, then update persistent chains."""
        x_next, next_key, samples, sampling = self.step(
            state,
            n_draws=self.n_draws,
            discard_steps=self.discard_steps,
            forward=batch.forward,
        )
        x, logpsi, key, logabs = samples
        proposal, alpha, beta = self.proposal, self.alpha, self.beta
        sampling.update(n_chains=len(self.x), n_draws=self.n_draws, n_samples=len(x), alpha=alpha)

        logr = jnp.where(alpha == 0, 0, alpha * logpsi.real)
        operators = dict.fromkeys(ops.values())
        if beta is not None:
            operators[proposal] = None
        energy = ops.get("energy", proposal)
        actions = {}
        for i, op in enumerate(operators, 1):
            actions[op], moments, count = op.contract(
                state,
                x,
                logpsi,
                batch=batch,
                key=key,
                stream_id=0 if op is energy else i,
                alpha=alpha if op is proposal else None,
            )
            sampling["n_forward"] += count
            if moments is not None:
                degree, logm = moments
                logr = jnp.logaddexp(
                    jnp.log1p(-beta) + jnp.log(degree) + logr, jnp.log(beta) + logm
                )

        record, sqrtw, residual = stats.statistics(
            logpsi,
            logr,
            {name: actions[op] for name, op in ops.items()},
            sampling,
            n_coords=state.model.n_coords if optimize else 0,
        )
        if logabs is not None and residual is not None:
            self.alpha = jax.block_until_ready(self.adapt(logabs, sqrtw, residual))
        self.x, self.key = x_next, next_key
        return record, x, sqrtw, residual

    @jax.jit
    def adapt(self, logabs: jax.Array, sqrtw: jax.Array, residual: jax.Array) -> jax.Array:
        """Minimize the energy variance bound using paired source and measured samples."""
        alpha = self.alpha
        score = sqrtw**2 * jnp.sum(residual**2, axis=-1)
        lo, hi = logabs.min(), logabs.max()
        peak = score.max()
        valid = jnp.isfinite(lo) & jnp.isfinite(hi) & (lo < hi) & jnp.isfinite(peak) & (peak > 0)
        logabs = jnp.where(valid, logabs, 0) - jnp.where(valid, hi, 0)
        logs = jnp.log(jnp.where(valid, score, 1))

        def bisect(_, bounds):
            low, high = bounds
            mid = (low + high) * 0.5
            z = (mid - alpha) * logabs
            grad = (jax.nn.softmax(z) - jax.nn.softmax(logs - z)) @ logabs
            return jnp.where(grad < 0, mid, low), jnp.where(grad < 0, high, mid)

        low, high = jax.lax.fori_loop(
            0, 24, bisect, (jnp.zeros_like(alpha), jnp.full_like(alpha, 2))
        )
        return jnp.where(valid, jnp.where(low == 0, low, high), alpha)
