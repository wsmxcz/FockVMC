from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Self

import jax
import jax.numpy as jnp
from jax.scipy.special import logsumexp
from jax.typing import ArrayLike

from ..hilbert import FermionSector, QuditSector
from ..operator.base import Hamiltonian, Operator
from ..utils import tree
from ..utils.batch import Batch
from ..vstate import VState
from .base import Sampler


@tree.register(dynamic=("proposal", "x", "key"), static=("n_draws", "discard_steps"))
@dataclass(slots=True, eq=False)
class MCSampler(Sampler):
    """Sample the Born distribution with persistent Metropolis chains.

    The sector proposes local moves. After each measurement the final chain
    configurations become the starting points for the next measurement.
    """

    checkpoint_fields = ("x", "key")

    proposal: FermionSector | QuditSector | Hamiltonian
    x: jax.Array
    key: jax.Array
    n_draws: int = 1
    discard_steps: int = 1

    @classmethod
    def init(
        cls,
        sector: FermionSector | QuditSector,
        state: VState,
        *,
        key: jax.Array,
        x: ArrayLike | None = None,
        n_chains: int | None = None,
        n_draws: int = 1,
        thermal_steps: int = 32,
        discard_steps: int = 1,
        batch: Batch = Batch(),
        **options: Any,
    ) -> Self:
        """Split `key` across chains and thermalize at the current parameters.

        Pass `x` with one initial configuration per chain or set `n_chains` to
        draw initial configurations uniformly from the sector (1024 by default).

        `thermal_steps` runs once at initialization. Each measurement skips
        `discard_steps` transitions, then retains `n_draws` consecutive draws
        per chain. `batch.forward` limits the evaluation block during initialization.
        """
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
        options.setdefault("proposal", sector)
        sampler = cls(x=x, key=key, n_draws=n_draws, discard_steps=discard_steps, **options)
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
        """Return new chains and [draw, chain] samples without mutating the sampler."""
        is_ham = isinstance(self, HamSampler)
        logpsi, n_forward = state.evaluate(self.x, size=forward)

        def transition(carry: tuple, _: None) -> tuple:
            key, x, logpsi, n_forward = carry
            proposal = self.proposal.propose(key, x)
            key, y = proposal[:2]

            active = jnp.any(y != x, axis=-1)
            logpsi_y, n_evaluated = state.evaluate(y, size=forward, mask=active)
            delta = logpsi_y.real - logpsi.real
            if is_ham:
                log_ratio = jnp.where(self.alpha == 0, 0, self.alpha * delta)
            else:
                log_ratio = 2 * delta + proposal[2]

            keys = jax.vmap(lambda k: jax.random.split(k, 4 if is_ham else 3), out_axes=1)(key)
            key, accept_key, sample_key = keys[:3]
            u = jax.vmap(
                lambda k: jax.random.uniform(
                    k, (), dtype=log_ratio.dtype, minval=jnp.finfo(log_ratio.dtype).tiny
                )
            )(accept_key)
            accept = active & (jnp.log(u) < log_ratio)
            x_next = jnp.where(accept[:, None], y, x)
            logpsi_next = jnp.where(accept, logpsi_y, logpsi)
            carry = key, x_next, logpsi_next, n_forward + n_evaluated

            if is_ham:
                take = active & jax.vmap(jax.random.bernoulli)(keys[3])
                sample = jnp.where(take[:, None], y, x), jnp.where(take, logpsi_y, logpsi)
            else:
                sample = x_next, logpsi_next
            return carry, ((*sample, sample_key), accept.sum())

        carry = self.key, self.x, logpsi, n_forward
        if discard_steps:
            carry, _ = jax.lax.scan(transition, carry, None, length=discard_steps)
        carry, (samples, accepted) = jax.lax.scan(transition, carry, None, length=n_draws)
        key, x, _, n_forward = carry
        sampling = {"n_accept": accepted.sum(), "n_forward": n_forward}
        return x, key, samples, sampling

    def measure(
        self, state: VState, ops: Mapping[str, Operator], *, batch: Batch = Batch()
    ) -> tuple:
        """Measure consecutive draws at fixed parameters, then update persistent chains."""
        n_chains = len(self.x)
        n_samples = n_chains * self.n_draws
        x_next, next_key, samples, sampling = self.step(
            state,
            n_draws=self.n_draws,
            discard_steps=self.discard_steps,
            forward=batch.forward,
        )
        x, logpsi, key = (a.reshape(n_samples, *a.shape[2:]) for a in samples)
        sampling.update(n_chains=n_chains, n_draws=self.n_draws, n_samples=n_samples)

        ham = self.proposal if isinstance(self, HamSampler) else None
        energy = ops.get("energy", ham)
        unique = dict.fromkeys(ops.values())
        if ham is not None:
            unique[ham] = None
        actions = {}
        for stream_id, op in enumerate(unique, 1):
            actions[op], moments, n_forward = op.contract(
                state,
                x,
                logpsi,
                batch=batch,
                key=key,
                stream_id=0 if op is energy else stream_id,
                alpha=self.alpha if op is ham else None,
            )
            sampling["n_forward"] += n_forward
            if op is ham:
                ham_moments = moments

        if ham is None:
            logr = 2 * logpsi.real
        else:
            sampling["alpha"] = self.alpha
            logr, self.alpha = self.log_density(logpsi.real, *ham_moments)

        self.x, self.key = x_next, next_key
        return x, logpsi, logr, {name: actions[op] for name, op in ops.items()}, sampling


@tree.register(
    dynamic=("proposal", "x", "key", "alpha"),
    static=("n_draws", "discard_steps", "adaptive"),
)
@dataclass(slots=True, eq=False, kw_only=True)
class HamSampler(MCSampler):
    """Propose moves along Hamiltonian connections and recycle both endpoints.

    The chain density is proportional to `d(x) |ψ(x)|^α`, where `d(x)` is
    the sum of outgoing proposal weights. A measurement picks either
    endpoint with equal probability, independently of acceptance. The
    measurement density accounts for this choice.
    """

    checkpoint_fields = ("x", "key", "alpha")

    alpha: jax.Array
    adaptive: bool

    @classmethod
    def init(
        cls,
        ham: Hamiltonian,
        state: VState,
        *,
        alpha: float | None = None,
        discard_steps: int = 16,
        **kwargs: Any,
    ) -> Self:
        """Use `ham` for proposals and the initial `state` for thermalization.

        Set `alpha` in [0, 2] for a fixed exponent. With `None`, the exponent
        starts at 2 and adapts after each measurement. Pass `key`, chain
        initialization and draw settings as in `MCSampler.init`.
        """
        if alpha is not None and not 0 <= alpha <= 2:
            raise ValueError("alpha must be in [0, 2]")
        return super(HamSampler, cls).init(
            ham.sector,
            state,
            proposal=ham,
            discard_steps=discard_steps,
            adaptive=alpha is None,
            alpha=jnp.asarray(2.0 if alpha is None else alpha, dtype=jnp.result_type(float)),
            **kwargs,
        )

    @jax.jit
    def log_density(
        self, logabs: jax.Array, d: jax.Array, logm: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        """Return the current mixture log density and the next tempering exponent."""
        alpha = self.alpha
        logd = jnp.log(d)
        tempered = jnp.where(alpha == 0, 0, alpha * logabs)
        logr = jnp.logaddexp(logd + tempered, logm) - jnp.log(2.0)
        if not self.adaptive:
            return logr, alpha

        logw_adapt = logd - logr
        logz2 = logsumexp(logw_adapt + 2 * logabs)
        radius = jnp.log(jnp.asarray(2, dtype=alpha.dtype))

        def bisect(_: jax.Array, bounds: tuple) -> tuple:
            low, high = bounds
            mid = 0.5 * (low + high)
            distance = (
                logsumexp(logw_adapt + mid * logabs)
                + logsumexp(logw_adapt + (4 - mid) * logabs)
                - 2 * logz2
            )
            outside = distance > radius
            return jnp.where(outside, mid, low), jnp.where(outside, high, mid)

        _, alpha_target = jax.lax.fori_loop(
            0, 32, bisect, (jnp.zeros_like(alpha), jnp.full_like(alpha, 2))
        )
        # At alpha=0, zero amplitudes contribute to Z0 but not positive moments.
        distance = logsumexp(logw_adapt) + logsumexp(logw_adapt + 4 * logabs) - 2 * logz2
        alpha_target = jnp.where(distance <= radius, 0, alpha_target)
        alpha_new = jnp.where(alpha_target >= alpha, alpha_target, 0.5 * (alpha + alpha_target))
        # A draw with zero sampled norm carries no tempering information.
        return logr, jnp.where(logz2 == -jnp.inf, alpha, alpha_new)
