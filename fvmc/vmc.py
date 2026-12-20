from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Self

import jax
import jax.numpy as jnp
import optax

from .operator.base import Hamiltonian, Operator
from .sampler import Sampler
from .utils import Logger, checkpoint, stats
from .utils.batch import Batch
from .vstate import VState


def expect(
    state: VState,
    sampler: Sampler,
    ops: Mapping[str, Operator],
    *,
    batch: Batch = Batch(),
    step: int = 0,
) -> dict[str, Any]:
    """Measure `ops` at fixed parameters. A Markov sampler advances its chains.

    Each name in `ops` maps to an entry in `record["obs"]` with the mean
    (`mean`), variance (`var`) and their Monte Carlo standard errors
    (`mcse`, `var_mcse`). The record also contains the supplied `step` label,
    elapsed seconds (`time_step`) and sampling diagnostics (`sampling`).
    """
    start = perf_counter()
    _, *data = sampler.measure(state, ops, batch=batch)
    record, _, _ = stats.statistics(*data)
    return {"step": step, "time_step": perf_counter() - start, **record}


@dataclass(slots=True)
class VMC:
    """Optimize a variational state and retain the sampler and optimizer state between steps."""

    state: VState
    sampler: Sampler
    ops: Mapping[str, Operator]
    optimizer: optax.GradientTransformationExtraArgs
    opt_state: Any
    batch: Batch = Batch()
    n_steps: int = 0

    @classmethod
    def init(
        cls,
        state: VState,
        ham: Hamiltonian,
        sampler: Sampler,
        optimizer: optax.GradientTransformationExtraArgs,
        *,
        ops: Mapping[str, Operator] | None = None,
        batch: Batch = Batch(),
    ) -> Self:
        """Start at step zero with the supplied state, sampler and Optax transformation.

        The Hamiltonian `ham` is measured as `energy`. Use `ops` to include
        additional observables by name. Each update replaces `state.params`.
        """
        if ops and "energy" in ops:
            raise ValueError("'energy' is reserved for the training Hamiltonian")
        return cls(
            state,
            sampler,
            {"energy": ham, **(ops or {})},
            optimizer,
            optimizer.init(state.params),
            batch,
        )

    @staticmethod
    @jax.jit(static_argnames=("optimizer", "backward"))
    def update(
        state: VState,
        opt_state: Any,
        x: jax.Array,
        sqrtw: jax.Array,
        residual: jax.Array,
        optimizer: optax.GradientTransformationExtraArgs,
        backward: int | None,
    ) -> tuple[Any, Any]:
        """Apply one Optax transformation with the current parameters."""
        # Log derivatives are undefined at nodes, even when multiplied by zero.
        x = jnp.where(sqrtw[:, None] > 0, x, x[jnp.argmax(sqrtw)])
        updates, opt_state = optimizer.update(
            residual,
            opt_state,
            state.params,
            model=state.model,
            x=x,
            sqrtw=sqrtw,
            backward=backward,
        )
        return optax.apply_updates(state.params, updates), opt_state

    def step(self) -> dict[str, Any]:
        """Measure the current state, update the parameters and increment `n_steps`.

        The returned record has the same fields as `expect`. Its zero-based
        `step` identifies the parameters used for measurement, before the update.
        """
        start = perf_counter()
        state = self.state
        x, *data = self.sampler.measure(state, self.ops, batch=self.batch)
        record, sqrtw, residual = stats.statistics(*data, n_coords=state.model.n_coords)
        del data
        state.params, self.opt_state = self.update(
            state, self.opt_state, x, sqrtw, residual, self.optimizer, self.batch.backward
        )

        jax.block_until_ready((state.params, self.opt_state))
        step = self.n_steps
        self.n_steps += 1
        return {"step": step, "time_step": perf_counter() - start, **record}

    def run(
        self,
        n_steps: int,
        *,
        path: str | Path | None = None,
        every: int = 100,
    ) -> None:
        """Perform `n_steps` additional updates.

        With a run directory `path`, write each record to `history.jsonl` and
        save checkpoints at the interval specified by `every`. The run also
        saves its initial state and the state after the final update.
        """
        if n_steps < 0:
            raise ValueError("n_steps must be nonnegative")
        if path is not None:
            if every <= 0:
                raise ValueError("every must be positive")
            path = Path(path)
            latest = max((int(p.stem) for p in (path / "checkpoints").glob("*.pkl")), default=None)
            if latest is None:
                checkpoint.save(path, self)
            elif self.n_steps < latest:
                raise ValueError("use a new directory for an earlier checkpoint")
            log = Logger(path / "history.jsonl", resume=self.n_steps)

        for i in range(n_steps):
            record = self.step()
            if path is not None:
                log.write(record)
                if self.n_steps % every == 0 or i + 1 == n_steps:
                    checkpoint.save(path, self)
