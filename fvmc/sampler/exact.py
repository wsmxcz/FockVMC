from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np
from scipy.sparse import csr_matrix

from ..operator.base import Operator
from ..utils import stats
from ..utils.batch import Batch
from ..vstate import VState
from .base import Sampler


@dataclass(slots=True, eq=False)
class ExactSampler(Sampler):
    """Sum over a fixed canonical basis and cache projected matrices on the host."""

    checkpoint_fields = ("x",)

    x: jax.Array | np.ndarray
    matrices: dict[Operator, csr_matrix] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        self.x = jnp.asarray(self.x, dtype=jnp.int32)

    def measure(
        self,
        state: VState,
        ops: Mapping[str, Operator],
        *,
        batch: Batch = Batch(),
        optimize: bool = False,
    ) -> tuple:
        """Apply each distinct projected matrix once on the fixed basis."""
        logpsi, n_forward = state.evaluate(self.x, size=batch.forward)
        logpsi, n_forward = jax.device_get((logpsi, n_forward))
        logscale = logpsi.real.max()
        if not np.isfinite(logscale):
            raise ValueError("wavefunction must have finite positive norm")
        if state.model.n_coords == 1:
            psi = np.exp(logpsi.real - logscale) * np.cos(logpsi.imag)
        else:
            psi = np.exp(logpsi - logscale)
        actions = {}
        for op in dict.fromkeys(ops.values()):
            if op not in self.matrices:
                self.matrices[op] = op.matrix(self.x, conns=batch.conns)
            actions[op] = (self.matrices[op] @ psi)[:, None], logscale
        sampling = {"n_chains": 0, "n_samples": len(self.x), "n_forward": n_forward}
        record, sqrtw, residual = stats.statistics(
            logpsi,
            np.zeros_like(logpsi.real),
            {name: actions[op] for name, op in ops.items()},
            sampling,
            n_coords=state.model.n_coords if optimize else 0,
        )
        return record, self.x, sqrtw, residual, None
