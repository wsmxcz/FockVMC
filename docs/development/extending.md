# Extending FockVMC

Use four spin-½ sites in a transverse field, $H=-\sum_i \sigma_i^x$.
The snippets run in order. They illustrate three independent extension
points. The model defines amplitudes, the Hamiltonian defines spin flips
and the sampler determines which configurations enter the estimate.

## Wave function

Implement `Model.__call__` to return one [log amplitude](conventions.md#log-amplitudes)
per configuration. For a product state with a real bias at each site,

$$
\log\psi_\theta(x)=\sum_i\theta_i(2x_i-1).
$$

```python
import jax
import jax.numpy as jnp
from flax import linen as nn

from fvmc import VState
from fvmc.hilbert import SpinSector
from fvmc.model import Model


class ProductState(Model):
    @nn.compact
    def __call__(self, x):
        bias = self.param("bias", nn.initializers.constant(0.2), (x.shape[1],))
        return ((2 * x - 1) @ bias).astype(jnp.result_type(complex))


sector = SpinSector(4)
init_key, sample_key = jax.random.split(jax.random.key(0))
state = VState.init(ProductState(), sector.reference(), key=init_key)
```

The bias has one entry per site. For a batch of shape `(B, 4)`, the
matrix–vector product returns `(B,)`. The cast preserves the complex
log-amplitude format even though this state has zero phase. The default
real model dtype gives one tangent coordinate per sample.

## Operator

Each term flips one spin with coefficient $-1$. The diagonal vanishes.
For four sites, the [connection arrays](conventions.md#operator-actions)
have $K=4$ connections and $R=1$ replacement per connection.

```python
from dataclasses import dataclass

from fvmc.operator import Hamiltonian


@jax.tree_util.register_dataclass
@dataclass(frozen=True, eq=False)
class TransverseField(Hamiltonian):
    sector: SpinSector

    def diag(self, x):
        return jnp.zeros(len(x))

    def conns(self, x):
        sites = jnp.arange(self.sector.n_sites, dtype=jnp.int32)
        pos = jnp.broadcast_to(sites, x.shape)
        return pos[..., None], (1 - x)[..., None], -jnp.ones(x.shape)


ham = TransverseField(sector)
```

JAX treats the registered dataclass as a PyTree. The inherited `contract`
method evaluates the wave function on the connected configurations.

To inspect one connection, start from the all-down configuration and
apply the second term.

```python
x = jnp.zeros((1, 4), dtype=jnp.int32)
pos, val, coeff = ham.conns(x)
y, sign = sector.excite(x, pos[:, 1], val[:, 1])
print(y, coeff[:, 1] * sign)
```

The result is `[[0, 1, 0, 0]]` with matrix element $-1$. The spin
sector contributes unit sign. For fermions the same call also handles
the sign from reordering occupied modes.

## Sampler

Draw configurations uniformly and set `logr` to zero. The estimator then
assigns weights proportional to $|\psi_\theta(x)|^2$. Each independent
draw counts as one accepted sample in its own chain.

```python
from fvmc import Batch
from fvmc.sampler import Sampler
from fvmc.utils import stats


@dataclass
class UniformSampler(Sampler):
    sector: SpinSector
    key: jax.Array
    n_samples: int

    checkpoint_fields = ("key",)

    def measure(self, state, ops, *, batch=Batch(), optimize=False):
        self.key, key = jax.random.split(self.key)
        n = self.n_samples
        x = self.sector.random(n, key=key)
        logpsi, n_forward = state.evaluate(x, size=batch.forward)
        actions = {}
        for name, op in ops.items():
            action, _, count = op.contract(state, x, logpsi, batch=batch)
            actions[name] = action
            n_forward += count

        sampling = dict(
            n_chains=n, n_draws=1, n_samples=n, n_accept=n,
            n_forward=n_forward,
        )
        record, sqrtw, residual = stats.statistics(
            logpsi, jnp.zeros_like(logpsi.real), actions, sampling,
            n_coords=state.model.n_coords if optimize else 0,
        )
        return record, x, sqrtw, residual, None
```

The [measurement](conventions.md#measurement-weights) uses the same `x` and
`logpsi` for every observable. `contract` returns the scaled action,
proposal moments and a forward count. Uniform sampling needs no proposal
moments. The count includes evaluations on connected configurations.

Only `key` changes between measurements, so it is the only field the
sampler saves at each checkpoint.

## One update

Pass the three components to [VMC.init](../api/index.md#fvmc.VMC.init).
MinSR uses the default `Model.linearize` to differentiate the product state.

```python
import optax

from fvmc import VMC
from fvmc.optimizer import minsr

sampler = UniformSampler(sector, sample_key, n_samples=128)
optimizer = minsr(optax.sgd(0.03))
vmc = VMC.init(state, ham, sampler, optimizer)
record = vmc.step()
energy = record["obs"]["energy"]
print(energy["mean"], energy["mcse"])
```

The record reports the energy and Monte Carlo standard error **before**
the update. For a uniform bias $b$, flipping one spin changes the amplitude
by a factor $e^{-2b s_i}$, where $s_i=2x_i-1$. Averaging the four terms
gives

$$
E(b)=-\frac{4}{\cosh(2b)}.
$$

At the initial bias $b=0.2$, compare the sampled mean with $-3.700$ on
the scale of `mcse`. The minimum $E=-4$ occurs at $b=0$, where all spin
configurations have equal amplitude.
