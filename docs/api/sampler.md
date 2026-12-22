# Sampler

`fvmc.sampler` provides exact summation and Markov chain sampling.
Each Monte Carlo measurement collects `n_chains * n_draws` samples.
Set `alpha` in [0, 2] for a fixed exponent or use `None` to start at 2 and
adapt during optimization. The default exponent is 2.
Adaptive tempering uses $w_i^2 |E_L(x_i)-\widehat E|^2$ to minimize a bound
on the energy estimator's variance under an independent-draw approximation.
`expect` leaves the exponent fixed.

::: fvmc.sampler.ExactSampler

```python
from fvmc.sampler import ExactSampler

sampler = ExactSampler(sector.enumerate())
```

::: fvmc.sampler.MCSampler
    options:
      separate_signature: false
      show_signature: false

### ::: fvmc.sampler.MCSampler.init

```python
from fvmc.sampler import MCSampler

sampler = MCSampler.init(sector, state, key=key, n_chains=4096)
```

Pass a Hamiltonian to propose moves with probability proportional to the
absolute coupling. Each draw measures the source before the transition
or, with probability `beta` (default 0.5), the proposed endpoint. This
choice is independent of acceptance. Setting `beta=0` keeps the degree
factor in the sampling density. At `beta=1`, every configuration with
nonzero Born weight must be reachable as a proposed endpoint.

```python
sampler = MCSampler.init(ham, state, key=key, alpha=None, beta=0.5, discard_steps=16)
```

See [Water](../examples/water.md) for a comparison with local proposals.

::: fvmc.sampler.Sampler
    options:
      separate_signature: false

### ::: fvmc.sampler.Sampler.measure
