# Sampler

`fvmc.sampler` provides exact summation and two Monte Carlo samplers.
Each Monte Carlo measurement collects `n_chains * n_draws` samples.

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

::: fvmc.sampler.HamSampler
    options:
      separate_signature: false
      show_signature: false

### ::: fvmc.sampler.HamSampler.init

```python
from fvmc.sampler import HamSampler

sampler = HamSampler.init(ham, state, key=key, n_chains=4096)
```

See [Water](../examples/water.md) for a comparison with local proposals.

::: fvmc.sampler.Sampler
    options:
      separate_signature: false

### ::: fvmc.sampler.Sampler.measure
