# Optimizer

Combine a transformation from `fvmc.optimizer` with an Optax learning rate
or optimizer. The optional `dtype` sets the precision of the update.

```python
import optax
from fvmc.optimizer import minsr

optimizer = optax.chain(minsr(), optax.scale_by_learning_rate(0.03))
```

::: fvmc.optimizer.grad.grad

```python
import optax
from fvmc.optimizer import grad

optimizer = optax.chain(grad(), optax.adam(1e-3))
```

::: fvmc.optimizer.sr.sr

::: fvmc.optimizer.minsr.minsr

For the same regularization, `minsr(mu=0, nu=0)` and `sr()` target the
same direction. MinSR stores a dense Gram matrix with one row per sample
for real models and two for complex models.
