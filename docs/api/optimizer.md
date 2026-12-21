# Optimizer

Pass an Optax transformation to the variational optimizer.
The optional `dtype` sets the precision of the update.

```python
import optax
from fvmc.optimizer import minsr

optimizer = minsr(optax.sgd(0.03))
```

::: fvmc.optimizer.grad.grad

```python
import optax
from fvmc.optimizer import grad

optimizer = grad(optax.adam(1e-3))
```

::: fvmc.optimizer.sr.sr

::: fvmc.optimizer.minsr.minsr

For the same regularization, `minsr(tx, mu=0, nu=0)` and `sr(tx)` target the
same direction. MinSR stores a dense Gram matrix with one row per sample
for real models and two for complex models.
