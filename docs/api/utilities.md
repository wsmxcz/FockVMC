# Utilities

## Run history

Read the history saved by [VMC.run](index.md#fvmc.VMC.run) and select an observable by name.

```python
from fvmc.utils import Logger

log = Logger("run/history.jsonl")
history = log.read()
energy = history["obs"]["energy"]["mean"]
figure = log.plot("energy")
```

### ::: fvmc.utils.Logger
    options:
      members: [write, read, plot]

## Reference orbitals

Use the same occupied orbitals to initialize the determinant and draw
starting configurations for the chains, as in the
[iron–sulfur calculation](../examples/iron-sulfur-cluster.md).

```python
from fvmc.utils.slater import slater_sample, suhf

ca, cb = suhf(ham, ca0, cb0, spin=0)
x = slater_sample(ham.sector, ca, cb, 4096, key=key, spin=0)
```

### ::: fvmc.utils.slater.suhf

### ::: fvmc.utils.slater.slater_sample

## Fermionic observables

Pass configurations `x`, normalized weights `w` and, where needed, log
amplitudes `logpsi` to `fvmc.utils.observable` in matching row order.

### ::: fvmc.utils.observable.density_moments

### ::: fvmc.utils.observable.spin_correlation

### ::: fvmc.utils.observable.rdm1

### ::: fvmc.utils.observable.rdm2
