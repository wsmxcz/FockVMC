# Core

Use `fvmc.expect` to measure a fixed state and `fvmc.VMC` to optimize it.

::: fvmc.VState
    options:
      show_signature: false
      separate_signature: false

### ::: fvmc.VState.init

`state(x)` returns one complex log amplitude per configuration.
`state.evaluate` also supports batching and counts evaluations including padding.

```python
from fvmc import VState

state = VState.init(model, sector.reference(), key=key)
logpsi, n_forward = state.evaluate(x, size=1024)
```

::: fvmc.expect

```python
from fvmc import expect

record = expect(state, sampler, {"energy": ham})
energy = record["obs"]["energy"]["mean"]
```

::: fvmc.VMC
    options:
      show_signature: false
      separate_signature: false

### ::: fvmc.VMC.init

### ::: fvmc.VMC.step

### ::: fvmc.VMC.run

```python
from fvmc import VMC, load

vmc = VMC.init(state, ham, sampler, optimizer)
vmc.run(100, path="run")

vmc = load("run")
vmc.run(50, path="run")
```

::: fvmc.Batch

::: fvmc.save

::: fvmc.load
