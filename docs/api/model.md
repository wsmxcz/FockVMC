# Model

Models in `fvmc.model` return complex log amplitudes. A real `dtype` allows
signed amplitudes. A complex `dtype` also allows a continuously varying phase.

::: fvmc.model.Jastrow
    options:
      separate_signature: false

```python
from fvmc.model import Jastrow

model = Jastrow()
```

::: fvmc.model.RBM
    options:
      separate_signature: false

```python
import jax.numpy as jnp
from fvmc.model import RBM

model = RBM(alpha=2, dtype=jnp.complex64)
```

::: fvmc.model.Slater
    options:
      separate_signature: false

```python
from fvmc import VState
from fvmc.model import Slater

model = Slater(sector, spin=0)
state = VState.init(model, x, key=key, reference=(ca, cb))
```

For both Slater and Backflow, `reference` contains one matrix per component
with occupied orbitals in columns.

::: fvmc.model.Backflow
    options:
      separate_signature: false

```python
import jax
import jax.numpy as jnp
from fvmc.model import Backflow

model = Backflow(
    sector, width=(256,), activation=jax.nn.silu, dtype=jnp.float32
)
```

::: fvmc.model.Projected
    options:
      separate_signature: false

```python
from fvmc.hilbert import SpinSector
from fvmc.model import Projected, RBM, Symmetry

sector = SpinSector(8, total=0)
translation = Symmetry.lattice((8,), momentum=(0,))
model = Projected(RBM(), sector, symmetry=(translation,))
```

::: fvmc.model.Symmetry
    options:
      members: [lattice, spin]

::: fvmc.model.Model
    options:
      separate_signature: false

See [Extending FockVMC](../development/extending.md) for a minimal
implementation using the default differentiation rules.

### ::: fvmc.model.Model.linearize
