# Hilbert

Sectors in `fvmc.hilbert` define the allowed [configurations](../development/conventions.md#configurations).
Use `reference()` to initialize a state, `random()` to draw configurations
and `enumerate()` to construct the full basis.

::: fvmc.hilbert.SpinSector

::: fvmc.hilbert.BosonSector

::: fvmc.hilbert.QuditSector
    options:
      members: [reference, random, enumerate, excite, propose]

`SpinSector` and `BosonSector` share these operations. For bosons,
`propose` transfers one particle at fixed number, or creates or removes
one when the number can fluctuate.

```python
from fvmc.hilbert import SpinSector

sector = SpinSector(4, total=0)
basis = sector.enumerate()  # Six configurations with two spins up.
```

::: fvmc.hilbert.FermionSector
    options:
      members: [pyscf, reference, random, enumerate, occ, vir, excite, propose]
