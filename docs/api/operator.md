# Operator

Pass a Hamiltonian from `fvmc.operator` to [VMC.init](index.md#fvmc.VMC.init).
Use `ops` for additional observables in the same sector.

::: fvmc.operator.SpinHamiltonian

::: fvmc.operator.Hubbard

::: fvmc.operator.BoseHubbard

::: fvmc.operator.Coulomb
    options:
      members: [pyscf, excitations]

```python
from fvmc.operator import Coulomb, S2

ham = Coulomb.pyscf("examples/fe2s2.FCIDUMP")
ops = {"spin_squared": S2(ham.sector)}
```

::: fvmc.operator.S2
    options:
      separate_signature: false
      show_signature: false

::: fvmc.operator.LocalOperator

::: fvmc.operator.FermionHamiltonian

::: fvmc.operator.Operator
    options:
      separate_signature: false

### ::: fvmc.operator.Operator.diag

### ::: fvmc.operator.Operator.conns

### ::: fvmc.operator.Operator.elements

### ::: fvmc.operator.Operator.matrix

### ::: fvmc.operator.Operator.contract

::: fvmc.operator.Hamiltonian
    options:
      separate_signature: false

### ::: fvmc.operator.Hamiltonian.propose
