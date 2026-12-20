# Lattice

Use the site count and bonds of a graph from `fvmc.lattice` to construct
a sector and its Hamiltonian.

```python
from fvmc.hilbert import SpinSector
from fvmc.lattice import grid
from fvmc.operator import SpinHamiltonian

graph = grid((8, 4), pbc=(False, True))
sector = SpinSector(graph.n_sites, total=0)
ham = SpinHamiltonian(sector, graph.bond, j=1.0)
```

Here the first axis is open and the second is periodic. A single Boolean
applies to all axes. Each builder counts unit cells along each axis and
keeps each undirected bond once, even when periodic images coincide.

::: fvmc.lattice.Graph

::: fvmc.lattice.grid

::: fvmc.lattice.triangular

::: fvmc.lattice.honeycomb

::: fvmc.lattice.kagome
