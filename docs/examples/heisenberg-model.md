---
hide: [toc]
---

# Heisenberg model

Compare $J_2/J_1=0$ and $1/2$ on a periodic $4 \times 4$ square lattice.
Diagonal exchange frustrates the nearest-neighbor Néel order.

$$
H=J_1\sum_{\langle ij\rangle}\mathbf S_i\cdot\mathbf S_j
 +J_2\sum_{\langle\!\langle ij\rangle\!\rangle}\mathbf S_i\cdot\mathbf S_j .
$$

## Calculation

`MCSampler` transfers spin between sites at fixed $S^z_{\mathrm{tot}}=0$.
Initialize the RBM with the Marshall sign on one sublattice. Its complex
parameters (`complex64`) allow the phase to evolve during optimization.

```python title="examples/heisenberg.py"
--8<-- "heisenberg.py"
```

For the unfrustrated lattice, set `j1, j2 = 1.0, 0.0`.

## Results

<figure class="benchmark">
  <figcaption><span><var>J</var><sub>2</sub>/<var>J</var><sub>1</sub> = 0</span><span><var>J</var><sub>2</sub>/<var>J</var><sub>1</sub> = 0.5</span></figcaption>
  <img src="../assets/figures/heisenberg.svg" alt="Frustration increases the remaining energy error.">
  <img src="../assets/figures/heisenberg-variance.svg" alt="The frustrated run retains a higher energy variance.">
</figure>

With diagonal exchange, the Marshall sign is no longer guaranteed to
be exact. The optimized RBM has a larger energy error and a higher
variance in the frustrated case.
