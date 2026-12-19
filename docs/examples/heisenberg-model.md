# Heisenberg model

Diagonal exchange frustrates Néel order on the square lattice. Compare
the nearest-neighbor antiferromagnet with the frustrated case
\(J_2/J_1=1/2\).

\[
H=J_1\sum_{\langle ij\rangle}\mathbf S_i\cdot\mathbf S_j
 +J_2\sum_{\langle\!\langle ij\rangle\!\rangle}\mathbf S_i\cdot\mathbf S_j .
\]

## Calculation

Work in the \(S^z_{\mathrm{tot}}=0\) sector of a periodic \(4 \times 4\) lattice.
`MCSampler` transfers spin between sites while preserving the total
magnetization. Initialize the complex RBM with the Marshall sign on one
sublattice and allow the phase to evolve during optimization.

```python title="examples/heisenberg.py"
--8<-- "heisenberg.py"
```

Set `j1, j2 = 1.0, 0.0` to remove the diagonal exchange. The two runs
share the same initial state.

## Results

<figure class="benchmark">
  <figcaption><span><var>J</var><sub>2</sub>/<var>J</var><sub>1</sub> = 0</span><span><var>J</var><sub>2</sub>/<var>J</var><sub>1</sub> = 0.5</span></figcaption>
  <img src="../assets/figures/heisenberg.svg" alt="Frustration increases the remaining energy error.">
  <img src="../assets/figures/heisenberg-variance.svg" alt="The frustrated run has a higher variance and a late spike.">
</figure>

With diagonal exchange, the Marshall sign is no longer guaranteed to
be exact. The optimized RBM has a larger energy error and a higher
variance in the frustrated case.
