# Exact summation

Compare a Jastrow state and a restricted Boltzmann machine (RBM) on a
ten-site Ising ring at the critical transverse field.

\[
H=-\sum_i \left(\sigma_i^z\sigma_{i+1}^z+\sigma_i^x\right).
\]

## Calculation

The field flips individual spins, so leave the magnetization unrestricted.
`SpinHamiltonian` uses \(S^a=\sigma^a/2\), giving coefficients of −4 for the
bond and −2 for the field. Pass the complete basis to `ExactSampler` to
evaluate the variational energy without sampling noise.

```python title="examples/exact.py"
--8<-- "exact.py"
```

For the RBM calculation, replace the model and output path.

```python
from fvmc.model import RBM

model = RBM(alpha=2, dtype=jnp.float32)
path = "runs/exact/rbm"
```

## Results

<figure class="benchmark">
  <figcaption><span>Jastrow</span><span>RBM</span></figcaption>
  <img src="../assets/figures/exact.svg" alt="The RBM energy approaches the exact ground state more closely.">
  <img src="../assets/figures/exact-variance.svg" alt="The Jastrow variance levels off while the RBM variance continues to fall.">
</figure>

The Jastrow energy levels off with a finite variance. The RBM can
represent correlations beyond pairs. Its energy continues to approach
the exact ground-state energy as the variance falls.
