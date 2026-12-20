---
hide: [toc]
---

# Exact summation

Compare a Jastrow state and a restricted Boltzmann machine (RBM) on a
ten-site Ising ring at the critical transverse field.

$$
H=-\sum_i \left(\sigma_i^z\sigma_{i+1}^z+\sigma_i^x\right).
$$

## Calculation

The transverse field flips individual spins, so use an unrestricted spin
sector. Since `SpinHamiltonian` uses $S^a=\sigma^a/2$, the bond and field
coefficients are $-4$ and $-2$. `ExactSampler` sums over the full basis.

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

The Jastrow energy plateaus at a finite variance. The RBM energy
continues to approach the exact ground-state energy as its variance falls.
