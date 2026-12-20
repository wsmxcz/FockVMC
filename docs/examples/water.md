---
hide: [toc]
---

# Water in 6-31G

Compare local and Hamiltonian proposals starting from the same
Hartree–Fock determinant.

## Calculation

Build the Coulomb Hamiltonian and initialize the Backflow orbitals from
the restricted PySCF solution. Both runs use the $A_1$ sector of $C_{2v}$
and include nuclear repulsion in the energy.

```python title="examples/h2o.py"
--8<-- "h2o.py"
```

`HamSampler` uses the Hamiltonian matrix elements to favor strongly
coupled determinants. For uniform proposals among symmetry-allowed
single and double excitations, replace the sampler and output path.

```python
from fvmc.sampler import MCSampler

sampler = MCSampler.init(sector, state, key=chain_key, x=x, discard_steps=16)
path = "runs/h2o/mc"
```

## Results

<figure class="benchmark">
  <figcaption><span>MCSampler</span><span>HamSampler</span></figcaption>
  <img src="../assets/figures/h2o.svg" alt="The HamSampler energy approaches the full CI reference more closely.">
  <img src="../assets/figures/h2o-acceptance.svg" alt="HamSampler accepts more moves throughout optimization.">
</figure>

At the same update count, `HamSampler` has a higher acceptance rate
and recovers more of the correlation energy than `MCSampler`.
