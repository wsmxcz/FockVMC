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

The Hamiltonian proposal uses the Hamiltonian matrix elements to favor strongly
coupled determinants. For uniform proposals among symmetry-allowed
single and double excitations, replace the sampler and output path.

```python
sampler = MCSampler.init(sector, state, key=chain_key, x=x, discard_steps=16)
path = "runs/h2o/mc"
```

## Results

The plots show a previous comparison of the two proposals.

<figure class="benchmark">
  <figcaption><span>Local</span><span>Hamiltonian</span></figcaption>
  <img src="../assets/figures/h2o.svg" alt="The energy with Hamiltonian proposals approaches the full CI reference more closely.">
  <img src="../assets/figures/h2o-acceptance.svg" alt="The Hamiltonian proposal accepts more moves throughout optimization.">
</figure>

At the same update count, the Hamiltonian proposal has a higher acceptance rate
and recovers more of the correlation energy than the local proposal.
