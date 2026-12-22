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
sampler = MCSampler.init(sector, state, key=chain_key, x=x)
path = "runs/h2o/mc"
```

## Results

<figure class="benchmark">
  <figcaption><span>Local</span><span>Hamiltonian</span></figcaption>
  <img src="../assets/figures/h2o.svg" alt="The energy with Hamiltonian proposals approaches the full CI reference more closely.">
  <img src="../assets/figures/h2o-acceptance.svg" alt="The Hamiltonian proposal has a higher average acceptance rate.">
</figure>

Over the last 100 updates, the Hamiltonian sampler accepted 16.1% of moves
and the local sampler accepted 0.16%. Their mean energy errors relative
to full CI were 0.09 and 10.52 mHa, respectively. The Hamiltonian sampler
also adapts the sampling exponent, while the local sampler keeps it fixed.
