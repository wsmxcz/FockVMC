# Water in 6-31G

The Hartree–Fock determinant dominates the ground state of H<sub>2</sub>O.
To recover the correlation energy, the chains must also visit excited
determinants. How does the choice of proposal affect this search?

## Calculation

Use the restricted Hartree–Fock solution from PySCF to build the Coulomb
Hamiltonian and initialize the Backflow orbitals. Restrict both samplers
to the same \(A_1\) sector of \(C_{2\mathrm{v}}\). The energy includes nuclear repulsion.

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
  <img src="../assets/figures/h2o.svg" alt="The MCSampler energy error spikes near update 250.">
  <img src="../assets/figures/h2o-acceptance.svg" alt="HamSampler accepts more moves throughout optimization.">
</figure>

With `MCSampler`, the chains initially accept very few moves. Around
update 250, the energy error spikes and stays high even as acceptance
rises. With `HamSampler`, the chains move more often from the outset
and the energy approaches the full CI reference.
