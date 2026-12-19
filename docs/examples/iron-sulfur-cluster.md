# Fe<sub>2</sub>S<sub>2</sub> spin ladder

Resolve the energies of six spin multiplets in an active space of
30 electrons and 20 orbitals. Equal spin populations fix \(M_S=0\).
Projection selects the total spin \(S\) without changing the integrals
or the particle counts.

## Calculation

Start from opposite local moments on the two iron centers. Use the same
`spin` for the projected Hartree–Fock reference, the initial samples and
the Backflow wave function. With `use_holes=True`, the determinants
describe ten holes in forty spin orbitals.

```python title="examples/fe2s2.py"
--8<-- "fe2s2.py"
```

The bundled `fe2s2.FCIDUMP` contains the [active-space integrals](https://github.com/zhendongli2008/Active-space-model-for-Iron-Sulfur-Clusters/tree/9a08b9de0af9a28b70fffaf9c88318a28ef256b8/Fe2S2_and_Fe4S4/Fe2S2).
In a notebook, start from the repository root. The Coulomb operator
uses `eps` to control semi-stochastic contraction. Weak couplings are
sampled during the Hamiltonian action.

## Results

Run the script for `spin` from 0 to 5 and compare each sector with
the corresponding [GPU-FCI energy](https://doi.org/10.1021/acs.jctc.6c00948)
(Gao et al., 2026, Table 7).

<figure class="benchmark">
  <figcaption><span><var>S</var> = 0</span><span><var>S</var> = 1</span><span><var>S</var> = 2</span></figcaption>
  <img src="../assets/figures/ladder0.svg" alt="Energy relative to GPU-FCI for spins 0 through 2.">
  <img src="../assets/figures/ladder0-variance.svg" alt="Energy variance estimates for spins 0 through 2.">
</figure>

<figure class="benchmark">
  <figcaption><span><var>S</var> = 3</span><span><var>S</var> = 4</span><span><var>S</var> = 5</span></figcaption>
  <img src="../assets/figures/ladder3.svg" alt="Energy relative to GPU-FCI for spins 3 through 5.">
  <img src="../assets/figures/ladder3-variance.svg" alt="Energy variance estimates for spins 3 through 5.">
</figure>

## Spin gaps

Hold the optimized parameters fixed and estimate each energy over
128 batches. Subtract the singlet energy of each method to obtain
\(\Delta E_S=E_S-E_0\).

<figure class="benchmark">
  <figcaption><span>FockVMC</span><span class="reference">GPU-FCI</span></figcaption>
  <img src="../assets/figures/fe2s2.svg" alt="Both spin ladders rise with S. The largest gap difference occurs at S = 5.">
  <img src="../assets/figures/fe2s2-error.svg" alt="The error is about 2 mHa for S = 0 through 4 and smaller for S = 5.">
</figure>

The energy errors largely cancel in the gaps through \(S=4\).
At \(S=5\), the energy is closer to FCI than the singlet energy is,
so FockVMC underestimates the gap.
