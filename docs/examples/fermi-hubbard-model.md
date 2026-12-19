# Fermi–Hubbard model

Place fourteen electrons on a periodic \(4 \times 4\) lattice. Hopping favors
delocalization, while the repulsion \(U\) penalizes double occupancy.

\[
H=-t\sum_{\langle ij\rangle,\sigma}
(c^\dagger_{i\sigma}c_{j\sigma}+\mathrm{h.c.})
+U\sum_i n_{i\uparrow}n_{i\downarrow}.
\]

## Calculation

The two spin blocks each contain seven electrons. Prepare their occupied
orbitals in opposite staggered fields, then use the same orbitals to
initialize the chains and the singlet Backflow state. The fields enter
only the reference determinant. During optimization, Backflow adjusts
the orbitals as a function of the sampled occupations.

```python title="examples/fermi_hubbard.py"
--8<-- "fermi_hubbard.py"
```

Set `t, u = 1.0, 8.0` to double the repulsion at fixed filling.
The output path follows `u` automatically.

## Results

<figure class="benchmark">
  <figcaption><span><var>U</var>/<var>t</var> = 4</span><span><var>U</var>/<var>t</var> = 8</span></figcaption>
  <img src="../assets/figures/fermi_hubbard.svg" alt="Energy error falls at both couplings.">
  <img src="../assets/figures/fermi_hubbard-variance.svg" alt="Variance remains higher at stronger repulsion.">
</figure>

At both couplings the energy drops rapidly at first. At \(U/t=8\),
the variance remains higher and the energy settles farther above the
[exact two-hole ground state](https://arxiv.org/pdf/cond-mat/9811298#page=15)
than at \(U/t=4\).
