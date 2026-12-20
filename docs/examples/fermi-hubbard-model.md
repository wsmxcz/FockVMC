---
hide: [toc]
---

# Fermi–Hubbard model

Compare $U/t=4$ and $8$ for 14 electrons on a periodic $4 \times 4$ lattice.

$$
H=-t\sum_{\langle ij\rangle,\sigma}
(c^\dagger_{i\sigma}c_{j\sigma}+\mathrm{h.c.})
+U\sum_i n_{i\uparrow}n_{i\downarrow}.
$$

## Calculation

Use seven electrons per spin component. Opposite staggered fields define
the reference orbitals for the initial samples and the singlet Backflow
state. The Hamiltonian used for optimization contains no staggered field.

```python title="examples/fermi_hubbard.py"
--8<-- "fermi_hubbard.py"
```

For the stronger interaction, set `t, u = 1.0, 8.0`.

## Results

<figure class="benchmark">
  <figcaption><span><var>U</var>/<var>t</var> = 4</span><span><var>U</var>/<var>t</var> = 8</span></figcaption>
  <img src="../assets/figures/fermi_hubbard.svg" alt="Energy error falls at both couplings.">
  <img src="../assets/figures/fermi_hubbard-variance.svg" alt="Variance remains higher at stronger repulsion.">
</figure>

At $U/t=8$, the variance remains higher and the energy settles farther
above the
[exact two-hole ground state](https://arxiv.org/pdf/cond-mat/9811298#page=15)
than at $U/t=4$.
