# Examples

After [installation](../install.md), run any script in `examples/` or copy it
into a notebook at the repository root.

1. [Exact summation](exact-summation.md) — Compare two wave functions on an Ising ring.
2. [Heisenberg model](heisenberg-model.md) — Sample a spin lattice at fixed magnetization.
3. [Fermi–Hubbard model](fermi-hubbard-model.md) — Build a correlated state from a Slater determinant.
4. [Water](water.md) — Use molecular integrals to guide sampling.
5. [Iron–sulfur cluster](iron-sulfur-cluster.md) — Resolve the spin ladder of Fe<sub>2</sub>S<sub>2</sub>.

## Computational settings

| Setting | Value |
|:--|:--|
| Exact summation | All 1,024 Ising configurations |
| Monte Carlo sampling | 4,096 chains · one sample per chain per update |
| Optimization | MinSR · 1,000 updates · learning rate 0.03 |
| Fermionic wave function | Backflow · one hidden layer of 256 units · SiLU |
| Random seed | 0 |
| Model dtype | `jnp.float32` · `jnp.complex64` for the Heisenberg RBM |
| GPU | NVIDIA GeForce RTX 5070 · 12 GB |
| Backend | JAX 0.11.1 · CUDA |

We kept the calculations small to fit the RTX 5070’s limited
double-precision throughput and 12 GB of memory. Larger systems and
sample counts may also be feasible on this GPU, but need further testing.

High-performance GPUs with more memory and higher FP64 throughput
can support larger systems, more samples per update, more expressive
ansätze and longer optimization runs. These changes can reduce sampling
noise, stabilize convergence and lower the variational energy.
