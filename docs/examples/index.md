---
hide: [toc]
---

# Examples

After [installation](../install.md), run a script from `examples/` or copy it
into a notebook at the repository root.

1. [Exact summation](exact-summation.md) — Compare two wave functions on an Ising ring.
2. [Heisenberg model](heisenberg-model.md) — Sample a spin lattice at fixed magnetization.
3. [Fermi–Hubbard model](fermi-hubbard-model.md) — Build a correlated state from a Slater determinant.
4. [Water](water.md) — Use molecular integrals to guide sampling.
5. [Iron–sulfur cluster](iron-sulfur-cluster.md) — Resolve the spin ladder of Fe<sub>2</sub>S<sub>2</sub>.

## Computational settings

| Setting | Value |
|:--|:--|
| Monte Carlo sampling | 4,096 chains · one sample per chain per update |
| Monte Carlo steps | 128 initial thermalization steps · 16 discarded steps per update |
| Optimization | MinSR · 1,000 updates · learning rate 0.03 |
| Fermionic wave function | Backflow · one hidden layer of 256 units · SiLU |
| Random seed | 0 |
| Dtype | FP64, Model FP32 |
| GPU | NVIDIA GeForce RTX 5070 · 12 GB |
| Backend | JAX 0.11.1 · CUDA |

The RTX 5070’s memory and FP64 throughput limited these runs. Larger
systems and sample counts on this GPU remain untested. High-performance
GPUs can support larger batches, more expressive models and longer runs.
