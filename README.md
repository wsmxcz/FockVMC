# FockVMC

FockVMC is a compact JAX library for variational Monte Carlo in discrete
Fock spaces, with applications to quantum spin systems, interacting fermions,
and molecular electronic structure.

[Documentation](https://wsmxcz.github.io/FockVMC/)

## Features

- JAX kernels for CPU and GPU execution
- Neural quantum states and symmetry projection
- Importance sampling with Hamiltonian structure
- Stochastic reconfiguration and MinSR
- Efficient quantum chemistry support

## Installation

Requires Python 3.12 or later. From the repository root, run

```bash
python -m pip install .
```

## Examples

See [examples](examples/) for lattice and molecular calculations.

## Related Papers

The following publications correspond to earlier releases of FockVMC. The original implementations remain available in their respective releases.

### v1.0.0 — Deterministic framework

```bibtex
@article{che2026detnqs,
  author  = {Che, Zheng},
  title   = {A Deterministic Framework for Neural Network Quantum States in Quantum Chemistry},
  journal = {Journal of Chemical Theory and Computation},
  year    = {2026},
  doi     = {10.1021/acs.jctc.6c00445}
}
```

### v2.0.0 — Importance-reweighted VMC

```bibtex
@misc{che2026importance,
  author        = {Che, Zheng},
  title         = {Importance-Reweighted Fock-Space Variational Monte Carlo},
  year          = {2026},
  eprint        = {2608.22925v2},
  archivePrefix = {arXiv},
  doi           = {10.48550/arXiv.2608.22925v2}
}
```

Starting with v3.0.0, FockVMC focuses exclusively on Fock-space variational Monte Carlo. The deterministic framework has been discontinued.

## License

MIT License. See [LICENSE](LICENSE).
