---
hide: [navigation]
---

# Roadmap

These notes reflect the maintainer’s perspective on the most promising
directions for variational Monte Carlo in discrete Fock spaces.

## Variational ansätze and symmetry

How much of the structure of a many-body state should be built into
the ansatz, and how much should emerge through optimization? This
question cuts across conventional wave functions, tensor networks and
neural quantum states.

[![Physical structure, algebraic representation and parameterization jointly shape the expressivity, computational cost and optimization of a variational ansatz.](assets/figures/variational-ansatz.svg)](assets/figures/variational-ansatz.svg)

Sharing parameters across symmetry-related degrees of freedom can make
a representation more compact. Projection offers a complementary way to enforce a quantum
number when incorporating it directly would restrict the choice of
ansatz. With these constraints in place, a central question for neural
wave functions is which correlations require a more expressive network
and which can already be captured by the underlying algebraic form.

## Sampling and estimation

In molecular systems, a small fraction of determinants can carry most
of the probability. A sampler must explore these regions efficiently,
yet determinants outside them can still contribute appreciably to the
energy gradient. This is one reason a well-converged energy estimate
can coexist with a noisy optimization step.

A central idea in FockVMC is that the distribution used to explore
configuration space can differ from the one used to estimate physical
quantities. The Hamiltonian provides a natural guide to both through
the couplings between determinants.

The next question is how to use this freedom throughout optimization.
As the wave function approaches an eigenstate, the gradient becomes
small. Resolving its direction reliably with a limited number of samples
may then determine the accuracy ultimately attainable.

## Molecular electronic structure

Neural backflow may offer a substantial advantage in parameter efficiency
over matrix product states for strongly correlated electrons in compact
active spaces. Whether this translates into a lower cost at comparable
accuracy depends on how much sampling and optimization the wave function
requires.

Adding high-energy virtual orbitals changes that balance. The number
of possible excitations grows rapidly, even when most of the additional
orbitals remain nearly empty. Their collective contribution to the
correlation energy can be significant, but resolving it through sampling
alone can be inefficient.

A promising direction is to exploit the structure of the electronic
Hamiltonian to concentrate computational effort on the couplings that
matter most, while retaining the collective effect of weaker terms
with controlled statistical uncertainty.

## Beyond the ground state

Excited states, density matrices and real-time evolution are natural
extensions of the present ground-state framework.

Variational methods for imaginary-time and real-time evolution share a
geometric principle. Both project the change in the quantum state onto
the directions accessible to the ansatz. This provides a starting point for a unified
treatment of ground-state optimization and dynamics. Extending the same
picture to several orthogonal states or to mixed states would bring
excitation spectra and dissipative dynamics within reach.

## Performance and parallelism

There is considerable scope for larger active-space calculations on
a single GPU. A key opportunity is to reduce the memory and computation
spent evaluating closely related determinants, which account for much
of the cost of applying a molecular Hamiltonian.

Across multiple GPUs, independent sampling and Hamiltonian evaluation
offer a high degree of parallelism. Optimization presents a different
challenge because the update depends on information from all samples.
The benefit of adding devices will depend on how efficiently that
information can be combined as the sample size grows.

## Collaboration

Zheng Che develops and maintains FockVMC independently. Time and computing
resources are limited, and progress can be slow. Questions, discussions
and research collaborations are welcome via
[GitHub Issues](https://github.com/wsmxcz/FockVMC/issues) or
[wsmxcz@gmail.com](mailto:wsmxcz@gmail.com).
