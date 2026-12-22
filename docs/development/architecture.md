# Architecture

A [VMC calculation](../api/index.md#fvmc.VMC) combines a variational state,
a Hamiltonian, a sampler and an optimizer. The boundary between measurement
and optimization lets you change how configurations are sampled without
changing the parameter update. The [water example](../examples/water.md)
uses this separation to compare two sampling rules.

## Components

| Component | Responsibility |
|---|---|
| [Sector](../api/hilbert.md) | Encode configurations, enforce conserved quantities and apply replacements with the correct sign. |
| [Model](../api/model.md) | Map configurations to log amplitudes and provide derivatives with respect to the parameters. |
| [Operator](../api/operator.md) | Define matrix elements and evaluate the action of an observable on the state. |
| [Sampler](../api/sampler.md) | Select configurations and return the data needed to estimate observables. |
| [Optimizer](../api/optimizer.md) | Convert the energy residual and model derivatives into parameter updates. |

For example, a fermionic operator specifies which occupied slots to
replace. The sector sorts the resulting modes and computes the permutation
sign. Keeping that operation in the sector gives every fermionic operator
the same sign convention.

## Workflow

![A measurement produces a record and the inputs to the optimizer. The updated state feeds the next step.](../assets/figures/vmc-step.svg)

**Measurement.** `Sampler.measure` evaluates the current `VState`.
`ExactSampler` builds a sparse matrix on the supplied basis and reuses
it across steps. Monte Carlo samplers evaluate the wave function on
connected configurations. Both paths reduce the same
[scaled operator actions](conventions.md#operator-actions).

**Estimation.** `stats.statistics` combines the actions with the log
amplitudes and measurement density. It produces a record of means,
variances, standard errors and sampling diagnostics.
[expect](../api/index.md#fvmc.expect) returns this record at fixed parameters.

**Optimization.** [VMC.step](../api/index.md#fvmc.VMC.step) also requests
`sqrtw` and the energy residual. `VMC.step` passes them to the optimizer
with the variational state and sampled configurations. The optimizer applies
its Optax transformation and returns the updated parameters and optimizer
state. Adaptive chains use the same weights and residual during measurement
to set the exponent for the next draw. The observable named `energy` supplies
the residual. Additional observables share the measurement and appear in the
record.

## State and checkpoints

`VState` pairs a fixed model with its current parameters. Each step replaces
`state.params` and `vmc.opt_state` and increments `vmc.n_steps`. The sampler
manages its own evolving state. Calling `expect` on a running calculation
advances persistent chains even though the parameters stay fixed.

A run stores its model, operators and optimizer transformation once.
Checkpoints capture the parameters, optimizer state, update count and
the sampler fields listed in `checkpoint_fields`. `MCSampler` saves
configurations, random keys and the tempering exponent.

Record $t$ describes the parameters **before** update $t$. After 100
updates the last record is 99. [Loading](../api/index.md#fvmc.load)
checkpoint 100 restores the state used to produce record 100.

## Execution

Python coordinates the loop and file I/O. JAX compiles the numerical
kernels. Monte Carlo estimates are reduced on the device, while exact
sums use sparse matrices on the host.

[Batch](../api/index.md#fvmc.Batch) controls how much work each kernel
processes at once. For example, reducing `forward` splits wave function
evaluation into smaller blocks while preserving the number of samples
in the estimate. `backward` and `conns` control derivative evaluations
and candidate connections independently.
