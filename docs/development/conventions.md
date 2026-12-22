# Conventions

## Configurations

Each row of `x` represents one configuration. Indices start at zero
and use `int32`. For a batch of $B$ configurations, the [sector](../api/hilbert.md)
determines the row length.

| Sector | Entry | Shape |
|---|---|---|
| Qudit | Local level | `(B, n_sites)` |
| Spin | $m_i+S$ | `(B, n_sites)` |
| Boson | Occupation $n_i$ | `(B, n_sites)` |
| Fermion | Occupied mode index | `(B, sum(n_fermions))` |

Fermion modes form contiguous blocks by component. In
`FermionSector(8, (2, 2))`, the row `[0, 2, 5, 7]` occupies sites 0 and 2
in the first component and sites 1 and 3 in the second. Replacing slot 0
with mode 3 requires one exchange to restore the sorted order.
`sector.excite` returns `[2, 3, 5, 7]` with sign $-1$.

## Log amplitudes

`state(x)` returns one complex log amplitude per row. The real part is
$\log|\psi(x)|$ and the imaginary part is the phase. A negative real
amplitude has phase $\pi$. A node is represented by `-inf + 0j`.

## Operator actions

For $O_{xy}=\langle x|O|y\rangle$, `diag(x)` gives the diagonal.
For explicit connections, `conns(x)` describes $K$ candidates per row, each
with $R$ replacements. `Coulomb.excitations(size=...)` instead enumerates
blocks of single and double excitations with shared orbital indices.

| Array | Shape | Meaning |
|---|---|---|
| `pos` | `(B, K, R)` | Site indices or occupied slots |
| `val` | `(B, K, R)` | New levels or mode indices |
| `coeff` | `(B, K)` | Coefficients before the sector applies the sign |

Forbidden connections have zero coefficient. The pair `(value, logscale)`
stores $(O\psi)(x)$ as `value[:, 0] * exp(logscale)`. This remains defined
at nodes of $\psi$. An optional second column gives the standard deviation
of the stochastic contraction on the same scale.

## Measurement weights

`Sampler.measure` returns `(record, x, sqrtw, residual)`.
With `optimize=True`, `sqrtw` and `residual` feed the optimizer.
Adaptive tempering pairs the source log magnitudes with the energy
contributions at the measured configurations, including recycled proposals.
When computing statistics, row $i$ of `x`, `logpsi`, `logr` and each
operator action must describe the same measured configuration. For two
draws from three chains the flattened order is

```text
draw     0  0  0  1  1  1
chain    0  1  2  0  1  2
```

The jackknife groups rows by chain. Changing this order can leave the
mean unchanged while giving an incorrect standard error.

`logr` stores the log measurement density $\log r(x)$ up to
an additive constant. With proposal recycling, $r$ can differ from the
stationary density of the chain. For $\psi_i=\psi(x_i)$ and $r_i=r(x_i)$,

$$
w_i=\frac{|\psi_i|^2/r_i}{\sum_j |\psi_j|^2/r_j}.
$$

Born sampling gives equal weights. Exact summation uses `logr = 0`,
so the weights are proportional to the squared amplitudes.

## Tangent coordinates

Trainable parameters are real. A real model contributes one coordinate
per sample, $\log|\psi_i|$. A complex model contributes a second,
$\arg\psi_i$. With $C$ given by `model.n_coords`, the optimizer receives
`sqrtw` of shape `(B,)` and `residual` of shape `(B, C)`.

For nonzero amplitudes the residual contains the real part and, when
$C=2$, the imaginary part of

$$
\sqrt{w_i}\left[\frac{(H\psi)(x_i)}{\psi_i}-E\right].
$$

The implementation forms this quantity from the scaled action and phase
to avoid division at nodes. Zero-weight rows contribute zero to the update.

`Model.linearize` returns the uncentered Gram matrix $JJ^\mathsf{T}$ and
a function evaluating $Jv$. Each row of $J$ includes the factor
$\sqrt{w_i}$. For a custom linearization, keep the coordinates of each
sample adjacent and leave centering to MinSR.

## Precision

JAX sets the default precision. The model and optimizer can override it
independently. With 64-bit mode enabled, `Backflow(sector, dtype=jnp.float32)`
evaluates the network in FP32 and forms determinants in FP64.

## Naming

Classes use `PascalCase`, preserving familiar abbreviations such as
`VMC` and `RBM`. Functions and variables use `snake_case`. Short names
such as `i` and `j` work well for local indices. Across modules, use the
same names for the same physical quantities.

| Quantity | Names |
|---|---|
| Configuration and connected configuration | `x`, `y` |
| Amplitude and log amplitude | `psi`, `logpsi` |
| Hamiltonian and named observables | `ham`, `ops` |
| Variational state and parameters | `state`, `params` |
| Counts | `n_sites`, `n_chains`, `n_samples` |
| Random keys | `key`, `init_key`, `sample_key` |

## Code style

Keep the numerical calculation visible in the order of its mathematical
steps. For example, `VMC.step` coordinates measurement, estimation and
the update. Each kernel receives the arrays it needs and returns its
results explicitly.

Inside a compiled kernel, keep array shapes fixed across configurations.
An operator can represent a forbidden transition by a zero coefficient
while retaining the connection slot. This lets JAX process the whole
batch with one array layout.

Use type annotations for public interfaces. Formatting follows the
Ruff configuration in `pyproject.toml`, including the 100-character
line length.

## Documentation

Write docstrings and comments in English. Public docstrings appear in
the [API reference](../api/index.md). Describe what a caller needs to
interpret the result, especially axis order, normalization and signs.

For example, the distinction between occupied slots and physical modes
belongs in the docstring of `FermionSector.excite`. A comment next to
the sorting code can explain how the parity of the permutation determines
the sign.
