# Variational Monte Carlo

Variational Monte Carlo (VMC) approximates the ground state of a Hamiltonian
by minimizing the energy of a trial wave function. Its central observation
is that the energy can be estimated from configurations sampled according
to the squared amplitude of the state [1].

## Variational principle

Let $\{|x\rangle:x\in\mathcal X\}$ be an orthonormal basis of a Hilbert
space $\mathcal H$. In a spin system, $x$ specifies the spin projection at
each site. In a fermionic system, it specifies the occupied modes. For
$N$ fermions in $L$ modes, the basis contains $\binom{L}{N}$ configurations.
At fixed filling, this number grows exponentially with $L$.

A variational wave function assigns a complex amplitude to each
configuration through a common set of real parameters $\theta$,

$$
|\psi_\theta\rangle=\sum_{x\in\mathcal X}\psi_\theta(x)|x\rangle.
$$

For any nonzero trial state, the energy is bounded below by the
ground-state energy $E_0$,

$$
E(\theta)=
\frac{\langle\psi_\theta|H|\psi_\theta\rangle}
     {\langle\psi_\theta|\psi_\theta\rangle}
\ge E_0.
$$

To see this, expand the trial state in eigenstates of $H$. The quotient
is a weighted average of the eigenvalues, with weights proportional to
the squared expansion coefficients. If the trial state lies in a fixed
symmetry sector, the lowest eigenvalue in that sector supplies the bound.

The variational principle reduces the search for the ground state to
an optimization over $\theta$. The cost of evaluating the energy at
each step remains to be addressed.

## Local energy

At fixed $\theta$, write $\psi(x)=\psi_\theta(x)$,
$H_{xy}=\langle x|H|y\rangle$ and $Z=\sum_x|\psi(x)|^2$.
In the configuration basis the energy takes the form

$$
E=\frac{1}{Z}\sum_x\psi^*(x)
\underbrace{\sum_y H_{xy}\psi(y)}_{(H\psi)(x)}.
$$

The two sums have different scales. The outer sum runs over the entire
basis. The inner sum involves only the configurations
$\mathcal C(x)=\{y:H_{xy}\ne0\}$ connected to $x$ by the Hamiltonian.

For $\psi(x)\ne0$, define the **local energy**

$$
E_{\rm loc}(x)=\frac{(H\psi)(x)}{\psi(x)}
=\sum_{y\in\mathcal C(x)}H_{xy}\frac{\psi(y)}{\psi(x)}.
$$

Substituting the local energy into the outer sum gives

$$
E=\sum_{x:\,\psi(x)\ne0}p_\theta(x)E_{\rm loc}(x),
\qquad p_\theta(x)=\frac{|\psi_\theta(x)|^2}{Z}.
$$

This identity is exact. It allows us to estimate the energy by sampling
the outer sum while retaining all connected terms in each sampled row.

## Monte Carlo sampling

Given $M$ configurations drawn from the Born distribution $p_\theta$,
the energy estimator is

$$
\widehat E=\frac1M\sum_{m=1}^M E_{\rm loc}(x_m).
$$

Direct sampling can be difficult because evaluating $Z$ requires a sum
over the full basis. The Metropolis–Hastings algorithm [2] generates a
Markov chain using only ratios of probabilities. From configuration $x$,
propose $y$ with probability $q(y|x)$ and accept it with probability

$$
A(x,y)=\min\left\{1,\,
\frac{|\psi(y)|^2q(x|y)}{|\psi(x)|^2q(y|x)}\right\}.
$$

If the proposal is rejected, the chain remains at $x$. The normalization
cancels, and detailed balance makes $p_\theta$ stationary. For an ergodic
chain, the sample mean converges to $E$ as $M$ increases. Correlations
between successive configurations reduce the precision of the estimate
when they persist over many steps.

## Energy gradient and variance

At each optimization step we need both the energy and its response to a
change in the wave function. Define the residual

$$
|R\rangle=(H-E)|\psi\rangle.
$$

Differentiating the numerator and denominator of the variational energy
with respect to a real parameter $\theta_i$ gives

$$
\begin{aligned}
\partial_i E
&=\frac{\partial_i\langle\psi|H|\psi\rangle-E\,\partial_i Z}{Z}\\
&=\frac{2}{Z}\operatorname{Re}\langle\partial_i\psi|R\rangle .
\end{aligned}
$$

For a wave function with full support, introduce the logarithmic derivative
$O_i(x)=\partial_i\psi(x)/\psi(x)$. Since $\langle\psi|R\rangle=0$,
the gradient is a covariance under the Born distribution,

$$
\partial_i E=2\operatorname{Re}\,
\mathbb E_{p_\theta}\!\left[
(O_i-\mathbb E_{p_\theta}O_i)^*(E_{\rm loc}-E)
\right].
$$

The same configurations used to estimate the energy now provide its
gradient. After updating the parameters, the sampling distribution
changes with the wave function.

The gradient measures the component of the residual along each allowed
variation. The **energy variance** measures the full residual,

$$
\sigma_H^2=
\frac{\langle R|R\rangle}{Z}
=\mathbb E_{p_\theta}\!\left[|E_{\rm loc}-E|^2\right],
$$

where the last equality again assumes full support. A stationary point
of a restricted variational family can have finite variance. Zero variance
means that the state is an eigenstate, which may be an excited state.

## References

1. W. M. C. Foulkes, L. Mitas, R. J. Needs, and G. Rajagopal, [Quantum Monte Carlo simulations of solids](https://doi.org/10.1103/RevModPhys.73.33), *Rev. Mod. Phys.* **73**, 33 (2001).
2. W. K. Hastings, [Monte Carlo sampling methods using Markov chains and their applications](https://doi.org/10.1093/biomet/57.1.97), *Biometrika* **57**, 97 (1970).
