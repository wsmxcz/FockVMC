from __future__ import annotations

from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np

from ..hilbert import FermionSector
from ..model.symmetry import Symmetry

if TYPE_CHECKING:
    from ..operator import Coulomb


def suhf(
    ham: Coulomb,
    ca0: np.ndarray | jax.Array,
    cb0: np.ndarray | jax.Array,
    *,
    spin: float = 0,
) -> tuple[jax.Array, jax.Array]:
    """Optimize a determinant after projection onto total spin `spin`.

    Supply real occupied orbital matrices `ca0` and `cb0` in the basis of `ham`,
    with one column per electron of the corresponding spin. The initial
    determinant must overlap the target spin sector. The result is a pair
    of matrices with orthonormal occupied columns.
    """
    from scipy.optimize import minimize

    n_orb = ham.sector.n_modes // 2
    na, nb = ham.sector.n_fermions
    if ca0.shape != (n_orb, na) or cb0.shape != (n_orb, nb):
        raise ValueError(f"expected occupied orbitals of shape {(n_orb, na)} and {(n_orb, nb)}")
    if jnp.iscomplexobj(ca0) or jnp.iscomplexobj(cb0):
        raise ValueError("SUHF requires real orbitals")

    projector = Symmetry.spin(ham.sector, spin)
    qa = jnp.linalg.qr(ca0, mode="complete")[0]
    qb = jnp.linalg.qr(cb0, mode="complete")[0]
    n_params_a = (n_orb - na) * na
    n_params = n_params_a + (n_orb - nb) * nb
    if not n_params:
        return qa[:, :na], qb[:, :nb]

    rotations = jnp.asarray(projector.matrix)
    coeff = jnp.asarray(projector.coeff)
    i = jnp.arange(n_orb, dtype=jnp.int32)
    hi = jnp.maximum(i[:, None], i)
    pair = hi * (hi + 1) // 2 + jnp.minimum(i[:, None], i)
    eri = ham.eri[pair[:, :, None, None], pair]

    def orbitals(z: jax.Array) -> tuple[jax.Array, jax.Array]:
        # Only occupied-virtual mixing changes the occupied subspace.
        za = z[:n_params_a].reshape(n_orb - na, na)
        zb = z[n_params_a:].reshape(n_orb - nb, nb)
        ca = jnp.linalg.qr(qa[:, :na] + qa[:, na:] @ za)[0]
        cb = jnp.linalg.qr(qb[:, :nb] + qb[:, nb:] @ zb)[0]
        return ca, cb

    def energy(z: jax.Array, eri: jax.Array) -> jax.Array:
        c = jax.scipy.linalg.block_diag(*orbitals(z))
        rotated = jnp.einsum("kab,bpi->kapi", rotations, c.reshape(2, n_orb, na + nb))
        overlap = c.T @ rotated.reshape(-1, 2 * n_orb, na + nb)
        dual = jnp.linalg.solve(overlap, c.T[None]).reshape(-1, na + nb, 2, n_orb)

        # Spin-resolved transition densities at each quadrature node.
        gamma = jnp.einsum("kapi,kibq->kabpq", rotated, dual)
        density = gamma[:, 0, 0] + gamma[:, 1, 1]
        local = jnp.einsum("ij,kji->k", ham.h, density)
        local += 0.5 * (
            jnp.einsum("ijkl,tji,tlk->t", eri, density, density)
            - jnp.einsum("ijkl,tbali,tabjk->t", eri, gamma, gamma)
        )
        weight = coeff * jnp.linalg.det(overlap)
        return jnp.dot(weight, local) / weight.sum()

    # Use the gradient tolerance independently of the energy reference.
    result = minimize(
        jax.jit(jax.value_and_grad(energy)),
        np.zeros(n_params),
        args=(eri,),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 500, "ftol": 0.0, "gtol": 1.0e-6},
    )
    if not np.isfinite(result.fun):
        raise FloatingPointError("nonfinite SUHF energy, check the spin overlap")
    return orbitals(jnp.asarray(result.x))


@jax.jit(static_argnames=("n_samples", "spin"))
def slater_sample(
    sector: FermionSector,
    ca: jax.Array,
    cb: jax.Array,
    n_samples: int,
    *,
    key: jax.Array,
    spin: float = 0,
) -> jax.Array:
    """Draw `n_samples` independent configurations from a spin-projected determinant.

    `ca` and `cb` contain the occupied spin-up and spin-down orbitals in columns.
    The returned rows can initialize the chains of a Monte Carlo sampler.
    """
    n_elec = sum(sector.n_fermions)
    projector = Symmetry.spin(sector, spin)
    coeff = jnp.asarray(projector.coeff)
    mass = jnp.abs(coeff)
    rotation = jnp.asarray(projector.matrix)
    orbital = jnp.concatenate(
        (rotation[:, :, 0, None, None] * ca, rotation[:, :, 1, None, None] * cb),
        axis=-1,
    ).reshape(-1, sector.n_modes, n_elec)
    idx = jnp.arange(n_samples)

    def select(v: jax.Array, key: jax.Array) -> tuple[jax.Array, jax.Array]:
        prob = jnp.sum(jnp.abs(v) ** 2, axis=-1)
        mode = jax.random.categorical(key, jnp.log(prob)).astype(jnp.int32)
        u = v[idx, mode] / jnp.sqrt(prob[idx, mode, None])
        v -= (v @ u.conj()[..., None]) * u[:, None]
        return v.at[idx, mode].set(0), mode

    def step(carry: tuple) -> tuple:
        key, samples, n_filled = carry
        key, choose_key, draw_key, accept_key = jax.random.split(key, 4)
        term = jax.random.categorical(choose_key, jnp.log(mass), shape=(n_samples,))
        _, x = jax.lax.scan(select, orbital[term], jax.random.split(draw_key, n_elec))
        x = jnp.sort(x.T, axis=-1)
        phase, logabs = jnp.linalg.slogdet(orbital[:, x])
        psi = phase * jnp.exp(logabs - logabs.max(axis=0, keepdims=True))
        target = jnp.abs(coeff @ psi) ** 2
        # Cauchy–Schwarz bounds the projected density by the determinant mixture.
        bound = mass.sum() * (mass @ jnp.abs(psi) ** 2)
        accept = jax.random.uniform(accept_key, (n_samples,)) * bound < target
        accept &= jnp.sum(x < ca.shape[0], axis=1) == sector.n_fermions[0]
        if sector.charge is not None:
            charge = sector.charge[x].sum(axis=1) - sector.target
            charge = jnp.where(sector.mod > 0, charge % jnp.maximum(sector.mod, 1), charge)
            accept &= jnp.all(charge == 0, axis=1)
        index = n_filled + jnp.cumsum(accept, dtype=jnp.int32)
        rows = jnp.where(accept, index - 1, n_samples)
        samples = samples.at[rows].set(x, mode="drop")
        return key, samples, index[-1]

    return jax.lax.while_loop(
        lambda carry: carry[2] < n_samples,
        step,
        (key, jnp.zeros((n_samples, n_elec), dtype=jnp.int32), 0),
    )[1]
