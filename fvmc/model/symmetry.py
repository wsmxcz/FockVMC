from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import jax
import jax.numpy as jnp
import jax.scipy as jsp
import numpy as np
from numpy.typing import ArrayLike, DTypeLike
from scipy.special import eval_jacobi, roots_jacobi

from ..hilbert import FermionSector
from ..utils import batch, tree
from .base import Model


@tree.register(dynamic=("perm", "coeff", "matrix"))
@dataclass(frozen=True, slots=True, eq=False)
class Symmetry:
    """A weighted sum of spatial permutations or internal rotations.

    `perm[g, i]` gives the source site for site `i` under operation `g`.
    `coeff[g]` weights that operation and `matrix[g]` acts on internal components.
    """

    perm: np.ndarray | jax.Array | None  # perm[g, i] = g⁻¹i
    coeff: np.ndarray | jax.Array
    matrix: np.ndarray | jax.Array | None = None  # matrix[g, a, b] = <a|U_g|b>

    @classmethod
    def lattice(
        cls,
        shape: tuple[int, ...],
        momentum: ArrayLike | None = None,
        *,
        rotation: ArrayLike | None = None,
        coeff: ArrayLike | None = None,
    ) -> Symmetry:
        """Project onto a momentum of a periodic Bravais lattice.

        `momentum` gives integer reciprocal mesh indices along the axes of
        `shape` and defaults to zero. Optional integer matrices `rotation` must
        preserve the momentum modulo a reciprocal lattice vector. Supply one
        weight in `coeff` per rotation.
        """
        size = np.asarray(shape, dtype=np.int32)
        dim = len(size)
        if size.ndim != 1 or not dim or np.any(size <= 0):
            raise ValueError("shape must contain positive lattice lengths")
        # Momentum uses integer reciprocal mesh indices.
        k = np.zeros(dim, dtype=np.int32) if momentum is None else np.asarray(momentum)
        if k.shape != size.shape or k.dtype.kind not in "iu":
            raise ValueError("momentum must be an integer array with shape (dimension,)")
        if rotation is None:
            if coeff is not None:
                raise ValueError("rotation and coeff must be supplied together")
            rotation = np.eye(dim, dtype=np.int32)[None]
            coeff = np.ones(1)
        else:
            rotation, coeff = np.asarray(rotation), np.asarray(coeff)
            if (
                rotation.ndim != 3
                or rotation.shape[1:] != (dim, dim)
                or rotation.dtype.kind not in "iu"
            ):
                raise ValueError("rotation must have shape (n_rotations, dimension, dimension)")
            if coeff.shape != rotation.shape[:1]:
                raise ValueError("coeff must have shape (n_rotations,)")
        if np.any((rotation * size[None, None, :]) % size[None, :, None]):
            raise ValueError("rotations must preserve the periodic lattice")
        inverse = np.linalg.inv(rotation)
        if not np.allclose(inverse, np.rint(inverse)):
            raise ValueError("rotations must be invertible integer lattice actions")
        reciprocal = k / size
        delta = np.einsum("i,gij->gj", reciprocal, rotation) - reciprocal
        if not np.allclose(delta, np.rint(delta)):
            raise ValueError("rotations must belong to the momentum little group")

        # Form U(t)U(R) with a consistent inverse action on configurations.
        cell = np.indices(tuple(size), dtype=np.int32).reshape(dim, -1).T
        image = np.einsum(
            "gij,tsj->tgsi",
            np.rint(inverse).astype(np.int32),
            cell[None] - cell[:, None],
        )
        image %= size
        perm = np.ravel_multi_index(image.reshape(-1, dim).T, tuple(size))
        perm = perm.reshape(len(cell) * len(rotation), len(cell)).astype(np.int32)
        is_real = not np.iscomplexobj(coeff)
        # Use T_a |r⟩ = |r+a⟩ for Bloch waves exp(i k·r).
        phase = np.exp(2j * np.pi * (cell @ reciprocal)) / len(cell)
        coeff = (phase[:, None] * coeff[None]).reshape(-1)
        if is_real and np.all(2 * k % size == 0):
            coeff = coeff.real
        return cls(perm=perm, coeff=coeff)

    @classmethod
    def spin(cls, sector: FermionSector, spin: float | None = None) -> Symmetry:
        """Project onto total spin S in a sector with fixed spin populations.

        By default S is the absolute value of the spin projection along z.
        """
        if len(sector.n_fermions) != 2:
            raise ValueError("spin projection requires two spin blocks")
        na, nb = sector.n_fermions
        sz = 0.5 * abs(na - nb)
        spin = sz if spin is None else spin
        d = round(spin - sz)
        if d < 0 or abs(spin - sz - d) > 1.0e-12:
            raise ValueError("spin must satisfy S >= |M| and S-|M| integer")

        # Both particle and hole counts bound the spin projection polynomial degree.
        n_orb = sector.n_modes // 2
        degree_max = min(na, nb, n_orb - na, n_orb - nb)
        if d > degree_max:
            raise ValueError("spin exceeds the maximum spin in this sector")
        n_quad = (degree_max + d + 2) // 2
        grid, coeff = roots_jacobi(n_quad, 0.0, 2.0 * sz)
        t = 0.5 * (1.0 + grid)
        cos, sin = np.sqrt(t), np.sqrt(1.0 - t)
        matrix = np.stack((np.stack((cos, -sin), axis=-1), np.stack((sin, cos), axis=-1)), axis=-2)
        coeff *= (2.0 * spin + 1.0) / 2.0 ** (2.0 * sz + 1.0)
        coeff *= eval_jacobi(d, 0.0, 2.0 * sz, grid) / t**sz
        return cls(None, coeff, matrix)


class Projected(Model):
    """Apply commuting spatial projectors in `symmetry` to a seed `model`.

    Each permutation preserves `sector`. For fermions, sorting the transformed
    modes contributes the permutation sign.
    """

    model: Model
    sector: Any
    symmetry: tuple[Symmetry, ...] = ()
    dtype: DTypeLike = field(init=False)

    def __post_init__(self) -> None:
        dtype = self.model.dtype
        if any(term.matrix is not None for term in self.symmetry):
            raise ValueError("internal rotations require Slater or Backflow")
        if any(np.iscomplexobj(term.coeff) for term in self.symmetry):
            dtype = np.promote_types(dtype, np.complex64)
        object.__setattr__(self, "dtype", dtype)
        super().__post_init__()

    def setup(self) -> None:
        n_sites = (
            self.sector.n_modes // len(self.sector.n_fermions)
            if isinstance(self.sector, FermionSector)
            else self.sector.n_sites
        )
        perm = np.arange(n_sites, dtype=np.int32)[None]
        coeff = np.ones(1)
        for term in self.symmetry:
            perm = term.perm[:, perm].transpose(1, 0, 2).reshape(-1, n_sites)
            coeff = np.kron(coeff, term.coeff)
        perm, image = np.unique(perm, axis=0, return_inverse=True)
        summed = np.zeros(len(perm), dtype=coeff.dtype)
        np.add.at(summed, image, coeff)
        keep = summed != 0
        self.perm = perm[keep]
        self.coeff = jnp.asarray(summed[keep])
        if not isinstance(self.sector, FermionSector):
            self.perm = np.argsort(self.perm, axis=-1)

    def images(self, x: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Return symmetry images and coefficients including fermionic parity."""
        coeff = jnp.broadcast_to(self.coeff, (len(x), len(self.coeff)))
        if isinstance(self.sector, FermionSector):
            n_orb = self.sector.n_modes // len(self.sector.n_fermions)
            y = jnp.take(self.perm, x % n_orb, axis=1).transpose(1, 0, 2)
            y += x[:, None, :] // n_orb * n_orb
            inversion = jnp.sum(jnp.triu(y[..., :, None] > y[..., None, :], k=1), axis=(-2, -1))
            coeff = (1 - 2 * (inversion & 1)) * coeff
            y = jnp.sort(y, axis=-1)
        else:
            y = jnp.take(x, self.perm, axis=-1)
        return y.reshape((-1,) + x.shape[1:]), coeff

    def __call__(self, x: jax.Array) -> jax.Array:
        y, coeff = self.images(x)
        logpsi = self.model(y).reshape(coeff.shape)
        phase = jnp.cos(logpsi.imag) if self.model.n_coords == 1 else jnp.exp(1j * logpsi.imag)
        return jsp.special.logsumexp(logpsi.real.astype(logpsi.dtype), b=coeff * phase, axis=1)

    def linearize(
        self,
        params: Any,
        x: jax.Array,
        *,
        sqrtw: jax.Array,
        backward: int | None = None,
        dtype: DTypeLike | None = None,
    ) -> tuple[jax.Array, Callable[[Any], jax.Array]]:
        """Linearize the projection with all shared-parameter image cross terms."""
        dtype = jnp.result_type(dtype or float)
        # Log derivatives at nodes are undefined. Evaluate zero-weight rows on support.
        x = jnp.where(sqrtw[:, None] > 0, x, x[jnp.argmax(sqrtw)])
        module = self.bind({"params": params})
        n_images = len(module.coeff)
        n_coords = self.n_coords
        seed_coords = self.model.n_coords
        width = len(x)
        if backward is not None and len(x) * n_images > backward:
            width = max(1, backward // (2 * n_images))
        n_blocks = (len(x) + width - 1) // width
        row, col = map(jnp.asarray, np.triu_indices(n_blocks))
        gram = jnp.zeros((n_blocks * width * n_coords, n_blocks * width * n_coords), dtype=dtype)

        # Bound seed-image storage independently of the selected sample count.
        def block(index: jax.Array, gram: jax.Array) -> jax.Array:
            i, j = row[index] * width, col[index] * width
            if n_blocks == 1:
                x_batch, sqrtw_batch = x, sqrtw
            else:
                idx = (jnp.array([i, j])[:, None] + jnp.arange(width)).ravel()
                x_batch, sqrtw_batch = x[idx], jnp.where(idx < len(x), sqrtw[idx], 0)
            y, c = module.images(x_batch)

            # Fold image magnitudes into the seed row weights.
            logpsi_y = module.model(y).reshape(c.shape)
            phase = jnp.cos(logpsi_y.imag) if seed_coords == 1 else jnp.exp(1j * logpsi_y.imag)
            logpsi = jsp.special.logsumexp(
                logpsi_y.real.astype(logpsi_y.dtype), b=c * phase, axis=1
            )
            c = c * phase * jnp.exp(-1j * logpsi.imag[:, None])
            logscale = jnp.log(sqrtw_batch) - logpsi.real
            sqrtw_y = jnp.exp(logscale[:, None] + logpsi_y.real)
            gram_y, _ = self.model.linearize(
                params["model"],
                y,
                sqrtw=sqrtw_y.reshape(-1),
                backward=backward,
                dtype=dtype,
            )
            shape = (len(x_batch), n_images, seed_coords)
            gram_y = gram_y.reshape(shape + shape)[:width, :, :, -width:]
            # Multiplication by c in real coordinates, including complex projectors.
            columns = c[..., None] * jnp.array([1, 1j])[:seed_coords]
            transform = jnp.stack((columns.real, columns.imag), axis=-2)[..., :n_coords, :].astype(
                dtype
            )
            gram_block = jnp.einsum(
                "ngac,ngcmhd,mhbd->namb", transform[:width], gram_y, transform[-width:]
            ).reshape(width * n_coords, width * n_coords)
            if n_blocks == 1:
                return gram_block
            gram = jax.lax.dynamic_update_slice(gram, gram_block, (i * n_coords, j * n_coords))
            return jax.lax.dynamic_update_slice(gram, gram_block.T, (j * n_coords, i * n_coords))

        gram = jax.lax.fori_loop(0, len(row), block, gram)

        def coordinates(p: Any) -> jax.Array:
            value, _ = batch.apply(
                lambda x_batch: self.apply({"params": p}, x_batch),
                x,
                size=width,
            )
            value = jnp.stack((value.real, value.imag)[:n_coords], axis=-1)
            return (sqrtw[:, None] * value.astype(dtype)).reshape(-1)

        _, jvp = jax.linearize(coordinates, params)
        return gram[: len(x) * n_coords, : len(x) * n_coords], jvp
