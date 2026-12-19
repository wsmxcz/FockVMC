from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import jax.scipy as jsp
import numpy as np
from flax import linen as nn
from numpy.typing import ArrayLike, DTypeLike
from scipy.sparse.csgraph import connected_components

from ..hilbert import FermionSector
from ..utils import batch
from .base import Model
from .symmetry import Symmetry


class Slater(Model):
    """Particle or hole determinants with commuting sector-preserving projectors."""

    sector: FermionSector
    symmetry: tuple[Symmetry, ...] = ()
    use_holes: bool | None = False  # None selects the smaller determinant.
    init_scale: float = 1.0e-3
    spin: float | None = None  # Target total spin, or None to omit SU(2) projection.

    def setup(self) -> None:
        n_modes = self.sector.n_modes
        n_fermions = np.asarray(self.sector.n_fermions, dtype=np.int32)
        n_comp = len(n_fermions)
        n_sites = n_modes // n_comp
        self.is_hole = 2 * n_fermions.sum() > n_modes if self.use_holes is None else self.use_holes
        counts = n_sites - n_fermions if self.is_hole else n_fermions
        self.n_rows = int(counts.sum())
        self.n_sites = n_sites
        self.component = np.repeat(np.arange(n_comp, dtype=np.int32), counts)

        perm = np.arange(n_sites, dtype=np.int32)[None]
        # Compose the supplied projector terms into one physical action.
        coeff = np.ones(1)
        matrix = np.eye(n_comp)[None]
        terms = self.symmetry
        if self.spin is not None:
            terms += (Symmetry.spin(self.sector, self.spin),)
        for term in terms:
            if term.perm is None:
                perm = np.repeat(perm, len(term.coeff), axis=0)
            else:
                perm = term.perm[:, perm].transpose(1, 0, 2).reshape(-1, n_sites)
            if term.matrix is None:
                matrix = np.repeat(matrix, len(term.coeff), axis=0)
            else:
                matrix = (matrix[:, None] @ term.matrix).reshape(-1, n_comp, n_comp)
            coeff = np.kron(coeff, term.coeff)
        if (np.iscomplexobj(coeff) or np.iscomplexobj(matrix)) and self.n_coords == 1:
            raise ValueError("complex projectors require a complex dtype")

        # Transform the projection to complementary determinants.
        if self.is_hole:
            if n_comp % 2:
                i, j = np.triu_indices(n_sites, 1)
                coeff *= 1 - 2 * ((perm[:, i] > perm[:, j]).sum(axis=1) & 1)
            coeff = coeff * np.linalg.det(matrix) ** n_sites
            matrix = matrix.conj()

        keep = coeff != 0
        coeff, perm, matrix = coeff[keep], perm[keep], matrix[keep]
        groups, channel = connected_components(np.any(matrix != 0, axis=0), directed=False)
        is_mixed = groups < n_comp
        if is_mixed and self.sector.charge is not None:
            q = np.asarray(self.sector.charge).reshape(n_comp, n_sites, -1)
            mod = np.asarray(self.sector.mod)
            for a in range(n_comp):
                for b in range(a + 1, n_comp):
                    if channel[a] != channel[b]:
                        continue
                    delta = q[a] - q[b]
                    delta[:, mod > 0] %= mod[mod > 0]
                    if np.any(delta != delta[:1]):
                        raise ValueError(
                            "mixed components require site-independent charge differences"
                        )

        # Repeated internal terms share the same spatial orbital image.
        perm, image = np.unique(perm, axis=0, return_inverse=True)
        if not is_mixed:
            # Diagonal internal rotations contribute one scalar per determinant.
            coeff = coeff * np.prod(np.diagonal(matrix, axis1=1, axis2=2) ** counts, axis=1)
            weights = np.zeros(len(perm), dtype=coeff.dtype)
            np.add.at(weights, image, coeff)
            perm, coeff = perm[weights != 0], weights[weights != 0]
        self.perm = perm
        self.image = image.astype(np.int32) if is_mixed else None
        self.channel = channel.astype(np.int32)

        block = int(np.argmax(counts))
        self.schur = bool(
            is_mixed and n_comp == 2 and np.all(counts > 0) and np.all(matrix[:, block, block] != 0)
        )
        if self.schur:
            self.block = block
            self.core = int(counts[block])
            self.rows = np.concatenate(
                (
                    np.flatnonzero(self.component == block),
                    np.flatnonzero(self.component != block),
                )
            ).astype(np.int32)
        self.coeff = jnp.asarray(coeff)
        self.matrix = jnp.asarray(matrix, dtype=self.dtype) if is_mixed else None

        self.orbital_shape = (self.n_rows, n_sites if is_mixed else n_modes)
        self.components = (2,) if self.n_coords == 2 else ()
        self.param_dtype = jnp.result_type(complex if self.components else float)

    def initial_orbitals(self, reference: tuple[ArrayLike, ...]) -> jax.Array:
        """Occupied columns [sites, particles] in component order."""
        blocks = []
        for c, n in zip(reference, self.sector.n_fermions, strict=True):
            if jnp.iscomplexobj(c) and not self.components:
                raise ValueError("complex references require a complex model")
            c = jnp.asarray(c, dtype=self.param_dtype)
            if c.shape != (self.n_sites, n):
                raise ValueError(f"expected orbital shape {(self.n_sites, n)}")
            if self.is_hole:
                c = jnp.linalg.qr(c, mode="complete")[0][:, n:].conj()
            blocks.append(c.T)
        if self.matrix is not None:
            return jnp.concatenate(blocks)
        return jsp.linalg.block_diag(*blocks)

    @nn.compact
    def orbitals(self, x: jax.Array, seed: jax.Array | None = None) -> jax.Array:
        """Return orbital fields in physical mode order for each spatial image."""
        shape = self.orbital_shape
        n_cols = shape[1]
        orbital = self.param(
            "orbital",
            lambda key: (
                (
                    self.init_scale * jax.random.normal(key, shape, self.param_dtype)
                    + (0 if seed is None else seed)
                )
                .view(jnp.result_type(float))
                .reshape(shape + self.components)
            ),
        )
        if self.components:
            orbital = jax.lax.complex(orbital[..., 0], orbital[..., 1])
        orbital = orbital.astype(self.dtype)

        orbital = orbital.reshape(self.n_rows, n_cols // self.n_sites, self.n_sites)
        orbital = jnp.take(orbital, self.perm, axis=-1)
        orbital = orbital.transpose(2, 0, 1, 3).reshape(len(self.perm), self.n_rows, n_cols)
        return jnp.broadcast_to(orbital, (len(x),) + orbital.shape)

    def __call__(
        self,
        x: jax.Array,
        *,
        reference: tuple[ArrayLike, ...] | None = None,
        orbital: jax.Array | None = None,
    ) -> jax.Array:
        """Evaluate projected determinants. Pass reference only to model.init."""
        if orbital is None:
            seed = None
            if self.is_initializing() and reference is not None:
                seed = self.initial_orbitals(reference)
            orbital = self.orbitals(x, seed)
        mode = self.sector.vir(x) if self.is_hole else x
        matrix = self.matrix
        proj = self.coeff[None]
        if self.is_hole:
            n_occ = sum(self.sector.n_fermions)
            exponent = jnp.sum(x, axis=-1) - n_occ * (n_occ - 1) // 2
            proj *= (1 - 2 * (exponent & 1))[:, None]

        if matrix is None:
            full = jnp.take_along_axis(orbital, mode[:, None, None, :], axis=-1)
        else:
            component, base = jnp.divmod(mode, self.n_sites)
            image = self.image
            spatial = jnp.take_along_axis(orbital, base[:, None, None, :], axis=-1)
            if self.schur:
                core = self.core
                ordered = spatial[:, :, self.rows][:, :, :, self.rows]
                a, b = ordered[..., :core, :core], ordered[..., :core, core:]
                c, d = ordered[..., core:, :core], ordered[..., core:, core:]
                # Reuse the pivoted LU factors for the determinant and Schur complement.
                lu, pivot = jsp.linalg.lu_factor(a)
                diag = jnp.diagonal(lu, axis1=-2, axis2=-1)
                parity = 1 - 2 * (jnp.sum(pivot != jnp.arange(core), axis=-1) & 1)
                phase = parity * jnp.prod(jnp.sign(diag), axis=-1)
                logabs = jnp.sum(jnp.log(jnp.abs(diag)), axis=-1)

                i, j = self.block, 1 - self.block
                u = matrix[:, i, i]
                power = 2 * core - self.n_rows
                proj = proj * phase[:, image] * jnp.sign(u) ** power
                logfactor = logabs[:, image] + power * jnp.log(jnp.abs(u))
                correction = c @ jsp.linalg.lu_solve((lu, pivot), b)
                full = (u * matrix[:, j, j])[:, None, None] * d[:, image]
                full -= (matrix[:, i, j] * matrix[:, j, i])[:, None, None] * correction[:, image]
            else:
                coeff = jnp.take(matrix, component, axis=1).transpose(1, 0, 2, 3)
                full = spatial[:, image] * coeff[..., self.component].swapaxes(-1, -2)
        phase, logabs = jnp.linalg.slogdet(full)
        if self.schur:
            logabs += logfactor
        dtype = jnp.result_type(complex)
        if matrix is None and len(self.coeff) == 1:
            phase = (proj * phase)[:, 0]
            return logabs[:, 0] + jnp.log(jnp.where(phase == 0, 1, phase).astype(dtype))
        logpsi = jsp.special.logsumexp(logabs.astype(dtype), b=proj * phase, axis=1)
        if self.spin is not None:
            na, nb = self.sector.n_fermions
            if 2 * self.spin > abs(na - nb):
                # Only singly occupied sites carry spin. Enforce exact projection zeros.
                up, down = jnp.split(self.sector.occ(x), 2, axis=1)
                logpsi = jnp.where((up ^ down).sum(axis=1) >= 2 * self.spin, logpsi, -jnp.inf)
        return logpsi


class Backflow(Slater):
    """Orbital MLP on occupations with an elementwise hidden activation.

    With activation=None, merge the bias-free linear factors for evaluation.
    """

    width: int | tuple[int, ...] = (256,)
    activation: Callable | None = None

    def setup(self) -> None:
        super().setup()
        if len(self.perm) != 1:
            raise ValueError("Backflow supports internal projection only")
        self.input_idx = (self.channel[:, None] * self.n_sites + np.arange(self.n_sites)).reshape(
            -1
        )
        self.input_offset = self.is_hole * np.bincount(self.input_idx)
        width = (self.width,) if isinstance(self.width, int) else self.width
        self.sizes = (len(self.input_offset), *width, int(np.prod(self.orbital_shape)))

    @nn.compact
    def factors(self, seed: jax.Array | None = None) -> tuple[jax.Array, ...]:
        """Store each affine bias in the last column of its factor."""
        if self.is_initializing() and seed is None:
            modes = self.sector.reference()[0]
            if self.is_hole:
                modes = np.setdiff1d(np.arange(self.sector.n_modes), modes)
            n_cols = self.orbital_shape[1]
            seed = jnp.eye(n_cols, dtype=self.param_dtype)[modes % n_cols]

        def initialize(key: jax.Array, i: int) -> jax.Array:
            n_in, n_out = self.sizes[i : i + 2]
            value = jax.random.normal(key, (n_out, n_in), self.param_dtype)
            output = i == len(self.sizes) - 2
            if self.activation is not None:
                value *= self.init_scale if output else n_in**-0.5
                value = jnp.pad(value, ((0, 0), (0, 1)))
                if output and seed is not None:
                    value = value.at[:, -1].set(seed.reshape(-1))
            else:
                # Fixed occupation sum carries the reference through the first channel.
                if output:
                    value *= self.init_scale * (self.sizes[0] / n_in) ** 0.5
                    target = seed
                else:
                    value = value.at[0].set(0) * n_in**-0.5
                    target = jnp.eye(1, n_out, dtype=self.param_dtype)
                if target is not None:
                    if i == 0:
                        value += target.reshape(-1, 1) / self.n_rows
                    else:
                        value = value.at[:, 0].add(target.reshape(-1))
            return value.view(jnp.result_type(float)).reshape(value.shape + self.components)

        factors = []
        for i in range(len(self.sizes) - 1):
            factor = self.param(f"T{i}", initialize, i)
            if self.components:
                factor = jax.lax.complex(factor[..., 0], factor[..., 1])
            factors.append(factor)
        return tuple(factors)

    def occupations(self, x: jax.Array, dtype: DTypeLike) -> jax.Array:
        """Accumulate particle or hole counts in the projected input channels."""
        occ = jnp.broadcast_to(
            jnp.asarray(self.input_offset, dtype=dtype),
            (len(x), len(self.input_offset)),
        )
        idx = jnp.asarray(self.input_idx)[x]
        return occ.at[jnp.arange(len(x))[:, None], idx].add(1 - 2 * self.is_hole)

    def orbitals(self, x: jax.Array, seed: jax.Array | None = None) -> jax.Array:
        factors = tuple(a.astype(self.dtype) for a in self.factors(seed))
        h = self.occupations(x, self.dtype)
        if self.activation is None:
            kernel = factors[0]
            for factor in factors[1:]:
                kernel = factor @ kernel
            h = h @ kernel.T
        else:
            for i, factor in enumerate(factors):
                if i:
                    h = self.activation(h)
                h = h @ factor[:, :-1].T + factor[:, -1]
        return h.reshape((len(x), 1) + self.orbital_shape)

    def linearize(
        self,
        params: Any,
        x: jax.Array,
        *,
        sqrtw: jax.Array,
        backward: int | None = None,
        dtype: DTypeLike | None = None,
    ) -> tuple[jax.Array, Callable[[Any], jax.Array]]:
        """Sum exact layer Grams from forward features and orbital adjoints."""
        dtype = jnp.result_type(dtype or float)
        n_coords = self.n_coords
        target = np.promote_types(dtype, np.complex64) if n_coords == 2 else dtype
        module = self.bind({"params": params})
        factors = tuple(a.astype(target) for a in module.factors())
        layers = []
        h = module.occupations(x, target)
        for i, factor in enumerate(factors):
            pullback = None
            if self.activation is not None:
                if i:
                    h, pullback = jax.vjp(self.activation, h)
                h = jnp.pad(h, ((0, 0), (0, 1)), constant_values=1)
            layers.append((i, h, factor, pullback))
            h = h @ factor.T

        def coordinates(orbital: jax.Array, x: jax.Array) -> jax.Array:
            value = module(x, orbital=orbital.reshape((len(x), 1) + module.orbital_shape))
            return jnp.stack((jnp.sum(value.real), jnp.sum(value.imag)))[:n_coords]

        adjoint, _ = batch.apply(
            lambda orbital, x: jax.jacrev(coordinates)(orbital, x).swapaxes(0, 1),
            h,
            x,
            size=backward,
        )
        adjoint *= sqrtw.astype(dtype)[:, None, None]
        gram = jnp.zeros((len(x), n_coords, len(x), n_coords), dtype=dtype)
        terms = {}
        for i, h, factor, pullback in reversed(layers):
            terms[f"T{i}"] = h, adjoint
            overlap = h @ h.conj().T
            tangent = jnp.einsum("nci,mdi->ncmd", adjoint, adjoint.conj())
            gram += (tangent * overlap[:, None, :, None]).real
            if i:
                adjoint = adjoint @ factor
                if pullback is not None:
                    (adjoint,) = jax.vmap(pullback, in_axes=1, out_axes=1)(adjoint[..., :-1])

        def jvp(tangent: Any) -> jax.Array:
            result = 0
            for name, (h, a) in terms.items():
                delta = tangent[name]
                if n_coords == 2:
                    delta = jax.lax.complex(delta[..., 0], delta[..., 1])
                result += jnp.einsum("nci,ni->nc", a, h @ delta.astype(target).T).real
            return result.reshape(-1)

        return gram.reshape((len(x) * n_coords,) * 2), jvp
