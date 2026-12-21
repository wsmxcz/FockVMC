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
    """A determinant of occupied orbitals in a fermion `sector`.

    `symmetry` is a tuple of commuting projectors. Set `spin` to project onto
    total spin S in a two-component sector. By default both projections
    are absent and `dtype` is the JAX real type.

    `use_holes=True` selects the complementary determinant and `None` selects
    the smaller representation. The default uses particles. `init_scale`
    sets the scale of the random orbital initialization (0.001 by default).
    """

    sector: FermionSector
    symmetry: tuple[Symmetry, ...] = ()
    use_holes: bool | None = False  # None selects the smaller determinant.
    init_scale: float = 1.0e-2
    spin: float | None = None  # Target total spin, or None to omit SU(2) projection.

    def setup(self) -> None:
        self.is_complex = self.n_coords == 2
        self.param_dtype = jnp.result_type(complex if self.is_complex else float)
        n_modes = self.sector.n_modes
        counts = np.asarray(self.sector.n_fermions, dtype=np.int32)
        n_comp = len(counts)
        n_sites = n_modes // n_comp
        self.n_sites = n_sites
        self.is_hole = 2 * counts.sum() > n_modes if self.use_holes is None else self.use_holes
        if self.is_hole:
            counts = n_sites - counts
        self.n_rows = int(counts.sum())
        component = np.repeat(np.arange(n_comp, dtype=np.int32), counts)

        # Compose only the spatial and internal actions present in the projection.
        terms = self.symmetry
        self.min_single = 0
        if self.spin is not None:
            terms += (Symmetry.spin(self.sector, self.spin),)
            if 2 * self.spin > abs(counts[0] - counts[1]):
                self.min_single = 2 * self.spin

        spatial = any(term.perm is not None for term in terms)
        perm = np.arange(n_sites, dtype=np.int32)[None] if spatial else None
        coeff = np.ones(1)
        matrix = np.eye(n_comp)[None]
        for term in terms:
            if term.perm is not None:
                perm = term.perm[:, perm].transpose(1, 0, 2).reshape(-1, n_sites)
            elif spatial:
                perm = np.repeat(perm, len(term.coeff), axis=0)
            if term.matrix is None:
                matrix = np.repeat(matrix, len(term.coeff), axis=0)
            else:
                matrix = (matrix[:, None] @ term.matrix).reshape(-1, n_comp, n_comp)
            coeff = np.kron(coeff, term.coeff)
        if (np.iscomplexobj(coeff) or np.iscomplexobj(matrix)) and not self.is_complex:
            raise ValueError("complex projectors require a complex dtype")

        keep = coeff != 0
        coeff, matrix = coeff[keep], matrix[keep]
        if spatial:
            perm, image = np.unique(perm[keep], axis=0, return_inverse=True)
        if self.is_hole and self.symmetry:
            if spatial and n_comp % 2:
                i, j = np.triu_indices(n_sites, 1)
                parity = (perm[:, i] > perm[:, j]).sum(axis=1) & 1
                coeff *= 1 - 2 * parity[image]
            coeff = coeff * np.linalg.det(matrix) ** n_sites
            matrix = matrix.conj()

        groups, channel = connected_components(np.any(matrix != 0, axis=0), directed=False)
        self.mixed = groups < n_comp
        self.n_inputs = groups * n_sites
        self.site_offset = component * n_sites if self.mixed else 0
        self.input_offset = (channel[component] - component) * n_sites if self.mixed else 0
        if self.mixed and self.sector.charge is not None:
            q = np.asarray(self.sector.charge).reshape(n_comp, n_sites, -1)
            mod = np.asarray(self.sector.mod)
            delta = q - q[np.unique(channel, return_index=True)[1][channel]]
            delta[..., mod > 0] %= mod[mod > 0]
            if np.any(delta != delta[:, :1]):
                raise ValueError("mixed components require site-independent charge differences")

        # Combine diagonal rotations before evaluating distinct spatial images.
        if not self.mixed:
            coeff = coeff * np.prod(np.diagonal(matrix, axis1=1, axis2=2) ** counts, axis=1)
        self.image = slice(None)
        self.column_map = None
        if spatial:
            if not self.mixed:
                weights = np.zeros(len(perm), dtype=coeff.dtype)
                np.add.at(weights, image, coeff)
                perm, coeff = perm[weights != 0], weights[weights != 0]
            elif len(perm) > 1:
                self.image = image.astype(np.int32)
            offsets = np.arange(1 if self.mixed else n_comp, dtype=np.int32) * n_sites
            columns = perm[:, None, :] + offsets[:, None]
            self.column_map = columns.reshape(len(perm), offsets.size * n_sites)
        elif not self.mixed:
            coeff = coeff.sum(keepdims=True)
        self.n_images = len(perm) if spatial else 1

        self.rows = slice(None)
        self.schur = None
        self.matrix = None
        i = int(np.argmax(counts))
        if (
            self.mixed
            and n_comp == 2
            and np.all((counts > 0) & (counts < n_sites))
            and np.all(matrix[:, i, i] != 0)
        ):
            # Move the larger block first on both axes, preserving determinant parity.
            j = 1 - i
            a, b = int(counts[i]), int(counts[j])
            if i:
                self.rows = np.roll(np.arange(self.n_rows, dtype=np.int32), a)
            rank = min(b, n_sites - a)
            self.schur = (a, b, rank)
            u = matrix[:, i, i]
            coeff = coeff * u ** (a - b)
            if rank < b and self.symmetry:
                coeff *= np.linalg.det(matrix) ** (b - rank)
            direct = u * matrix[:, j, j]
            cross = matrix[:, i, j] * matrix[:, j, i]
            self.direct = jnp.asarray(direct, self.param_dtype)[:, None, None]
            self.cross = jnp.asarray(cross, self.param_dtype)[:, None, None]
        elif self.mixed:
            matrix = matrix[:, component, component[:, None]]
            self.matrix = jnp.asarray(matrix, self.param_dtype)

        self.reduced = self.schur is not None and self.n_rows > n_sites
        self.coeff = jnp.asarray(coeff)
        self.orbital_shape = (self.n_rows, n_sites if self.mixed else n_modes)

    @nn.compact
    def orbitals(self, mode: jax.Array, seed: jax.Array | None = None) -> jax.Array:
        """Return the shared orbital matrix in physical mode order."""
        shape = self.orbital_shape

        def initialize(key):
            value = self.init_scale * jax.random.normal(key, shape, self.param_dtype)
            if seed is not None:
                value += seed
            if self.is_complex:
                return value.view(value.real.dtype).reshape(*shape, 2)
            return value

        orbital = self.param("orbital", initialize)
        if self.is_complex:
            orbital = jax.lax.complex(orbital[..., 0], orbital[..., 1])
        return orbital.astype(self.dtype)

    def __call__(
        self,
        x: jax.Array,
        *,
        reference: tuple[ArrayLike, ...] | None = None,
        orbital: jax.Array | None = None,
    ) -> jax.Array:
        """Evaluate projected determinants. Pass reference only to model.init."""
        mode = self.sector.vir(x) if self.is_hole else x
        if orbital is not None:
            return self.determinant(mode, orbital)

        seed = None
        if reference is not None and self.is_initializing():
            blocks = []
            for c, n in zip(reference, self.sector.n_fermions, strict=True):
                if jnp.iscomplexobj(c) and not self.is_complex:
                    raise ValueError("complex references require a complex model")
                c = jnp.asarray(c, dtype=self.param_dtype)
                if c.shape != (self.n_sites, n):
                    raise ValueError(f"expected orbital shape {(self.n_sites, n)}")
                if self.is_hole:
                    c = jnp.linalg.qr(c, mode="complete")[0][:, n:].conj()
                blocks.append(c.T)
            seed = jnp.concatenate(blocks) if self.mixed else jsp.linalg.block_diag(*blocks)
        return self.determinant(mode, self.orbitals(mode, seed))

    def determinant(self, mode: jax.Array, orbital: jax.Array) -> jax.Array:
        """Evaluate the projected log amplitude in particle or complementary mode order."""
        proj = self.coeff[None]
        if self.is_hole:
            n = self.n_rows
            exponent = n * (2 * self.sector.n_modes - n - 1) // 2 - mode.sum(axis=-1)
            proj *= (1 - 2 * (exponent & 1))[:, None]

        sites = mode - self.site_offset
        if self.reduced or self.min_single:
            rows = jnp.arange(len(mode))[:, None]
            counts = jnp.zeros((len(mode), self.n_sites), jnp.int32)
            single = counts.at[rows, sites].add(1) == 1

        sites = sites[:, self.rows]
        columns = sites[:, None]
        if orbital.ndim == 2:
            orbital = orbital[None, None]
            if self.column_map is not None:
                columns = jnp.asarray(self.column_map)[:, sites].swapaxes(0, 1)

        logfactor = 0
        if self.schur is None:
            full = jnp.take_along_axis(orbital, columns[..., None, :], axis=-1)
            if self.matrix is not None:
                full = full[:, self.image] * self.matrix
        else:
            n, m, rank = self.schur
            orbital = orbital[:, :, self.rows]
            major, minor = columns[..., :n], columns[..., n:]
            left = jnp.take_along_axis(orbital, major[..., None, :], axis=-1)
            d = jnp.take_along_axis(orbital[:, :, n:], minor[..., None, :], axis=-1)
            if self.reduced:
                # Shared sites give unit columns of D⁻¹CA⁻¹B. Drop matching rows and columns.
                _, keep = jax.lax.top_k(single[rows, sites[:, n:]], rank)
                minor = jnp.take_along_axis(minor, keep[:, None, :], axis=-1)
            b = jnp.take_along_axis(orbital[:, :, :n], minor[..., None, :], axis=-1)

            # Flatten batch axes so solve and slogdet share each LU factorization.
            batch = left.shape[:2]
            left = left.reshape(-1, self.n_rows, n)
            a, c = left[:, :n], left[:, n:]
            sign, logfactor = jnp.linalg.slogdet(a)
            correction = c @ jnp.linalg.solve(a, b.reshape(-1, n, rank))
            if self.reduced:
                d = d.reshape(-1, m, m)
                phase, logabs = jnp.linalg.slogdet(d)
                sign *= phase
                logfactor += logabs
                correction = jnp.linalg.solve(d, correction).reshape(*batch, m, rank)
                correction = jnp.take_along_axis(correction, keep[:, None, :, None], axis=-2)
                direct = jnp.eye(rank, dtype=orbital.dtype)
            else:
                correction = correction.reshape(*batch, m, m)
                direct = d[:, self.image]

            proj *= sign.reshape(batch)[:, self.image]
            logfactor = logfactor.reshape(batch)[:, self.image]
            full = self.direct * direct - self.cross * correction[:, self.image]

        phase, logabs = jnp.linalg.slogdet(full)
        phase *= proj
        logabs += logfactor
        dtype = jnp.result_type(complex)
        if not self.mixed and len(self.coeff) == 1:
            return logabs[:, 0] + jnp.log(phase[:, 0].astype(dtype))
        if not self.is_complex:
            value, sign = jsp.special.logsumexp(logabs, b=phase, axis=1, return_sign=True)
            logpsi = jax.lax.complex(value, jnp.where(sign < 0, np.pi, 0).astype(value.dtype))
        else:
            logpsi = jsp.special.logsumexp(logabs.astype(dtype), b=phase, axis=1)
        if self.min_single:
            # Only singly occupied sites carry spin.
            logpsi = jnp.where(single.sum(axis=1) >= self.min_single, logpsi, -jnp.inf)
        return logpsi


class Backflow(Slater):
    """A Slater determinant whose orbitals depend on the configuration.

    `width` sets the hidden layer sizes, with one layer of 256 units by default.
    Supply an elementwise `activation` for nonlinear backflow. With `None`,
    evaluation combines the linear factors.

    The network runs in `dtype`. Parameters and determinants use JAX's
    default precision. The remaining options follow `Slater`.
    """

    width: int | tuple[int, ...] = (256,)
    activation: Callable | None = None

    @nn.compact
    def orbitals(
        self,
        mode: jax.Array,
        seed: jax.Array | None = None,
        *,
        tangent_dtype: DTypeLike | None = None,
    ) -> jax.Array | tuple[jax.Array, list]:
        """Map occupied modes to orbital fields. MinSR also records layer inputs and pullbacks."""
        if self.n_images != 1:
            raise ValueError("Backflow supports internal projection only")
        width = (self.width,) if isinstance(self.width, int) else self.width
        sizes = (self.n_inputs, *width, int(np.prod(self.orbital_shape)))
        linear = self.activation is None
        record = tangent_dtype is not None
        rows = jnp.arange(len(mode))[:, None]
        counts = jnp.zeros((len(mode), self.n_inputs), jnp.int32)
        h = counts.at[rows, mode + self.input_offset].add(1).astype(self.dtype)

        if seed is None and self.is_initializing():
            modes = self.sector.reference()[0]
            if self.is_hole:
                modes = np.setdiff1d(np.arange(self.sector.n_modes), modes)
            n_cols = self.orbital_shape[1]
            seed = jax.nn.one_hot(modes % n_cols, n_cols, dtype=self.param_dtype)

        def initialize(key: jax.Array, i: int) -> jax.Array:
            n_in, n_out = sizes[i : i + 2]
            value = jax.random.normal(key, (n_out, n_in), self.param_dtype)
            output = i == len(sizes) - 2
            if not linear:
                value *= self.init_scale if output else n_in**-0.5
                bias = seed if output and seed is not None else jnp.zeros(n_out, value.dtype)
                value = jnp.column_stack((value, bias.ravel()))
            elif output:
                value *= self.init_scale * (self.n_inputs / n_in) ** 0.5
                if seed is not None:
                    if i:
                        value = value.at[:, 0].add(seed.ravel())
                    else:
                        value += seed.reshape(-1, 1) / self.n_rows
            else:
                # The fixed occupation sum carries the reference through the first channel.
                value *= n_in**-0.5
                value = value.at[0].set(1 / self.n_rows if i == 0 else 0)
                if i:
                    value = value.at[0, 0].set(1)
            if self.is_complex:
                return value.view(value.real.dtype).reshape(*value.shape, 2)
            return value

        layers = []
        kernel = None
        for i in range(len(sizes) - 1):
            weight = self.param(f"T{i}", initialize, i)
            if self.is_complex:
                weight = jax.lax.complex(weight[..., 0], weight[..., 1])
            weight = weight.astype(self.dtype)
            if linear and not record:
                kernel = weight if kernel is None else weight @ kernel
                continue

            pullback = None
            if i and not linear:
                if record:
                    h, pullback = jax.vjp(self.activation, h)
                else:
                    h = self.activation(h)
            if record:
                layers.append((i, h.astype(tangent_dtype), weight, pullback))
            h = h @ weight.T if linear else h @ weight[:, :-1].T + weight[:, -1]

        if kernel is not None:
            h = h @ kernel.T
        h = h.astype(self.param_dtype)
        if record:
            return h, layers
        return h.reshape((len(mode), 1) + self.orbital_shape)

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
        linear = self.activation is None
        target = jnp.promote_types(dtype, jnp.complex64) if n_coords == 2 else dtype
        module = self.bind({"params": params})
        mode = self.sector.vir(x) if module.is_hole else x
        h, layers = module.orbitals(mode, tangent_dtype=target)

        def logabs(orbital: jax.Array, mode: jax.Array) -> jax.Array:
            value = module.determinant(mode, orbital.reshape((len(mode), 1) + module.orbital_shape))
            return value.sum().real

        adjoint, _ = batch.apply(jax.grad(logabs), h, mode, size=backward)
        # The log determinant is holomorphic in the orbital entries away from nodes.
        adjoint = adjoint[:, None] if n_coords == 1 else jnp.stack((adjoint, -1j * adjoint), axis=1)
        adjoint = adjoint.astype(self.dtype)
        scale = sqrtw.astype(dtype)[:, None, None]
        n = len(x) * n_coords
        gram = jnp.zeros((len(x), n_coords, len(x), n_coords), dtype=dtype)
        terms = {}
        for i, h, weight, pullback in reversed(layers):
            overlap = h @ h.conj().T
            if not linear:
                overlap += 1  # Bias contribution.
            weighted = adjoint.astype(target) * scale
            terms[f"T{i}"] = h, weighted
            flat = weighted.reshape(n, -1)
            tangent = flat @ flat.conj().T
            gram += (tangent.reshape(gram.shape) * overlap[:, None, :, None]).real
            if pullback is not None:
                adjoint = adjoint @ weight[:, :-1]
                (adjoint,) = jax.vmap(pullback, in_axes=1, out_axes=1)(adjoint)
            elif i:
                adjoint = adjoint @ weight

        def jvp(tangent: Any) -> jax.Array:
            result = 0
            for name, (h, a) in terms.items():
                delta = tangent[name]
                if n_coords == 2:
                    delta = jax.lax.complex(delta[..., 0], delta[..., 1])
                delta = delta.astype(target)
                dh = h @ delta.T if linear else h @ delta[:, :-1].T + delta[:, -1]
                result += jnp.einsum("nci,ni->nc", a, dh).real
            return result.reshape(-1)

        return gram.reshape(n, n), jvp
