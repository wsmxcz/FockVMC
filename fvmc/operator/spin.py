from __future__ import annotations

import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike
from numpy.typing import DTypeLike

from ..hilbert import SpinSector
from ..utils import tree
from .base import Hamiltonian
from .local import LocalOperator


@tree.register(dynamic=("sector", "terms"))
class SpinHamiltonian(LocalOperator, Hamiltonian):
    """Bilinear spin interactions and local fields in Cartesian coordinates.

    A scalar `j` multiplies the spin dot product on every bond. Supply one
    coupling per bond or an array of shape `(n_bonds, 3, 3)` for anisotropic
    exchange. A scalar `field` adds `field * Sᶻ` at each site. Use an array of
    shape `(n_sites, 3)` for site-dependent vector fields.
    """

    __slots__ = ()

    def __init__(
        self,
        sector: SpinSector,
        bond: ArrayLike,
        j: ArrayLike,
        field: ArrayLike = 0.0,
        *,
        dtype: DTypeLike | None = None,
    ) -> None:
        real_dtype = jnp.result_type(dtype or float)
        complex_dtype = np.promote_types(real_dtype, np.complex64)
        bond = np.asarray(bond, dtype=np.int32, order="C").reshape(-1, 2)
        n_bonds = len(bond)
        j = np.asarray(j, dtype=complex_dtype if np.iscomplexobj(j) else real_dtype)
        if j.ndim == 0:
            j = np.full(n_bonds, j, dtype=j.dtype)
        if j.shape == (n_bonds,):
            j = j[:, None, None] * np.eye(3, dtype=j.dtype)
        if j.shape != (n_bonds, 3, 3):
            raise ValueError("j must be scalar, per-bond, or have shape (n_bonds, 3, 3)")

        field = np.asarray(field, dtype=complex_dtype if np.iscomplexobj(field) else real_dtype)
        if field.ndim == 0:
            z = np.zeros((sector.n_sites, 3), dtype=field.dtype)
            z[:, 2] = field
            field = z
        if field.shape != (sector.n_sites, 3):
            raise ValueError("field must be scalar or have shape (n_sites, 3)")

        # Local index k represents the magnetic quantum number m = k - S.
        dim = sector.dim
        local_x = np.arange(dim, dtype=np.int32)
        sz = local_x - sector.spin
        factor = np.sqrt(sector.spin * (sector.spin + 1.0) - sz[:-1] * (sz[:-1] + 1.0))
        op = np.zeros((3, dim, dim), dtype=complex_dtype)
        op[0, local_x[1:], local_x[:-1]] = 0.5 * factor
        op[0, local_x[:-1], local_x[1:]] = 0.5 * factor
        op[1, local_x[1:], local_x[:-1]] = -0.5j * factor
        op[1, local_x[:-1], local_x[1:]] = 0.5j * factor
        op[2, local_x, local_x] = sz
        site_h = np.einsum("na,aij->nij", field, op, optimize=True)
        pair_h = np.einsum("eab,aij,bkl->eikjl", j, op, op, optimize=True)
        pair_h = pair_h.reshape(n_bonds, dim * dim, dim * dim)

        if not np.any(site_h.imag):
            site_h = site_h.real
        if not np.any(pair_h.imag):
            pair_h = pair_h.real
        super().__init__(
            sector,
            ((np.arange(sector.n_sites)[:, None], site_h), (bond, pair_h)),
            dtype=real_dtype,
        )
