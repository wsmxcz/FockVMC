from __future__ import annotations

from dataclasses import dataclass
from math import sqrt

import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True, slots=True)
class Graph:
    """A lattice of `n_sites` sites numbered from zero.

    Each row of `bond` gives two endpoints. Optional `coords` gives one
    coordinate vector per site in the same order as the configurations.
    """

    n_sites: int
    bond: np.ndarray
    coords: np.ndarray | None = None

    def __post_init__(self) -> None:
        bond = np.array(self.bond, dtype=np.int32, order="C", copy=True).reshape(-1, 2)
        if self.n_sites <= 0:
            raise ValueError("n_sites must be positive")
        if bond.size and (
            bond.min() < 0 or bond.max() >= self.n_sites or np.any(bond[:, 0] == bond[:, 1])
        ):
            raise ValueError("bonds must join distinct sites in the graph")
        bond.flags.writeable = False
        object.__setattr__(self, "bond", bond)
        if self.coords is not None:
            coords = np.array(self.coords, dtype=np.float64, order="C", copy=True)
            if coords.ndim != 2 or coords.shape[0] != self.n_sites:
                raise ValueError("coords must have one row per site")
            coords.flags.writeable = False
            object.__setattr__(self, "coords", coords)


def grid(shape: int | tuple[int, ...], pbc: bool | tuple[bool, ...] = False) -> Graph:
    """Build a hypercubic grid with open or periodic boundaries along each axis."""
    shape = (shape,) if isinstance(shape, int) else tuple(shape)
    links = np.pad(np.eye(len(shape), dtype=np.int32), ((0, 0), (2, 0)))
    cell, bond = cell_bonds(shape, pbc, 1, links)
    return Graph(len(cell), bond, cell)


def cell_bonds(
    shape: tuple[int, ...],
    pbc: bool | tuple[bool, ...],
    n_sub: int,
    links: ArrayLike,
) -> tuple[np.ndarray, np.ndarray]:
    """Translate unit-cell links (source, target, *offset) and merge periodic images."""
    dim = len(shape)
    pbc = (pbc,) * dim if isinstance(pbc, bool) else pbc
    if not dim or min(shape) <= 0 or len(pbc) != dim:
        raise ValueError("shape and pbc must have matching positive dimensions")
    link = np.asarray(links, dtype=np.int32)
    if link.shape[1] != dim + 2:
        raise ValueError("expected one offset per lattice dimension")
    cell = np.indices(shape, dtype=np.int32).reshape(dim, -1).T
    neighbor = cell[:, None] + link[:, 2:]
    valid = np.all(pbc | ((neighbor >= 0) & (neighbor < shape)), axis=-1)
    target = np.ravel_multi_index(np.moveaxis(neighbor, -1, 0), shape, mode="wrap")
    i = n_sub * np.arange(len(cell))[:, None] + link[:, 0]
    j = n_sub * target + link[:, 1]
    bond = np.stack((i, j), axis=-1)[valid & (i != j)]
    _, first = np.unique(np.sort(bond, axis=1), axis=0, return_index=True)
    return cell, bond[np.sort(first)]


def triangular(shape: tuple[int, int], pbc: bool | tuple[bool, bool] = False) -> Graph:
    """Build a triangular lattice with one site per unit cell."""
    links = ((0, 0, 1, 0), (0, 0, 0, 1), (0, 0, 1, -1))
    cell, bond = cell_bonds(shape, pbc, 1, links)
    coords = cell @ np.array(((1.0, 0.0), (0.5, 0.5 * sqrt(3.0))))
    return Graph(len(cell), bond, coords)


def honeycomb(shape: tuple[int, int], pbc: bool | tuple[bool, bool] = False) -> Graph:
    """Build a honeycomb lattice with two sites per unit cell."""
    links = ((0, 1, 0, 0), (0, 1, -1, 0), (0, 1, 0, -1))
    cell, bond = cell_bonds(shape, pbc, 2, links)
    base = cell @ np.array(((0.5 * sqrt(3.0), 1.5), (-0.5 * sqrt(3.0), 1.5)))
    coords = (base[:, None] + np.array(((0.0, 0.0), (0.0, 1.0)))).reshape(-1, 2)
    return Graph(len(coords), bond, coords)


def kagome(shape: tuple[int, int], pbc: bool | tuple[bool, bool] = False) -> Graph:
    """Build a kagome lattice with three sites per unit cell."""
    links = (
        (0, 1, 0, 0),
        (0, 2, 0, 0),
        (1, 2, 0, 0),
        (0, 1, -1, 0),
        (0, 2, 0, -1),
        (1, 2, 1, -1),
    )
    cell, bond = cell_bonds(shape, pbc, 3, links)
    base = cell @ np.array(((1.0, 0.0), (0.5, 0.5 * sqrt(3.0))))
    sub = np.array(((0.0, 0.0), (0.5, 0.0), (0.25, 0.25 * sqrt(3.0))))
    coords = (base[:, None] + sub).reshape(-1, 2)
    return Graph(len(coords), bond, coords)
