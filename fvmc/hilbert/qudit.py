from __future__ import annotations

from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np

from ..utils import tree


@tree.register(dynamic=("count",), static=("n_sites", "dim", "n_sum", "shape"))
@dataclass(frozen=True, slots=True, eq=False)
class QuditSector:
    """Local levels from zero through `dim - 1`. Set `n_sum` to fix the sum of level indices."""

    n_sites: int
    dim: int
    n_sum: int | None = None
    shape: tuple[int] = field(init=False)
    count: jax.Array | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.n_sites <= 0 or self.dim <= 1:
            raise ValueError("n_sites must be positive and dim must exceed one")
        object.__setattr__(self, "shape", (self.n_sites,))
        if self.n_sum is None:
            return
        maximum = self.n_sites * (self.dim - 1)
        if not 0 <= self.n_sum <= maximum:
            raise ValueError("fixed sum is outside the local basis")

        # Count completions for the smaller of the particle and hole totals.
        n = min(self.n_sum, maximum - self.n_sum)
        count = np.zeros((self.n_sites + 1, n + 1))
        count[0, 0] = 1
        kernel = np.ones(min(self.dim, n + 1))
        for site in range(1, self.n_sites + 1):
            count[site] = np.convolve(count[site - 1], kernel)[: n + 1]
            count[site] /= count[site].max()
        object.__setattr__(self, "count", jax.device_put(count))

    def reference(self, n_samples: int = 1) -> np.ndarray:
        """Repeat a configuration with the prescribed sum, or all zeros for a free sum."""
        q, r = divmod(self.n_sum or 0, self.n_sites)
        x = np.full((n_samples, self.n_sites), q, dtype=np.int32)
        x[:, :r] += 1
        return x

    @jax.jit(static_argnames="n_samples")
    def random(self, n_samples: int, *, key: jax.Array) -> jax.Array:
        """Draw uniformly from the sector, conditioning each level on the remaining sum."""
        if self.n_sum is None:
            return jax.random.randint(key, (n_samples, self.n_sites), 0, self.dim, dtype=jnp.int32)
        n_sites, n_max, count = self.n_sites, self.dim - 1, self.count
        n_sum = count.shape[1] - 1
        occ = jnp.arange(min(n_max, n_sum) + 1, dtype=jnp.int32)
        remain = jnp.full(n_samples, n_sum, dtype=jnp.int32)

        def draw(
            carry: tuple[jax.Array, jax.Array], site: jax.Array
        ) -> tuple[tuple[jax.Array, jax.Array], jax.Array]:
            key, remain = carry
            left = remain[:, None] - occ
            mass = count[n_sites - site - 1, jnp.maximum(left, 0)]
            mass *= left >= 0
            cumw = jnp.cumsum(mass, axis=1)
            key, draw_key = jax.random.split(key)
            u = jax.random.uniform(draw_key, (n_samples,), dtype=cumw.dtype)
            d = cumw[:, -1]
            u = jnp.minimum(u * d, jnp.nextafter(d, 0))
            value = jnp.sum(cumw <= u[:, None], axis=1, dtype=jnp.int32)
            return (key, remain - value), value

        _, x = jax.lax.scan(draw, (key, remain), jnp.arange(n_sites))
        return x.T if self.n_sum == n_sum else n_max - x.T

    def enumerate(self) -> np.ndarray:
        """Enumerate canonical configurations in lexicographic order."""
        n_sites, dim, total = self.n_sites, self.dim, self.n_sum
        if total is None:
            x = np.empty((dim**n_sites, n_sites), dtype=np.int32)
            index = np.arange(len(x))
            for site in reversed(range(n_sites)):
                index, x[:, site] = np.divmod(index, dim)
            return x

        n_max = dim - 1
        x = np.empty((1, 0), dtype=np.int32)
        remain = np.array([total], dtype=np.int32)
        for site in range(n_sites):
            low = np.maximum(0, remain - (n_sites - site - 1) * n_max)
            high = np.minimum(n_max, remain)
            count = high - low + 1
            start = np.cumsum(count, dtype=np.int32) - count
            occ = (
                np.repeat(low, count)
                + np.arange(count.sum(), dtype=np.int32)
                - np.repeat(start, count)
            )
            x = np.column_stack((np.repeat(x, count, axis=0), occ))
            remain = np.repeat(remain, count) - occ
        return x

    @jax.jit
    def excite(self, x: jax.Array, pos: jax.Array, val: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Apply site replacements with unit sign, dropping padding at n_sites."""
        rows = jnp.arange(len(x), dtype=jnp.int32)
        return x.at[rows[:, None], pos].set(val, mode="drop"), jnp.ones_like(rows)

    @jax.jit
    def propose(self, key: jax.Array, x: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Propose a change of level or a transfer of one unit at fixed sum.

        Pass one random key per row. The result contains the updated keys,
        proposed configurations and a zero log proposal ratio.
        """
        n_configs, n_sites = x.shape
        idx = jnp.arange(n_configs, dtype=jnp.int32)
        key, site_key, step_key = jax.vmap(lambda k: jax.random.split(k, 3), out_axes=1)(key)
        i = jax.vmap(lambda k: jax.random.randint(k, (), 0, n_sites, dtype=jnp.int32))(site_key)
        if self.n_sum is None:
            step = jax.vmap(lambda k: jax.random.randint(k, (), 1, self.dim, dtype=jnp.int32))(
                step_key
            )
            y = x.at[idx, i].set((x[idx, i] + step) % self.dim)
        elif n_sites == 1:
            y = x
        else:
            shift = jax.vmap(lambda k: jax.random.randint(k, (), 1, n_sites, dtype=jnp.int32))(
                step_key
            )
            j = (i + shift) % n_sites
            valid = (x[idx, i] > 0) & (x[idx, j] < self.dim - 1)
            site = jnp.stack((i, j), axis=-1)
            delta = valid[:, None] * jnp.asarray((-1, 1), dtype=x.dtype)
            y = x.at[idx[:, None], site].add(delta, unique_indices=True)
        return key, y, jnp.zeros(n_configs)


@tree.register(dynamic=("count",), static=("n_sites", "dim", "n_sum", "shape", "spin", "total"))
@dataclass(frozen=True, slots=True, eq=False, init=False)
class SpinSector(QuditSector):
    """A spin of magnitude `spin` at each site. Set `total` to fix total Sᶻ.

    The local index is `m + spin`, so a spin-½ site uses 0 for down and 1 for up.
    """

    spin: float
    total: float | None

    def __init__(self, n_sites: int, spin: float = 0.5, total: float | None = None):
        two_s = round(2 * spin)
        if spin <= 0 or abs(2 * spin - two_s) > 1e-12:
            raise ValueError("spin must be a positive integer or half-integer")
        n_sum = None if total is None else round(total + n_sites * spin)
        if total is not None and abs(total + n_sites * spin - n_sum) > 1e-12:
            raise ValueError("total is incompatible with the spin sector")
        QuditSector.__init__(self, n_sites, two_s + 1, n_sum)
        object.__setattr__(self, "spin", spin)
        object.__setattr__(self, "total", total)


@tree.register(dynamic=("count",), static=("n_sites", "dim", "n_sum", "shape"))
@dataclass(frozen=True, slots=True, eq=False, init=False)
class BosonSector(QuditSector):
    """Local occupations from zero through `n_max`. Set `n_bosons` to fix their sum."""

    def __init__(self, n_sites: int, n_max: int, n_bosons: int | None = None):
        QuditSector.__init__(self, n_sites, n_max + 1, n_bosons)

    @property
    def n_max(self) -> int:
        return self.dim - 1

    @property
    def n_bosons(self) -> int | None:
        return self.n_sum

    @jax.jit
    def propose(self, key: jax.Array, x: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Transfer a boson at fixed number, otherwise create or remove one."""
        if self.n_sum is not None:
            return super(BosonSector, self).propose(key, x)
        key, site_key, step_key = jax.vmap(lambda k: jax.random.split(k, 3), out_axes=1)(key)
        site = jax.vmap(lambda k: jax.random.randint(k, (), 0, self.n_sites, dtype=jnp.int32))(
            site_key
        )
        idx = jnp.arange(len(x))
        delta = jnp.where(jax.vmap(jax.random.bernoulli)(step_key), 1, -1).astype(x.dtype)
        occ = x[idx, site] + delta
        y = x.at[idx, site].add(jnp.where((occ >= 0) & (occ < self.dim), delta, 0))
        return key, y, jnp.zeros(len(x))
