import jax
import jax.numpy as jnp
import numpy as np
import optax

from fvmc import VMC, VState
from fvmc.hilbert import SpinSector
from fvmc.lattice import grid
from fvmc.model import RBM
from fvmc.operator import SpinHamiltonian
from fvmc.optimizer import minsr
from fvmc.sampler import MCSampler

jax.config.update("jax_enable_x64", True)

shape = (4, 4)
j1, j2 = 1.0, 0.5
lattice = grid(shape, pbc=True)
sector = SpinSector(lattice.n_sites, total=0.0)

# Count each diagonal bond once across the periodic boundaries.
sites = np.arange(lattice.n_sites).reshape(shape)
neighbors = [np.roll(sites, (1, shift), axis=(0, 1)) for shift in (-1, 1)]
diagonals = np.column_stack((np.tile(sites.ravel(), 2), np.ravel(neighbors)))
bond = np.vstack((lattice.bond, diagonals))
exchange = np.repeat([j1, j2], [len(lattice.bond), len(diagonals)])
ham = SpinHamiltonian(sector, bond, exchange)

# Alternate the two Néel configurations across 4096 chains.
sublattice = lattice.coords.sum(axis=1) % 2 == 0
neel = sublattice.astype(np.int32)
x = np.tile([1 - neel, neel], (2048, 1))

# Encode the Marshall sign in the visible RBM biases.
chain_key, init_key = jax.random.split(jax.random.key(0))
model = RBM(alpha=2, dtype=jnp.complex64)
state = VState.init(model, x, key=init_key)
visible = state.params["visible"]
state.params["visible"] = visible.at[sublattice, 1].set(-0.5 * jnp.pi)

sampler = MCSampler.init(sector, state, key=chain_key, x=x, discard_steps=16)

optimizer = optax.chain(minsr(), optax.scale_by_learning_rate(0.03))
vmc = VMC.init(state, ham, sampler, optimizer)
vmc.run(1000, path=f"runs/heisenberg/J2-{j2:g}")
