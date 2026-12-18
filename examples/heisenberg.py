from pathlib import Path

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
from fvmc.sampler import HamSampler
from fvmc.utils import Logger

jax.config.update("jax_enable_x64", True)
path = Path("runs/heisenberg")

# Count each diagonal bond once on the periodic J1-J2 square lattice.
shape = (4, 4)
j1, j2 = 1.0, 0.5
lattice = grid(shape, pbc=True)
sector = SpinSector(lattice.n_sites, total=0.0)
site = np.arange(lattice.n_sites).reshape(shape)
diagonals = np.vstack(
    [np.column_stack((site.ravel(), np.roll(site, (-1, d), axis=(0, 1)).ravel())) for d in (-1, 1)]
)
bond = np.vstack((lattice.bond, diagonals))
j = np.repeat([j1, j2], [len(lattice.bond), len(diagonals)])
ham = SpinHamiltonian(sector, bond, j)

# Alternate the two Néel configurations across 1024 chains.
sublattice = lattice.coords.sum(axis=1).astype(int) % 2 == 0
neel = sublattice.astype(np.int32)
x = np.tile([1 - neel, neel], (512, 1))

# Encode the Marshall sign in the visible RBM biases.
chain_key, init_key = jax.random.split(jax.random.key(0))
model = RBM(alpha=2)
state = VState.init(model, x, key=init_key)
visible = state.params["visible"]
state.params["visible"] = visible.at[sublattice, 1].set(-0.5 * jnp.pi)
sampler = HamSampler.init(ham, state, key=chain_key, x=x)

optimizer = optax.chain(
    minsr(),
    optax.scale_by_learning_rate(5.0e-2),
)
vmc = VMC.init(state, ham, sampler, optimizer)
vmc.run(500, path=path, every=50)

Logger(path / "history.jsonl").plot("energy", file=path / "energy.pdf")
