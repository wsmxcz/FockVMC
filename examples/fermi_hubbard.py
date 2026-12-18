from pathlib import Path

import jax
import numpy as np
import optax

from fvmc import VMC, VState
from fvmc.hilbert import FermionSector
from fvmc.lattice import grid
from fvmc.model import Backflow
from fvmc.operator import Hubbard
from fvmc.optimizer import minsr
from fvmc.sampler import HamSampler
from fvmc.utils import Logger
from fvmc.utils.slater import slater_sample

jax.config.update("jax_enable_x64", True)
path = Path("runs/fermi_hubbard")

# Place seven fermions of each spin on a periodic square lattice.
lattice = grid((4, 4), pbc=True)
n_sites = lattice.n_sites
t, u = 1.0, 4.0
sector = FermionSector(2 * n_sites, (7, 7))
ham = Hubbard(sector, lattice.bond, t=t, u=u)

# Seed the two spin sectors with opposite staggered fields.
hopping = np.zeros((n_sites, n_sites))
i, j = lattice.bond.T
hopping[i, j] = hopping[j, i] = -t
staggered = np.diag((-1.0) ** lattice.coords.sum(axis=1))
na, nb = sector.n_fermions
ca = np.linalg.eigh(hopping + staggered)[1][:, :na]
cb = np.linalg.eigh(hopping - staggered)[1][:, :nb]

# Initialize the chains and Backflow orbitals from the staggered determinant.
sample_key, init_key, chain_key = jax.random.split(jax.random.key(0), 3)
model = Backflow(sector, spin=0)
x = slater_sample(sector, ca, cb, n_samples=4096, key=sample_key)
state = VState.init(model, x, key=init_key, reference=(ca, cb))
sampler = HamSampler.init(ham, state, key=chain_key, x=x)

optimizer = optax.chain(
    minsr(),
    optax.scale_by_learning_rate(3.0e-2),
)
vmc = VMC.init(state, ham, sampler, optimizer)
vmc.run(500, path=path, every=500)

Logger(path / "history.jsonl").plot("energy", file=path / "energy.pdf")
