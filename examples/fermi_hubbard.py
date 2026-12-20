import jax
import jax.numpy as jnp
import numpy as np
import optax

from fvmc import VMC, VState
from fvmc.hilbert import FermionSector
from fvmc.lattice import grid
from fvmc.model import Backflow
from fvmc.operator import Hubbard
from fvmc.optimizer import minsr
from fvmc.sampler import MCSampler
from fvmc.utils.slater import slater_sample

jax.config.update("jax_enable_x64", True)

t, u = 1.0, 4.0
lattice = grid((4, 4), pbc=True)
n_sites = lattice.n_sites
sector = FermionSector(2 * n_sites, (7, 7))
ham = Hubbard(sector, lattice.bond, t=t, u=u)

# The staggered field enters only the initial orbitals.
hopping = np.zeros((n_sites, n_sites))
i, j = lattice.bond.T
hopping[i, j] = hopping[j, i] = -t
staggered = np.diag((-1.0) ** lattice.coords.sum(axis=1))
na, nb = sector.n_fermions
ca = np.linalg.eigh(hopping + staggered)[1][:, :na]
cb = np.linalg.eigh(hopping - staggered)[1][:, :nb]

sample_key, init_key, chain_key = jax.random.split(jax.random.key(0), 3)
model = Backflow(sector, width=(256,), activation=jax.nn.silu, spin=0, dtype=jnp.float32)
x = slater_sample(sector, ca, cb, n_samples=4096, key=sample_key)
state = VState.init(model, x, key=init_key, reference=(ca, cb))
sampler = MCSampler.init(sector, state, key=chain_key, x=x, discard_steps=16)

optimizer = optax.chain(minsr(), optax.scale_by_learning_rate(0.03))
vmc = VMC.init(state, ham, sampler, optimizer)
vmc.run(1000, path=f"runs/fermi_hubbard/U{u:g}")
