import jax
import jax.numpy as jnp
import numpy as np
import optax
from scipy.sparse.linalg import eigsh

from fvmc import VMC, VState
from fvmc.hilbert import SpinSector
from fvmc.lattice import grid
from fvmc.model import Jastrow
from fvmc.operator import SpinHamiltonian
from fvmc.optimizer import minsr
from fvmc.sampler import ExactSampler

jax.config.update("jax_enable_x64", True)

ring = grid(10, pbc=True)
sector = SpinSector(ring.n_sites)

# Convert Pauli operators to spin operators (S = sigma / 2).
exchange = np.zeros((len(ring.bond), 3, 3))
exchange[:, 2, 2] = -4
field = np.tile([-2.0, 0.0, 0.0], (ring.n_sites, 1))
ham = SpinHamiltonian(sector, ring.bond, j=exchange, field=field)

model = Jastrow(dtype=jnp.float32)
path = "runs/exact/jastrow"

x = sector.enumerate()
state = VState.init(model, x, key=jax.random.key(0))
sampler = ExactSampler(x)

optimizer = optax.chain(minsr(), optax.scale_by_learning_rate(0.03))
vmc = VMC.init(state, ham, sampler, optimizer)
vmc.run(1000, path=path)

energy = eigsh(ham.matrix(x), k=1, which="SA", return_eigenvectors=False)[0]
print("Exact ground-state energy per site:", energy / ring.n_sites)
