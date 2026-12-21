from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from fvmc import VMC, VState
from fvmc.model import Backflow
from fvmc.operator import Coulomb
from fvmc.optimizer import minsr
from fvmc.sampler import MCSampler
from fvmc.utils.slater import slater_sample, suhf

jax.config.update("jax_enable_x64", True)

spin = 0
folder = Path(__file__).parent if "__file__" in globals() else Path("examples")
ham = Coulomb.pyscf(folder / "fe2s2.FCIDUMP", eps=1e-2)
sector = ham.sector

# Start with opposite local moments on Fe1 (2–6) and Fe2 (13–17).
orbitals = np.eye(20)
up = np.delete(orbitals, np.s_[13:18], axis=1)
down = np.delete(orbitals, np.s_[2:7], axis=1)
ca, cb = suhf(ham, up, down, spin=spin)

sample_key, init_key, chain_key = jax.random.split(jax.random.key(0), 3)
x = slater_sample(sector, ca, cb, n_samples=4096, key=sample_key, spin=spin)
model = Backflow(sector, width=(256,), activation=jax.nn.silu, spin=spin, dtype=jnp.float32)
state = VState.init(model, x, key=init_key, reference=(ca, cb))

sampler = MCSampler.init(
    ham, state, key=chain_key, x=x, alpha=None, beta=0.5, thermal_steps=1024, discard_steps=16
)
optimizer = minsr(optax.sgd(0.03))

path = f"runs/fe2s2/S{spin}"
vmc = VMC.init(state, ham, sampler, optimizer)
vmc.run(1000, path=path)
