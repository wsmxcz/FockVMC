from pathlib import Path

import jax
import numpy as np
import optax

from fvmc import VMC, VState
from fvmc.model import Backflow
from fvmc.operator import Coulomb
from fvmc.optimizer import minsr
from fvmc.sampler import HamSampler
from fvmc.utils import Logger
from fvmc.utils.slater import slater_sample, suhf

jax.config.update("jax_enable_x64", True)
path = Path("runs/fe2s2")

# Load the Fe2S2 active space (30 electrons in 20 orbitals).
fcidump = "fe2s2.FCIDUMP"
ham = Coulomb.pyscf(fcidump, eps=1.0e-2)
sector = ham.sector

# Occupy Fe1 (2–6) with alpha spin and Fe2 (13–17) with beta spin.
orbitals = np.eye(sector.n_modes // 2)
ca0 = np.delete(orbitals, np.s_[13:18], axis=1)
cb0 = np.delete(orbitals, np.s_[2:7], axis=1)
ca, cb = suhf(ham, ca0, cb0)

# Initialize both the chains and the singlet Backflow state from SUHF.
sample_key, init_key, chain_key = jax.random.split(jax.random.key(0), 3)
model = Backflow(sector, spin=0)
x = slater_sample(sector, ca, cb, n_samples=1024, key=sample_key)
state = VState.init(model, x, key=init_key, reference=(ca, cb))
sampler = HamSampler.init(ham, state, key=chain_key, x=x, thermal_steps=1024)

optimizer = optax.chain(
    minsr(),
    optax.scale_by_learning_rate(3.0e-2),
)
vmc = VMC.init(state, ham, sampler, optimizer)
vmc.run(500, path=path, every=500)

Logger(path / "history.jsonl").plot("energy", file=path / "energy.pdf")
