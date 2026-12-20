import jax
import jax.numpy as jnp
import numpy as np
import optax
from pyscf import gto, scf

from fvmc import VMC, VState
from fvmc.hilbert import FermionSector
from fvmc.model import Backflow
from fvmc.operator import Coulomb
from fvmc.optimizer import minsr
from fvmc.sampler import HamSampler

jax.config.update("jax_enable_x64", True)

mol = gto.M(
    atom="""
    O  0.000   0.000  0.000
    H  0.000  -0.757  0.587
    H  0.000   0.757  0.587
    """,
    basis="6-31g",
    symmetry="C2v",
    unit="Angstrom",
    verbose=0,
)
mf = scf.RHF(mol).run()
sector = FermionSector.pyscf(mf, target="A1")
ham = Coulomb.pyscf(mf, sector=sector)

# Start all chains from the closed-shell RHF determinant.
occ = np.eye(mf.mo_occ.size)[:, mf.mo_occ > 0]
x = sector.reference(4096)
init_key, chain_key = jax.random.split(jax.random.key(0))
model = Backflow(sector, width=(256,), activation=jax.nn.silu, spin=0, dtype=jnp.float32)
state = VState.init(model, x, key=init_key, reference=(occ, occ))
sampler = HamSampler.init(ham, state, key=chain_key, x=x, discard_steps=16)
path = "runs/h2o/ham"

optimizer = optax.chain(minsr(), optax.scale_by_learning_rate(0.03))
vmc = VMC.init(state, ham, sampler, optimizer)
vmc.run(1000, path=path)
