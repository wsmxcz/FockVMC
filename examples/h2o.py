from pathlib import Path

import jax
import numpy as np
import optax
from pyscf import gto, scf

from fvmc import VMC, VState, expect
from fvmc.model import Backflow
from fvmc.operator import Coulomb
from fvmc.optimizer import minsr
from fvmc.sampler import HamSampler
from fvmc.utils import Logger

jax.config.update("jax_enable_x64", True)
path = Path("runs/h2o")

# Build the H2O Hamiltonian in the RHF orbital basis.
mol = gto.M(
    atom="""
    O  0.000   0.000  0.000
    H  0.000  -0.757  0.587
    H  0.000   0.757  0.587
    """,
    basis="sto-3g",
    symmetry="C2v",
    unit="Angstrom",
    verbose=0,
)
mf = scf.RHF(mol).run()
ham = Coulomb.pyscf(mf)
sector = ham.sector

# Start all chains from the closed-shell RHF determinant.
occ = np.eye(mf.mo_occ.size)[:, mf.mo_occ > 0]
x = sector.reference(1024)
init_key, chain_key = jax.random.split(jax.random.key(0))
model = Backflow(sector, spin=0, init_scale=1.0e-2)
state = VState.init(model, x, key=init_key, reference=(occ, occ))
sampler = HamSampler.init(ham, state, key=chain_key, x=x)

optimizer = optax.chain(
    minsr(),
    optax.scale_by_learning_rate(3.0e-2),
)
vmc = VMC.init(state, ham, sampler, optimizer)
vmc.run(500, path=path, every=500)

# Estimate the final energy and variance on a fresh sample.
estimates = expect(state, sampler, vmc.ops, step=vmc.n_steps)
Logger(path / "analysis.jsonl").write(estimates)
Logger(path / "history.jsonl").plot("energy", file=path / "energy.pdf")
