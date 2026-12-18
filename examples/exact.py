import jax
import optax
from pyscf import gto, scf

from fvmc import VMC, VState
from fvmc.model import Backflow
from fvmc.operator import Coulomb
from fvmc.optimizer import minsr
from fvmc.sampler import ExactSampler

jax.config.update("jax_enable_x64", True)

# Use RHF orbitals for stretched H2.
mol = gto.M(
    atom="H 0 0 0; H 0 0 2.00",
    basis="cc-pvdz",
    unit="Angstrom",
    verbose=0,
)
ham = Coulomb.pyscf(scf.RHF(mol).run())
sector = ham.sector

# Sum over all determinants in the fixed particle sector.
x = sector.enumerate()
model = Backflow(sector)
state = VState.init(model, x, key=jax.random.key(0))
sampler = ExactSampler(x)

optimizer = optax.chain(
    minsr(mu=0),
    optax.scale_by_learning_rate(3.0e-2),
)
vmc = VMC.init(state, ham, sampler, optimizer)
vmc.run(500, path="runs/exact", every=50)
