import jax
import jax.numpy as jnp
import numpy as np
from pyscf import fci, gto, mcscf, scf
from pyscf.tools import fcidump

from fvmc import Batch, VState
from fvmc.hilbert import BosonSector, FermionSector, QuditSector, SpinSector
from fvmc.model import RBM
from fvmc.operator import (
    S2,
    BoseHubbard,
    Coulomb,
    Hubbard,
    LocalOperator,
    SpinHamiltonian,
)


def test_lattice_hamiltonians():
    """Check exchange, hopping signs and spin normalization on small sectors."""
    flip = np.array([[0.0, 1.0], [1.0, 0.0]])
    cases = (
        (
            LocalOperator(QuditSector(2, 2), (([[0], [1]], flip),)),
            np.kron(flip, np.eye(2)) + np.kron(np.eye(2), flip),
        ),
        (
            SpinHamiltonian(SpinSector(2), [[0, 1]], 1.0),
            [[0.25, 0, 0, 0], [0, -0.25, 0.5, 0], [0, 0.5, -0.25, 0], [0, 0, 0, 0.25]],
        ),
        (
            BoseHubbard(BosonSector(2, 2, n_bosons=1), [[0, 1]], 1.0),
            [[0, -1], [-1, 0]],
        ),
        (
            Hubbard(FermionSector(3, (2,)), [[0, 2]]),
            [[0, 0, 1], [0, 0, 0], [1, 0, 0]],
        ),
        (
            S2(FermionSector(4, (1, 1))),
            [[0, 0, 0, 0], [0, 1, -1, 0], [0, -1, 1, 0], [0, 0, 0, 0]],
        ),
    )
    for ham, ref in cases:
        np.testing.assert_allclose(ham.matrix(ham.sector.enumerate()).toarray(), ref, atol=1e-12)


def test_coulomb(tmp_path):
    """Compare the molecular matrix and streamed action with PySCF FCI."""
    mol = gto.M(
        atom="H 0 0 -2.1; H 0 0 -0.7; H 0 0 0.7; H 0 0 2.1",
        basis="sto-3g",
        symmetry="D2h",
        verbose=0,
    )
    mf = scf.RHF(mol).run()
    cas = mcscf.CASCI(mf, 4, 4)
    h, e0 = cas.get_h1eff()
    eri = cas.get_h2eff()
    n = cas.ncas
    na, nb = cas.nelecas
    basis = FermionSector.pyscf(mf).enumerate()

    # Map occupied orbital tuples to PySCF bit-string addresses.
    a = fci.cistring.strs2addr(n, na, np.sum(1 << basis[:, :na], axis=1))
    b = fci.cistring.strs2addr(n, nb, np.sum(1 << (basis[:, na:] - n), axis=1))
    index = a * fci.cistring.num_strings(n, nb) + b
    _, matrix = fci.direct_spin1.pspace(h, eri, n, cas.nelecas, np=len(basis))
    ref = matrix[np.ix_(index, index)] + e0 * np.eye(len(basis))

    path = tmp_path / "FCIDUMP"
    fcidump.from_integrals(str(path), h, eri, n, na + nb, nuc=e0)
    for source in (mf, cas, path):
        ham = Coulomb.pyscf(source)
        np.testing.assert_allclose(ham.matrix(basis).toarray(), ref, atol=1e-10)

    sector = FermionSector.pyscf(mf, target="Ag")
    x = sector.enumerate()
    index = (x[:, None] == basis).all(axis=-1).argmax(axis=1)
    ham = Coulomb.pyscf(mf, sector=sector)
    state = VState.init(RBM(sector), x, key=jax.random.key(0))
    logpsi = state(x)
    (value, logscale), _, _ = ham.contract(state, jnp.asarray(x), logpsi, batch=Batch(conns=3))
    np.testing.assert_allclose(
        value[:, 0] * np.exp(logscale), ref[np.ix_(index, index)] @ np.exp(logpsi), atol=1e-10
    )


def test_semistochastic_coulomb():
    """Screen the proposal graph while preserving both moments of the full action."""
    sector = FermionSector(4, (1, 1))
    h = np.array([[0.0, 0.25], [0.25, 0.0]])
    eri = np.zeros((3, 3))
    eri[1, 1] = 1.0
    ham = Coulomb(sector, h, eri, eps=1.0)
    x = jnp.asarray(sector.reference(4096))
    state = VState.init(RBM(sector, alpha=0, dtype=float), x, key=jax.random.key(0))
    keys = jax.random.split(jax.random.key(1), len(x))
    (value, logscale), (degree, _), _ = ham.contract(state, x, state(x), key=keys, alpha=1.0)

    # Only the double survives screening. Both singles contribute to the action.
    np.testing.assert_allclose(degree, 1.0)
    action, noise = value.T * np.exp(logscale)
    np.testing.assert_allclose(action.mean(), 1.5, atol=0.06)
    np.testing.assert_allclose((action**2 - noise**2).mean(), 1.5**2, atol=0.2)
