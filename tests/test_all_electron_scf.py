"""All-electron reference guards, field signs and independent Coulomb controls."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from npft.scf import all_electron as scf

pytest.importorskip("pyscf")
pytest.importorskip("scf_traces.all_electron")
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def _basis():
    from npft.data.gaussian import ArchiveGaussianBasis

    shells = {
        1: ((0, 1.2), (0, 0.2), (1, 0.35)),
        6: ((0, 3200.0), (0, 1.5), (0, 0.18), (1, 0.6), (2, 0.45)),
    }
    return ArchiveGaussianBasis([SimpleNamespace(trace=SimpleNamespace(shells=shells))])


def test_electrostatic_force_change_matches_energy_differences():
    from pyscf import gto

    from npft.scf.all_electron.response import electrostatic_change

    b = _basis()
    xyz = np.array([[0.1, -0.2, 0.4], [1.4, 0.3, 0.75]])
    zs = (1, 1)
    aux = b.pyscf_molecule(zs, xyz)
    q = np.tile(b.charges[1], 2)
    density = np.random.default_rng(43).normal(size=(2, aux.nao)) * 0.1
    field = np.array([0.003, -0.001, 0.002])
    actual = electrostatic_change(aux, aux, q, field, density)

    def energy_change(coords):
        displaced = b.pyscf_molecule(zs, coords)
        j = displaced.intor_symmetric("int2c2e")
        v = -gto.intor_cross("int2c2e", displaced, gto.fakemol_for_charges(coords)) @ zs
        sample = SimpleNamespace(species=zs, trace=SimpleNamespace(coordinates_bohr=coords))
        r = b.dipole_integrals(sample) + q[:, None] * coords.mean(0)
        hartree = 0.5 * ((density @ j) * density).sum(1)
        external = (density[1] - density[0]) @ v + (density[1] @ r - zs @ coords) @ field
        return hartree[1] - hartree[0] + external

    for i, j in np.ndindex(xyz.shape):
        step = np.zeros_like(xyz)
        step[i, j] = h = 1e-5
        expected = (energy_change(xyz - step) - energy_change(xyz + step)) / (2 * h)
        assert actual[i, j] == pytest.approx(expected, abs=1e-8)


def _gpu():
    pytest.importorskip("gpu4pyscf")
    cp = pytest.importorskip("cupy")
    return cp.cuda.Stream.from_external(torch.cuda.current_stream())


@cuda
def test_point_probes_and_external_field():
    from pyscf.grad.rhf import grad_nuc
    from scf_traces.all_electron import nuclear_moments

    with _gpu():
        from npft.scf.all_electron.electrostatics import Coulomb

        # Interleaved indices, out-of-cutoff pairs and translated geometry.
        xyz = np.array([[0.4, 0.5, -0.5], [32.0, 0.8, -0.1], [2.5, 1.0, -0.3]])
        zs = (6, 1, 1)
        field = np.array([0.002, -0.003, 0.001])
        b = _basis()
        aux = b.pyscf_molecule(zs, xyz)
        c = np.random.default_rng(31).normal(size=aux.nao) * 0.03
        op = Coulomb(aux, b, field, 16.0)
        x = torch.tensor(c, device="cuda")
        v, energy = op(x)
        # Analytic field integrals of translated s and p functions.
        field_m = np.zeros(aux.nao)
        loc = aux.ao_loc_nr()
        for i in range(aux.nbas):
            (alpha,) = aux.bas_exp(i)
            if aux.bas_angular(i) == 0:
                q = (2 * np.pi / alpha) ** 0.75
                field_m[loc[i]] = q * (xyz[aux.bas_atom(i)] @ field)
            elif aux.bas_angular(i) == 1:
                field_m[loc[i] : loc[i + 1]] = (2 * np.pi / alpha) ** 0.75 * field / np.sqrt(alpha)
        h = aux.intor_symmetric("int2c2e") @ c
        np.testing.assert_allclose(v.cpu(), h + nuclear_moments(aux, aux) + field_m, atol=2e-7, rtol=0)
        assert energy.item() == pytest.approx(0.5 * (c @ h), abs=1e-8, rel=0)
        assert op.ion.item() == pytest.approx(aux.energy_nuc() - np.array(zs) @ xyz @ field, abs=1e-8, rel=0)
        sample = SimpleNamespace(species=zs, trace=SimpleNamespace(coordinates_bohr=xyz))
        force = (c @ b.electronic_force_integrals(sample)).reshape(-1, 3)
        force += np.outer(zs, field) - grad_nuc(aux)
        np.testing.assert_allclose(op.forces(x).cpu(), force, atol=3e-8, rtol=0)


class ConstantBand(torch.nn.Module):
    """The restored gauge alone fixes the charge and the output density."""

    def __init__(self):
        super().__init__()
        self.offset = torch.nn.Parameter(torch.tensor(-0.2, dtype=torch.float64))

    def forward(self, positions, numbers, projected, populations, *, atom_counts):
        return self.offset * populations


@cuda
@pytest.mark.parametrize("charge,spin", [(0, 0), (1, 1)])
def test_scf_spin_field_and_convergence(charge, spin):
    with _gpu():
        basis = _basis().cuda()
        model = ConstantBand().cuda().eval()
        mol = scf.make_molecule("H 0 0 0; H 1.4 0 0", unit="Bohr", charge=charge, spin=spin)
        with pytest.raises(ValueError, match="three finite"):
            scf.run_scf(mol, model, basis, field_au=(0.0, 0.0, np.nan))
        events = []
        diag = {}
        with torch.inference_mode():
            (r,) = scf.run_scf_batch(
                [mol],
                model,
                basis,
                grid_level=0,
                diagnostics=diag,
                callback=lambda i, c: events.append((i, c.index)),
            )
        assert r.converged and r.total_cycles == 3
        assert r.force_method == "hellmann-feynman" and r.zero_field_history is None
        zero = scf.run_scf(mol, model, basis, grid_level=0, force_method="response")
        assert zero.force_method == "hellmann-feynman" and zero.zero_field_history is None
        np.testing.assert_allclose(zero.forces_ha_bohr, r.forces_ha_bohr, atol=1e-10)
        assert events == [(0, 1), (0, 2), (0, 3)]
        assert diag["molecules"][0]["radial_cache_bytes"] > 0
        q = np.tile(basis.charges[1], 2)
        np.testing.assert_allclose(r.density_coefficients @ q, mol.nelec, atol=1e-10)
        e = np.array([0.002, -0.001, 0.005])
        y = scf.run_scf(mol, model, basis, grid_level=0, field_au=e, radial_cache=False, force_method="hf")
        assert y.converged and y.force_method == "hellmann-feynman" and y.zero_field_history is None
        # The toy model has a field-independent density. Only the explicit
        # field force changes. The charged-system energy uses the lab origin.
        np.testing.assert_allclose(y.forces_ha_bohr - r.forces_ha_bohr, np.tile(e, (2, 1)), atol=1e-10)
        assert y.energy_ha - r.energy_ha == pytest.approx(-charge * 0.7 * e[0], abs=1e-9)
        # The energy-gradient response also moves the electron clouds. Equal
        # atoms each carry half of the net charge in this model.
        with torch.inference_mode():
            response = scf.run_scf(mol, model, basis, grid_level=0, field_au=e, radial_cache=(charge == 0))
        assert response.converged and response.force_method == "field-response"
        assert len(response.zero_field_history) == 3 and response.total_cycles == 6
        assert response.energy_ha == pytest.approx(y.energy_ha, abs=1e-10)
        np.testing.assert_allclose(
            response.forces_ha_bohr - r.forces_ha_bohr, np.tile(charge * e / 2, (2, 1)), atol=1e-9
        )
        skip = scf.run_scf(mol, model, basis, grid_level=0, field_au=e, forces=False)
        assert skip.converged and skip.forces_ha_bohr is None and skip.zero_field_history is None
        assert skip.total_cycles == 3 and skip.force_method is None
        failed = scf.run_scf(mol, model, basis, grid_level=0, field_au=e, max_cycle=1)
        assert not failed.converged and failed.forces_ha_bohr is None and failed.zero_field_history is None
        stop = scf.run_scf(mol, model, basis, grid_level=0, max_cycle=1)
        assert not stop.converged and stop.forces_ha_bohr is None
        assert np.isfinite(stop.energy_ha)


@cuda
def test_carbon_seed_roundoff_and_charged_rks():
    with _gpu():
        from npft.scf.all_electron._cuda import _minao, _spherical_sp
        from npft.scf.source import seed_fit

        mol = scf.make_molecule("C 0 0 0; H 2 0 0", unit="Bohr", charge=1)
        basis = _basis()
        aux = basis.pyscf_molecule((6, 1), mol.atom_coords())
        seed = seed_fit(aux, _minao(mol, True))
        # The reference RKS start uses neutral MINAO, even though CH+ has 6 electrons.
        assert seed @ np.r_[basis.charges[6], basis.charges[1]] == pytest.approx(7.0, abs=0.001)
        dm = np.zeros((mol.nao, mol.nao))
        dm[-1, -1] = 0.01
        with pytest.raises(ValueError, match="s/p products"):
            _spherical_sp(mol, dm)
