"""Public contract and small analytical controls for the molecular CUDA backend."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from npft.scf import gth as scf

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def test_unsupported_inputs_do_not_fall_back():
    model = torch.nn.Linear(1, 1).eval()
    with pytest.raises(ValueError, match="CUDA"):
        scf.run_scf(None, model, None)
    for opts in ({"guess": "broken_symmetry"}, {"dm0": np.empty(1)}):
        with pytest.raises(ValueError, match="MINAO"):
            scf.run_scf(None, model, None, **opts)


def test_serial_order_and_callbacks(monkeypatch):
    events = []

    def mock_solve(mol, model, basis, mode, callback, retry):
        assert retry is False
        callback("step")
        return mol, mode

    monkeypatch.setattr(scf.driver, "run_scf", mock_solve)
    out = scf.run_scf_batch(
        iter([11, 12]),
        None,
        None,
        modes=["rks", "uks"],
        retry=False,
        callback=lambda i, c: events.append((i, c)),
    )
    assert out == [(11, "rks"), (12, "uks")]
    assert events == [(0, "step"), (1, "step")]
    with pytest.raises(ValueError):
        scf.run_scf_batch([11], None, None, modes=[])


def test_carbon_spin_seed_matches_ao_density_and_gradient():
    gto = pytest.importorskip("pyscf.gto")
    mol = gto.M(atom="H 1 0 0; C 0 0 0; H 0 1 1", basis="gth-tzvp", pseudo="gth-pbe", verbose=0)
    atom, alpha, weights = scf.driver._spin_seed(mol, 1, 0.05)
    xyz = np.random.default_rng(17).normal(size=(100, 3))
    dr = xyz - mol.atom_coord(atom)
    radial = np.exp(-np.outer((dr**2).sum(1), alpha))
    value = np.sum((radial @ weights) * dr, axis=1)
    grad = radial @ weights - 2 * dr * np.sum(((radial * alpha) @ weights) * dr, axis=1)[:, None]
    # Independent symmetric off-diagonal 2s-2p perturbation in the full AO basis.
    ao = mol.eval_gto("GTOval_sph_deriv1", xyz)
    perturb = np.zeros((mol.nao, mol.nao))
    s = mol.aoslice_by_atom()[1, 2]
    perturb[s, s + 3 : s + 6] = 0.05 * np.array([0.0, -1.0, 1.0]) / np.sqrt(2)
    perturb += perturb.T
    ref = np.einsum("gi,agi->ag", ao[0] @ perturb, ao)
    np.testing.assert_allclose(value, ref[0], atol=1e-14)
    np.testing.assert_allclose(grad.T, 2 * ref[1:], atol=1e-14)
    assert abs(np.sum(perturb * mol.intor_symmetric("int1e_ovlp"))) < 1e-14
    for site in (-1, 0, 3, False):
        with pytest.raises(ValueError, match="spin_seed_atom"):
            scf.driver._spin_seed(mol, site, 0.05)
    mol.set_geom_("H 1 0 0; C 0 0 0; H -1 0 0")
    with pytest.raises(ValueError, match="non-collinear"):
        scf.driver._spin_seed(mol, 1, 0.05)


def _gpu_basis(shells):
    pytest.importorskip("pyscf")
    pytest.importorskip("scf_traces")
    pytest.importorskip("gpu4pyscf")
    from npft.data.gaussian import ArchiveGaussianBasis

    return ArchiveGaussianBasis([SimpleNamespace(trace=SimpleNamespace(shells=shells))]).float().cuda()


@pytest.fixture
def gpu_basis():
    return _gpu_basis({1: ((0, 0.8), (0, 0.2), (1, 0.5), (2, 1.2))})


class ConstantModel(torch.nn.Module):
    """A constant band per electron leaves just the analytic gauge derivative."""

    def __init__(self):
        super().__init__()
        self.offset = torch.nn.Parameter(torch.tensor(-0.2))

    def forward(self, positions, numbers, projected, populations, *, atom_counts):
        return self.offset * populations


@cuda
def test_spin_seed_splits_initial_uks_potential():
    from pyscf import gto

    shells = ((0, 0.8), (0, 0.2), (1, 0.5))
    basis = _gpu_basis({1: shells, 6: shells})
    model = ConstantModel().eval().cuda()
    mol = gto.M(atom="H 1 0 0; C 0 0 0; H 0 1 1", basis="gth-tzvp", pseudo="gth-pbe", verbose=0)

    def first(**options):
        return scf.run_scf(mol, model, basis, grid_level=0, max_cycle=1, **options).input_moments

    plain = first(mode="uks")
    np.testing.assert_allclose(plain[0], plain[1], atol=1e-12)
    plus = first(spin_seed_atom=1)
    minus = first(spin_seed_atom=1, spin_seed_amplitude=-0.05)
    assert np.max(np.abs(plus[0] - plus[1])) > 1e-6
    np.testing.assert_allclose(plus, minus[::-1], atol=1e-11, rtol=0)
    with pytest.raises(ValueError, match="UKS"):
        first(spin_seed_atom=1, mode="rks")


@cuda
def test_sparse_overlap_and_free_space_hartree(gpu_basis):
    import cupy as cp

    from npft.scf.ewald import Ewald
    from npft.scf.integrals import Metric

    # Two distant groups with interleaved atom indices. Only the long-range mesh couples the groups.
    aux = gpu_basis.pyscf_molecule(
        (1, 1, 1, 1), np.array([[0.0, 0.0, 0.0], [40.0, 0.0, 0.0], [1.4, 0.0, 0.0], [41.4, 0.0, 0.0]])
    )
    c = np.random.default_rng(20).normal(size=(2, aux.nao))
    with cp.cuda.Stream.from_external(torch.cuda.current_stream()):
        x = torch.as_tensor(c, device="cuda")
        s = Metric(aux)
        assert s.pairs < 10
        np.testing.assert_allclose(
            s.apply(x).cpu().numpy(), c @ aux.intor_symmetric("int1e_ovlp"), atol=1e-12, rtol=1e-12
        )
        op = Ewald(aux)
        assert op.pairs < 10
        v, energy = op(x[0])
        np.testing.assert_allclose(
            v.cpu().numpy(), aux.intor_symmetric("int2c2e_sph") @ c[0], atol=5e-7, rtol=0
        )
        assert energy.item() == pytest.approx(float(x[0] @ v) / 2, abs=1e-10)


@cuda
def test_scf_hartree_energy_and_moments_after_minao():
    # A tight s shell probes grid errors. The direct Coulomb operator needs no p shells.
    basis = _gpu_basis({1: ((0, 20.0), (0, 1.2))})
    import cupy as cp
    from pyscf import gto

    from npft.scf.gth._cuda import Fields
    from npft.scf.iteration import Timer

    mol = gto.M(atom="H 0 0 0; H 0 0 1.4", basis="gth-tzvp", pseudo="gth-pbe", unit="Bohr", verbose=0)
    z = scf.run_scf(mol, ConstantModel().eval().cuda(), basis, grid_level=0, max_cycle=6)
    assert z.converged
    # ConstantModel makes the final input and output densities identical.
    aux = basis.pyscf_molecule((1, 1), mol.atom_coords())
    d = z.density_coefficients.sum(axis=0)
    v = aux.intor_symmetric("int2c2e_sph") @ d
    with cp.cuda.Stream.from_external(torch.cuda.current_stream()):
        fields = Fields(mol, aux, True, 0, False, Timer(False), {})
        rho = fields.screened.density(cp.asarray(z.density_coefficients[:1]))
        weak, _, exc, pairing = fields._integrate(slice(None), rho, cp.zeros_like(fields.weights))
        local = fields.screened.moments(weak).get()[0]
        energy = sum(z.history[-1].band_ha) - 0.5 * d @ v + float(exc - pairing) + fields.ion.item()
    np.testing.assert_allclose(z.input_moments, np.stack([local + v] * 2), rtol=0, atol=5e-7)
    assert z.energy_ha == pytest.approx(energy, rel=0, abs=5e-7)


@cuda
@pytest.mark.parametrize("charge", [0, 1])
def test_fresh_solve_and_retry(gpu_basis, charge):
    from pyscf import gto

    from npft.scf.driver import SCFResult

    mol = gto.M(
        atom="H 0 0 0; H 0 0 1.4",
        basis="gth-tzvp",
        pseudo="gth-pbe",
        unit="Bohr",
        charge=charge,
        spin=charge,
        verbose=0,
    )
    model = ConstantModel().eval().cuda()
    diag = {}
    with torch.inference_mode():
        z = scf.run_scf(mol, model, gpu_basis, grid_level=0, max_cycle=6, diagnostics=diag)
    assert isinstance(z, SCFResult) and z.converged and z.hartree == "ewald"
    assert z.total_cycles == 3 and z.padding_bohr == 15 and z.initial_history is None
    assert diag["attempts"][0]["converged"]
    assert diag["attempts"][0]["radial_cache_bytes"] > 0
    uncached = scf.run_scf(
        mol, model, gpu_basis, grid_level=0, max_cycle=6, radial_cache=False, diagnostics=diag
    )
    assert diag["attempts"][0]["radial_cache_bytes"] == 0
    assert uncached.converged and uncached.total_cycles == z.total_cycles
    assert uncached.energy_ha == pytest.approx(z.energy_ha, abs=1e-10)
    np.testing.assert_allclose(uncached.input_moments, z.input_moments, rtol=1e-11, atol=1e-12)
    assert np.isfinite(z.energy_ha) and np.isfinite(z.input_moments).all()
    np.testing.assert_array_equal(z.density_coefficients[1], z.density_coefficients[0] * (1 - charge))
    events = []
    z = scf.run_scf(
        mol, model, gpu_basis, grid_level=0, max_cycle=2, callback=events.append, diagnostics=diag
    )
    assert len(diag["attempts"]) == 2
    assert all(a["radial_cache_bytes"] > 0 for a in diag["attempts"])
    assert not z.converged and z.total_cycles == 4 and z.padding_bohr == 16
    assert events == z.initial_history + z.history
    assert [(event.attempt, event.index) for event in events] == [(1, 1), (1, 2), (2, 1), (2, 2)]
    z = scf.run_scf(mol, model, gpu_basis, grid_level=0, max_cycle=2, retry=False)
    assert z.initial_history is None and z.total_cycles == 2 and z.padding_bohr == 15


@cuda
def test_cached_gaussians_shared_exponents_and_adjoint():
    pytest.importorskip("gpu4pyscf")
    import cupy as cp
    from pyscf import gto

    from npft.scf.cuda_quadrature import ScreenedBasis
    from npft.scf.radial import RadialBasis
    from npft.scf.source import cartesian

    # Mixed shell layouts, separated centers, partially occupied warps and empty cells.
    basis = {
        "H": [[degree, [a, 1.0]] for degree in range(5) for a in (0.3, 4.0)],
        "Li": [[0, [0.3, 1.0]], [1, [0.6, 1.0]], [3, [0.6, 1.0]]],
    }
    aux = gto.M(atom="H -35 0 0; Li 40 0 0", unit="Bohr", basis=basis, verbose=0)
    rng = np.random.default_rng(155)
    points = np.concatenate([rng.normal(size=(173, 3)) + r for r in (*aux.atom_coords(), np.zeros(3))])
    rng.shuffle(points)
    args = aux, cp.asarray(points), cartesian(aux)
    ref, cached = ScreenedBasis(*args), RadialBasis(*args)
    assert cached.n_pairs < cached.n_tiles * aux.natm
    assert cached.cache_bytes > 0
    # Each additional application uses different coefficients and the original cache.
    payload = cached.cache[-1]
    assert payload.dtype == cp.float64
    assert payload.size < len(points) * aux.nbas
    for spins in (1, 2):
        coeff = cp.asarray(rng.normal(size=(spins, aux.nao)))
        weak = cp.asarray(rng.normal(size=(spins, 4, len(points))))
        rho, moments = cached.density(coeff), cached.moments(weak)
        assert cached.cache[-1] is payload
        cp.testing.assert_allclose(rho, ref.density(coeff), atol=1e-12, rtol=1e-12)
        cp.testing.assert_allclose(moments, ref.moments(weak), atol=1e-12, rtol=1e-12)
        cp.testing.assert_allclose((rho * weak).sum(), (moments * coeff).sum(), atol=2e-12, rtol=1e-12)


@cuda
def test_radial_cache_allocation_failure(gpu_basis, monkeypatch):
    import cupy as cp

    from npft.scf.cuda_quadrature import ScreenedBasis
    from npft.scf.radial import RadialBasis
    from npft.scf.source import cartesian

    def no_memory(self, aux):
        raise cp.cuda.memory.OutOfMemoryError(1024, 0)

    aux = gpu_basis.pyscf_molecule((1, 1), np.array([[0.0, 0.0, 0.0], [1.4, 0.0, 0.0]]))
    args = aux, cp.zeros((17, 3)), cartesian(aux)
    monkeypatch.setattr(RadialBasis, "_build", no_memory)
    with pytest.warns(RuntimeWarning, match="radial cache"):
        cached = RadialBasis(*args)
    assert cached.cache_bytes == 0
    coeff = cp.ones((1, aux.nao))
    cp.testing.assert_array_equal(cached.density(coeff), ScreenedBasis(*args).density(coeff))
