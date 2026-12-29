"""Small, self-contained runs using the installed SCF-Traces package."""

import json
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest
import torch
from pyscf.data.nist import BOHR
from scf_traces import run_scf, save_trace

from npft import NeuralPFT
from npft.data.gaussian import ArchiveGaussianBasis, GaussianSamples
from npft.training.config import Config
from npft.training.dataset import index
from npft.training.engine import fit, score
from npft.training.loss import batch_loss

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@pytest.fixture(scope="module")
def traces(tmp_path_factory):
    path = tmp_path_factory.mktemp("trajectories")
    for split, distance in (("train", 0.72), ("validation", 0.74)):
        trace = run_scf([("H", (0, 0, 0)), ("H", (0, 0, distance))], all_electron=True, device="cpu")
        assert trace.metadata["converged"]
        save_trace(path / f"{split}.npz", trace)
    (path / "h2.xyz").write_text("2\nH2\nH 0 0 0\nH 0 0 0.74\n")
    return path


def small_run(traces, output, preset):
    cfg = Config.read(CONFIGS / f"{preset}.yaml")
    cfg.data.train = traces / "train.npz"
    cfg.data.validation = traces / "validation.npz"
    cfg.data.all_electron = True
    cfg.train.output = output
    cfg.train.epochs = 1
    cfg.model.width = 8
    cfg.model.depth = 1
    return cfg


@pytest.mark.parametrize("preset", ["neuralpft", "neuralpft_forces", "ksformer_direct"])
def test_presets_train_and_reload(tmp_path, traces, preset):
    cfg = small_run(traces, tmp_path / preset, preset)
    assert cfg.model.attention == "local" and cfg.model.cutoff == 7.0
    assert cfg.basis.lmax == 4 and cfg.basis.gauge == "geometric"
    assert cfg.train.validation_metric == (
        "electronic_force_mae_ev_angstrom" if cfg.train.force_weight else "loss"
    )
    fit(cfg, "cpu")
    metrics = score(cfg.train.output, cfg.data.validation, "cpu")
    assert np.isfinite(metrics["loss"])
    engine = NeuralPFT.load(cfg.train.output, device="cpu")
    if cfg.objective == "direct":
        energy = engine.predict(cfg.data.validation)
        reference = np.load(cfg.data.validation)["total_energy_ha"].item()
        assert metrics["energy_mae_mha"] == pytest.approx(abs(energy - reference) * 1000)
        with pytest.raises(ValueError, match="direct"):
            engine.scf(traces / "h2.xyz")
    else:
        assert metrics["samples"] > 1
        assert metrics["density_l2_squared"] > 0
        if cfg.train.force_weight:
            assert metrics["electronic_force_mae_ev_angstrom"] > 0
    with pytest.raises(FileExistsError):
        fit(cfg, "cpu")


@pytest.mark.parametrize(
    "section, overrides",
    [
        ("basis", {"lmax": -1}),
        ("basis", {"gauge": "spin_density"}),
        ("model", {"radial_range": 0}),
        ("train", {"monitor": "response_loss"}),
    ],
)
def test_reject_invalid_settings(section, overrides):
    values = Config.read(CONFIGS / "neuralpft.yaml").model_dump()
    values[section].update(overrides)
    with pytest.raises(ValueError, match=next(iter(overrides))):
        Config.model_validate(values)


def test_custom_basis_and_model_settings(tmp_path, traces):
    cfg = small_run(traces, tmp_path / "custom", "neuralpft")
    cfg.basis.lmax = 1
    cfg.model.attention = "multiscale"
    cfg.model.radial_range = 12.0
    cfg.model.distance_bias = False
    cfg.model.occupation_conditioning = "none"
    cfg.train.device = "cpu"
    cfg.train.grad_clip_norm = 0.25
    cfg.train.monitor = "density_l2_squared"
    cfg.train.epochs = 2
    best = fit(cfg)
    rows = [json.loads(line) for line in (best.parent / "metrics.jsonl").read_text().splitlines()]
    selected = min(rows, key=lambda row: row["validation"][cfg.train.monitor])
    assert torch.load(best, weights_only=True)["epoch"] == selected["epoch"]
    engine = NeuralPFT.load(best.parent, device="cpu")
    model, basis = engine.model, engine.basis
    assert model.occupation is None and model.blocks[0].attention.distance_bias is None
    assert model.radial_range * BOHR == pytest.approx(12.0)
    assert model.switch_start * BOHR == pytest.approx(cfg.model.cutoff)
    assert model.lmax == basis.lmax == 1

    # Omitted shells remain in the native density layout with zero derivative.
    atoms = (1, 1)
    omitted = torch.tensor(
        [degree > 1 for z in atoms for degree, _ in basis.shells[z] for _ in range(2 * degree + 1)]
    )
    moments = torch.randn(len(omitted), requires_grad=True)
    projected = basis.project(moments, torch.tensor(0.0), atoms)
    assert projected.coefficients.shape[-2] == 4
    (grad,) = torch.autograd.grad(projected.coefficients.sum(), moments)
    assert omitted.any() and torch.count_nonzero(grad[omitted]) == 0


@pytest.mark.parametrize("attention", ["global", "multiscale"])
def test_attention_and_charge_conservation(tmp_path, traces, attention):
    cfg = small_run(traces, tmp_path / attention, "neuralpft")
    cfg.model.attention = attention
    fit(cfg, "cpu")
    engine = NeuralPFT.load(cfg.train.output, device="cpu")
    model, basis = engine.model, engine.basis
    assert model.attention == attention
    atoms = (1, 1)
    coords = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 1.4]])
    q = torch.tensor(np.concatenate([basis.charges[z] for z in atoms]), dtype=torch.float32)
    v = torch.randn_like(q, requires_grad=True)
    potential = basis.project(v, torch.tensor(0.0), atoms)
    energy = model(coords, torch.tensor(atoms), potential.coefficients, torch.tensor([1.0]))
    (density,) = torch.autograd.grad(energy + potential.gauge_average, v)
    torch.testing.assert_close(q @ density, torch.tensor(1.0), atol=1e-5, rtol=0)


def test_reject_split_overlap(tmp_path, traces):
    cfg = small_run(traces, tmp_path / "overlap", "neuralpft")
    cfg.data.validation = cfg.data.train
    with pytest.raises(ValueError, match="disjoint"):
        fit(cfg, "cpu")


def test_sampling_restarts_per_trajectory_and_keeps_held_out_steps(tmp_path, traces):
    cfg = small_run(traces, tmp_path / "prefix", "neuralpft")
    cfg.data.train_first_n = 4
    cfg.data.stride = 2
    archives, train = index(traces, cfg)
    assert len(archives) == 2
    for a in archives:
        assert [s.step.row for s in train if s.archive is a] == [0, 2, 3]
    _, valid = index(traces, cfg, validation=True)
    assert len(valid) == sum(len(a.trace.steps) for a in archives)


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="Needs the Gloo CPU backend")
def test_ddp_matches_one_worker_on_an_uneven_update(tmp_path, traces):
    cfg = small_run(traces, tmp_path / "single", "neuralpft")
    cfg.data.train_first_n = 3
    cfg.train.batch_size, cfg.train.accumulate = 1, 3
    single = fit(cfg, "cpu")
    run = tmp_path / "distributed"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc-per-node=2",
            "-m",
            "npft.training.cli",
            "--ddp",
            "--config",
            str(single.parent / "config.yaml"),
            "--output",
            str(run),
            "--device",
            "cpu",
        ],
        check=True,
        timeout=120,
    )
    assert Config.read(run / "config.yaml").train.ddp
    assert len((run / "metrics.jsonl").read_text().splitlines()) == 1
    reference = torch.load(single, weights_only=True)["model"]
    actual = torch.load(run / "best.pt", weights_only=True)["model"]
    # The SAD table has NaNs for every species absent from the training set.
    torch.testing.assert_close(actual, reference, atol=1e-6, rtol=1e-5, equal_nan=True)
    validation = score(run, cfg.data.validation, "cpu")
    assert validation["samples"] > cfg.data.train_first_n
    assert validation["loss"] == pytest.approx(score(single.parent, cfg.data.validation, "cpu")["loss"])


def test_response_fine_tune_and_reload(tmp_path, traces):
    parent = small_run(traces, tmp_path / "parent", "neuralpft_forces")
    parent.model.cutoff = 5.0
    parent.basis.lmax = 1
    parent.model.radial_range = 7.0
    path = fit(parent, "cpu")
    cfg = Config.read(CONFIGS / "neuralpft-R.yaml")
    cfg.data.train, cfg.data.validation = parent.data.train, parent.data.validation
    cfg.data.last_n, cfg.data.validation_last_n = 4, 3
    cfg.train.init_checkpoint = path
    cfg.train.output = tmp_path / "response"
    cfg.train.epochs = 3
    best = fit(cfg, "cpu")
    rows = [json.loads(line) for line in (best.parent / "metrics.jsonl").read_text().splitlines()]
    valid = [r for r in rows if "validation" in r]
    assert [r["epoch"] for r in valid] == [2, 3]
    state = torch.load(best, weights_only=True)
    assert state["model_config"] == parent.model.model_dump()
    assert state["basis_config"] == parent.basis.model_dump()
    assert state["epoch"] == min(valid, key=lambda r: r["validation"]["loss"])["epoch"]
    assert all(r["train"]["response_loss"] > 0 for r in rows)
    cfg.model.cutoff = 7.0
    cfg.train.output = tmp_path / "incompatible"
    with pytest.raises(ValueError, match="cutoff"):
        fit(cfg, "cpu")
    cfg.model.cutoff = parent.model.cutoff
    cfg.basis.lmax = 2
    with pytest.raises(ValueError, match="basis.lmax"):
        fit(cfg, "cpu")
    path.parent.rename(tmp_path / "moved")
    result = score(best.parent, cfg.data.validation, "cpu")
    assert result["samples"] == 3
    assert result["loss"] == pytest.approx(min(r["validation"]["loss"] for r in valid))


def test_response_uses_native_double_precision_moments(tmp_path, traces):
    cfg = small_run(traces, tmp_path / "run", "neuralpft")
    cfg.train.response_weight, cfg.train.density_weight, cfg.train.band_weight = 7, 0, 0
    cfg.data.last_n = 4
    archives, samples = index(cfg.data.train, cfg)
    basis = ArchiveGaussianBasis(archives).float()

    class ZeroBand(torch.nn.Module):
        def forward(self, xyz, z, coefficients, counts, *, atom_counts):
            assert xyz.dtype == coefficients.dtype == torch.float32
            return counts * 0 + coefficients.sum() * 0

    with closing(GaussianSamples("cpu")) as fields:
        loss, metrics = batch_loss(ZeroBand().eval(), basis, fields, samples, cfg, 1.0)
    # The derivative of the analytic gauge shift is constant across steps and cancels.
    with np.load(cfg.data.train) as data:
        dm = np.diff(data["vks_moments"][-4:], axis=0)
        dc = np.diff(data["density_coefficients"][-4:], axis=0)
    q = np.concatenate([basis.charges[z] for z in archives[0].species])
    dm -= (dm @ q)[..., None] * q / (q @ q)
    norm = np.einsum("tsi,ij,tsj->ts", dc, basis.overlap(archives[0]), dc)
    expected = (norm / ((dm**2).sum(-1) + 1e-8)).mean()
    assert metrics["response_loss"].item() == pytest.approx(expected, rel=1e-10, abs=1e-14)
    assert loss.item() == pytest.approx(7 * expected, rel=1e-10, abs=1e-14)


def test_reject_short_or_sparse_response_trajectories(tmp_path, traces):
    cfg = Config.read(CONFIGS / "neuralpft-R.yaml")
    with np.load(traces / "train.npz") as data:
        arrays = dict(data)
    path = tmp_path / "sparse.npz"
    arrays["steps"] = arrays["gaussian_steps"] = 2 * arrays["steps"]
    np.savez(path, **arrays)
    for n in (2, len(arrays["steps"]) + 1):
        cfg.data.last_n = n
        with pytest.raises(ValueError, match="consecutive"):
            index(path, cfg)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="SCF needs CUDA")
@pytest.mark.parametrize("lmax", [1, 4])
def test_trained_scf_and_field_continuation(tmp_path, traces, lmax):
    pytest.importorskip("gpu4pyscf")
    cfg = small_run(traces, tmp_path / "field", "neuralpft_forces")
    cfg.basis.lmax = lmax
    fit(cfg, "cpu")
    engine = NeuralPFT.load(cfg.train.output, device="cuda")
    zero = engine.scf(traces / "h2.xyz")
    assert zero.converged and zero.iterations >= 2
    field = engine.scf(
        traces / "h2.xyz", field_au=(0.0, 0.0, 0.001), initial_density=zero.density_coefficients
    )
    assert field.converged and field.force_method == "field-response"
    assert np.isfinite(field.forces_ha_bohr).all()
    assert np.isfinite(field.dipole_au).all()
    with pytest.raises(ValueError, match="populations"):
        engine.scf(traces / "h2.xyz", initial_density=zero.density_coefficients * 2)
