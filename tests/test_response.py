"""Response supervision uses differences within a single, ordered SCF trajectory."""

import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from npft.data.gaussian import GaussianStep
from npft.training.config import Config
from npft.training.dataset import Archive, Sample, epoch_samples
from npft.training.engine import _schedule
from npft.training.loss import response_loss

RECIPE = Path(__file__).resolve().parents[1] / "configs/neuralpft-R.yaml"


def test_response_projection_floor_and_gradient():
    q = torch.tensor([1.0, 2.0], dtype=torch.float64)
    gram = q.new_tensor([[2, 0.5], [0.5, 1]])
    # The first change is a pure gauge. The second is perpendicular to q.
    m = q.new_tensor([[0, 0], [3, 6], [5, 5]])[:, None].requires_grad_()
    errors = q.new_tensor([[0, 0], [1e-4, 0], [1.0001, 1]])[:, None]
    scale = q.new_tensor(1, requires_grad=True)
    loss = response_loss(scale * errors, m, q, gram)
    expected = (2e-8 / 1e-8 + 4 / (5 + 1e-8)) / 2
    assert loss.item() == pytest.approx(expected)
    loss.backward()
    assert scale.grad.item() == pytest.approx(2 * expected)
    assert m.grad is None


def test_charge_interleaving_preserves_windows_and_remainder():
    cfg = Config.read(RECIPE)
    samples = []
    for i, charge in enumerate([0, 0, 0, 1, 1]):
        archive = Archive(Path(str(i)), SimpleNamespace(metadata={"charge": charge}), (1, 1))
        samples.extend(Sample(archive, GaussianStep(j + 5, j)) for j in range(8))
    ordered, size = epoch_samples(samples, cfg, epoch=1)
    assert size == 16
    assert ordered == epoch_samples(samples, cfg, epoch=1)[0]
    assert sorted(map(id, ordered)) == sorted(map(id, samples))
    assert [s.archive.trace.metadata["charge"] for s in ordered[::8]] == [0, 1, 0, 1, 0]
    for start in range(0, len(ordered), 8):
        window = ordered[start : start + 8]
        assert len({s.archive for s in window}) == 1
        assert [s.step.index for s in window] == list(range(5, 13))


def test_recipe_and_learning_rate():
    cfg = Config.read(RECIPE)
    t = cfg.train
    assert (cfg.data.last_n, cfg.data.validation_last_n, t.force_last_n) == (8, 4, 3)
    assert (t.band_weight, t.density_weight, t.force_weight, t.response_weight) == (1, 3000, 50000, 5000)
    scale = _schedule(t, 16000)
    for i in (1, 15, 10000, 20000):
        cosine = math.cos(math.pi * i / 40000) ** 2
        assert scale(i - 1) == pytest.approx(min(1, i / 15) * (0.1 + 0.9 * cosine))


@pytest.mark.parametrize("key,value", [("batch_size", 12), ("last_n", 1), ("validation_last_n", 1)])
def test_invalid_window_settings(key, value):
    cfg = Config.read(RECIPE).model_dump()
    cfg["train" if key == "batch_size" else "data"][key] = value
    with pytest.raises(ValueError, match="Response"):
        Config.model_validate(cfg)
