"""SCF step selection and distributed optimizer updates."""

from pathlib import Path

import pytest

from npft.training.config import Config, Data
from npft.training.dataset import _select_steps
from npft.training.distributed import shard_update, training_device

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@pytest.mark.parametrize(
    "selection, train, held_out",
    [
        ({"train_first_n": 5}, [1, 3, 5, 6, 8], [1, 3, 5, 6, 8, 9]),
        ({"first_n": 2, "last_n": 2, "stride": 2}, [1, 8, 9], [1, 3, 8, 9]),
        ({"first_n": 4, "last_n": 3}, [1, 3, 5, 6, 8, 9], [1, 3, 5, 6, 8, 9]),
        ({"last_n": 3, "validation_last_n": 1, "stride": 8}, [6, 9], [9]),
        ({"first_n": 1, "stride": 2}, [1], [1]),
    ],
)
def test_sampling_by_saved_position(selection, train, held_out):
    data = Data(train="train", validation="validation", **selection)
    steps = [1, 3, 5, 6, 8, 9]
    assert _select_steps(steps, data, validation=False) == train
    assert _select_steps(steps, data, validation=True) == held_out


@pytest.mark.parametrize(
    "preset, selection",
    [
        ("neuralpft", {"train_first_n": 5, "last_n": 2}),
        ("neuralpft", {"train_first_n": 5, "first_n": 1}),
        ("neuralpft", {"stride": 0}),
        ("neuralpft", {"train_first_n": True}),
        ("neuralpft-R", {"stride": 2}),
        ("neuralpft-R", {"first_n": 1}),
        ("ksformer_direct", {"train_first_n": 5}),
    ],
)
def test_incompatible_sampling(preset, selection):
    cfg = Config.read(CONFIGS / f"{preset}.yaml").model_dump()
    cfg["data"].update(selection)
    with pytest.raises(ValueError):
        Config.model_validate(cfg)


@pytest.mark.parametrize("world", [1, 2, 4])
def test_shard_whole_response_windows(world):
    update = list(range(24))
    shards = [shard_update(update, 8, rank, world) for rank in range(world)]
    assert all(local and len(local) % 8 == 0 for local, _ in shards)
    assert [i for local, n in shards for i in local[:n]] == update


def test_require_explicit_distributed_launch(monkeypatch):
    for world, ddp in [("1", True), ("2", False)]:
        monkeypatch.setenv("WORLD_SIZE", world)
        with pytest.raises(ValueError, match="ddp"), training_device("cpu", ddp):
            pytest.fail("Inconsistent worker count and DDP flag")
