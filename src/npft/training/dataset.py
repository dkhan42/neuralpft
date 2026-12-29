"""Index trajectories without loading the full orbital arrays."""

import random
from collections import defaultdict
from dataclasses import dataclass
from itertools import pairwise, zip_longest
from pathlib import Path

import torch

from ..data.gaussian import GaussianStep, GaussianTrace, read_header
from ..data.reference import check_reference


@dataclass(eq=False)
class Archive:
    path: Path
    trace: GaussianTrace
    species: tuple[int, ...]


@dataclass(frozen=True)
class Sample:
    archive: Archive
    step: GaussianStep


def _select_steps(steps, data, validation):
    """Select the union of the first and last windows, then subsample training only."""
    first = data.first_n if validation else data.train_first_n or data.first_n
    last = data.window(validation)
    if first or last:
        # Start the tail after the prefix if the two windows overlap.
        steps = steps[:first] + steps[max(first, len(steps) - last) :]
    if not validation and data.stride > 1:
        # Always keep the final selected step exactly once.
        steps = steps[: -1 : data.stride] + steps[-1:]
    return steps


def index(path, config, basis=None, *, validation=False):
    path = Path(path)
    window = config.data.window(validation)
    files = sorted(path.rglob("*.npz")) if path.is_dir() else [path]
    if not files:
        raise ValueError(f"No .npz archives in {path}")
    archives, samples = [], []
    for file in files:
        trace = read_header(file)
        if trace is None:
            raise ValueError(f"Missing Gaussian labels in {file}")
        check_reference(trace.metadata, file, all_electron=config.data.all_electron)
        if not trace.metadata["converged"]:
            raise ValueError(f"Reference SCF did not converge in {file}")
        if basis is not None and any(basis.shells.get(z) != shells for z, shells in trace.shells.items()):
            raise ValueError(f"Unknown element or different Gaussian basis in {file}")
        archive = Archive(file.resolve(), trace, tuple(map(int, trace.atomic_numbers)))
        archives.append(archive)
        if config.objective == "direct":
            if trace.steps[0].index != 1 or trace.metadata["initial_guess"] != "minao":
                raise ValueError(f"Direct prediction needs the first MINAO step in {file}")
            samples.append(Sample(archive, trace.steps[0]))
        else:
            steps = _select_steps(trace.steps, config.data, validation)
            if config.train.response_weight and (
                len(steps) != window or any(b.index != a.index + 1 for a, b in pairwise(steps))
            ):
                raise ValueError(f"Response supervision needs {window} consecutive SCF steps in {file}")
            samples.extend(Sample(archive, step) for step in steps)
    return archives, samples


def epoch_samples(samples, config, epoch=None):
    """Return the step order and batch size. Validation uses the same number of trajectories per batch."""
    settings = config.train
    if not settings.response_weight:
        if epoch is not None:
            samples = [samples[i] for i in torch.randperm(len(samples)).tolist()]
        return samples, settings.batch_size

    # index() emits one complete window per archive. Shuffle within each charge
    # state, then interleave windows without duplicating minority states.
    window = config.data.window(validation=epoch is None)
    by_charge = defaultdict(list)
    for start in range(0, len(samples), window):
        group = samples[start : start + window]
        by_charge[group[0].archive.trace.metadata["charge"]].append(group)
    if epoch is not None:
        rng = random.Random(settings.seed + epoch - 1)
        for group in by_charge.values():
            rng.shuffle(group)
    rows = zip_longest(*by_charge.values(), fillvalue=())
    ordered = [step for row in rows for group in row for step in group]
    return ordered, settings.batch_size // config.data.last_n * window
