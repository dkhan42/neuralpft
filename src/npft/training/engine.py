"""Single-device and distributed training, checkpoint format and held-out evaluation."""

import json
import math
from collections import defaultdict
from contextlib import closing, nullcontext
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
import yaml
from torch.nn.parallel import DistributedDataParallel

from ..data.gaussian import ArchiveGaussianBasis, GaussianSamples
from ..data.sad import fit_sad_baseline
from .config import Basis, Config, Model
from .dataset import epoch_samples, index
from .distributed import shard_update, training_device
from .loss import batch_loss, fit_offsets, selected


def load_run(directory, device):
    """Restore weights and basis without needing any of the training archives."""
    directory = Path(directory)
    config = Config.read(directory / "config.yaml")
    state = torch.load(directory / "best.pt", map_location="cpu", weights_only=True)
    if (
        state["format"] != 1
        or state["objective"] != config.objective
        # Older checkpoints used the defaults for the newly exposed settings.
        or Model.model_validate(state["model_config"]) != config.model
        or Basis.model_validate(state.get("basis_config", {})) != config.basis
        or state["all_electron"] != config.data.all_electron
    ):
        raise ValueError("Checkpoint and config.yaml disagree about the model, basis or reference")
    basis = ArchiveGaussianBasis(
        [SimpleNamespace(trace=SimpleNamespace(shells=state["shells"]))], lmax=config.basis.lmax
    )
    model = config.model.build(basis)
    if config.objective == "direct":
        model.sad_baseline.energy_offsets = model.sad_baseline.energy_offsets.double()
    model.load_state_dict(state["model"])
    return config, model.to(device).eval(), basis.to(device=device, dtype=torch.float32)


class _Objective(torch.nn.Module):
    """Keep the input derivative and the direct energy readout inside the DDP forward."""

    def __init__(self, model, basis, fields, config):
        super().__init__()
        self.model = model
        self.basis = basis
        self.fields = fields
        self.config = config

    def forward(self, batch, fraction):
        return batch_loss(self.model, self.basis, self.fields, batch, self.config, fraction)


def _epoch(step, samples, config, optimizer=None, scheduler=None, *, epoch=None):
    training = optimizer is not None
    step.train(training)
    distributed = isinstance(step, DistributedDataParallel)
    rank, world = (dist.get_rank(), dist.get_world_size()) if distributed else (0, 1)
    # Validation needs input derivatives but no synchronization of parameter gradients.
    forward = step.module if distributed and not training else step
    settings = config.train
    samples, size = epoch_samples(samples, config, epoch)
    unit = config.data.window(validation=not training) if settings.response_weight else 1
    totals = defaultdict(float)
    fraction = sum(selected(s, settings.force_last_n) for s in samples) / len(samples)
    if settings.force_weight and not fraction:
        raise ValueError("No selected SCF steps fall within the force_last_n window")
    stride = size * settings.accumulate
    for start in range(0, len(samples), stride):
        update = samples[start : start + stride]
        local, count = shard_update(update, unit, rank, world)
        if training:
            optimizer.zero_grad(set_to_none=True)
        for i in range(0, len(local), size):
            batch = local[i : i + size]
            n = len(batch) if count else 0
            defer = distributed and training and i + size < len(local)
            with step.no_sync() if defer else nullcontext():
                with torch.set_grad_enabled(training or settings.needs_density):
                    loss, metrics = forward(batch, fraction)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite loss on {batch[0].archive.path}")
                if training:
                    # DDP averages gradients across ranks, including uneven final updates.
                    (loss * (world * n / len(update))).backward()
            metrics["loss"] = loss.detach()
            for key, val in metrics.items():
                totals[key] += val.detach() * (n / len(samples))
        if training:
            torch.nn.utils.clip_grad_norm_(
                step.parameters(), settings.grad_clip_norm or math.inf, error_if_nonfinite=True
            )
            optimizer.step()
            scheduler.step()
    if distributed:
        sums = torch.stack(list(totals.values())).double()
        dist.all_reduce(sums)
        return dict(zip(totals, sums.tolist(), strict=True))
    return {key: float(val) for key, val in totals.items()}


def _schedule(settings, n):
    steps = settings.epochs * math.ceil(n / (settings.batch_size * settings.accumulate))
    warmup = min(settings.warmup_steps, steps // 5)

    def scale(step):
        floor = settings.min_lr_ratio
        if settings.scheduler == "cosine_full":
            # NeuralPFT-R applies warmup and cosine decay concurrently from the first update.
            update = min(step + 1, steps)
            ramp = min(1.0, update / max(1, settings.warmup_steps))
            return ramp * (floor + (1 - floor) * math.cos(math.pi * update / (2 * steps)) ** 2)
        if step < warmup:
            return (step + 1) / warmup
        x = (step - warmup) / max(1, steps - warmup - 1)
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(x, 1)))

    return scale


def _load_parent(config):
    """Inherit the model, Gaussian basis and fitted SAD baseline. Explicit model and basis settings must match."""
    path = config.train.init_checkpoint
    if path.is_file():
        if path.name != "best.pt":
            raise ValueError("Use the parent run directory or its best.pt checkpoint")
        path = path.parent
    parent, model, basis = load_run(path, "cpu")
    if parent.objective != config.objective or parent.data.all_electron != config.data.all_electron:
        raise ValueError("Parent and fine-tuning run must use the same objective and reference")
    for section in ("basis", "model"):
        for key, value in getattr(config, section).model_dump(exclude_unset=True).items():
            if value != getattr(getattr(parent, section), key):
                raise ValueError(f"{section}.{key} disagrees with the parent checkpoint")
    inherited = config.model_copy(update={"model": parent.model, "basis": parent.basis})
    return inherited, model, basis


def _save_best(config, model, basis, epoch):
    output = config.train.output
    checkpoint = dict(
        format=1,
        epoch=epoch,
        objective=config.objective,
        all_electron=config.data.all_electron,
        model_config=config.model.model_dump(),
        basis_config=config.basis.model_dump(),
        shells=basis.shells,
        model=model.state_dict(),
    )
    torch.save(checkpoint, output / "best.tmp")
    (output / "best.tmp").replace(output / "best.pt")


def fit(config, device=None):
    with training_device(device or config.train.device, config.train.ddp) as local_device:
        return _fit(config, local_device)


def _fit(config, device):
    primary = not config.train.ddp or dist.get_rank() == 0
    settings = config.train
    output = settings.output
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Run directory is not empty: {output}. Choose a new --output.")
    torch.manual_seed(settings.seed)
    model = basis = None
    if settings.init_checkpoint is not None:
        config, model, basis = _load_parent(config)
    archives, train = index(config.data.train, config, basis)
    if basis is None:
        basis = ArchiveGaussianBasis(archives, lmax=config.basis.lmax)
    valid_archives, validation = index(config.data.validation, config, basis, validation=True)
    if {a.path for a in archives} & {a.path for a in valid_archives}:
        raise ValueError("Training and validation must use disjoint archives")
    with closing(GaussianSamples(device)) as fields:
        if model is None:
            model = config.model.build(basis)
            direct = config.objective == "direct"
            if direct:
                model.sad_baseline.energy_offsets = model.sad_baseline.energy_offsets.double()
            if primary:
                fit_sad_baseline(
                    model.sad_baseline,
                    basis,
                    None if direct else train,
                    all_electron=config.data.all_electron,
                )
                if direct:
                    fit_offsets(model, basis, archives, fields)
        model.to(device)
        basis.to(device=device, dtype=torch.float32)
        step = _Objective(model, basis, fields, config)
        if settings.ddp:
            # Frozen SAD tables need synchronization only once. All other buffers
            # are deterministic from the basis and model configuration.
            for buffer in model.sad_baseline.buffers():
                dist.broadcast(buffer, src=0)
            # A batch of isolated atoms can skip all edge parameters on a single rank.
            step = DistributedDataParallel(step, broadcast_buffers=False, find_unused_parameters=True)
        opt = torch.optim.AdamW(
            model.parameters(), lr=settings.learning_rate, weight_decay=settings.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.LambdaLR(opt, _schedule(settings, len(train)))
        monitor = settings.validation_metric
        best = math.inf
        if primary:
            output.mkdir(parents=True, exist_ok=True)
            (output / "config.yaml").write_text(
                yaml.safe_dump(config.model_dump(mode="json"), sort_keys=False)
            )
            print(
                f"{config.objective} on {device}: {len(train)} training, {len(validation)} validation samples",
                flush=True,
            )
        for epoch in range(1, settings.epochs + 1):
            metrics = _epoch(step, train, config, opt, scheduler, epoch=epoch)
            row = dict(epoch=epoch, train=metrics)
            message = f"Epoch {epoch}/{settings.epochs}   loss {metrics['loss']:.6g}"
            if epoch % settings.validation_every == 0 or epoch == settings.epochs:
                valid = _epoch(step, validation, config)
                row["validation"] = valid
                message += f"   validation {monitor} {valid[monitor]:.6g}"
                if primary and valid[monitor] < best:
                    best = valid[monitor]
                    _save_best(config, model, basis, epoch)
            if not primary:
                continue
            with (output / "metrics.jsonl").open("a") as stream:
                print(json.dumps(row, allow_nan=False), file=stream)
            print(message, flush=True)
    return output / "best.pt"


def score(directory, data, device):
    config, model, basis = load_run(directory, device)
    _, samples = index(data, config, basis, validation=True)
    with closing(GaussianSamples(device)) as fields:
        step = _Objective(model, basis, fields, config)
        return {"samples": len(samples), **_epoch(step, samples, config)}
