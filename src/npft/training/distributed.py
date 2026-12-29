"""One torchrun worker per device, sharing each global optimizer update."""

import os
from contextlib import contextmanager
from datetime import timedelta

import torch
import torch.distributed as dist


@contextmanager
def training_device(device, ddp):
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if not ddp:
        if world > 1:
            raise ValueError("Multiple workers need --ddp or train.ddp: true")
        yield device
        return
    if world < 2 or "LOCAL_RANK" not in os.environ:
        raise ValueError("Launch DDP with torchrun --nproc-per-node=2 -m npft.training.cli or disable --ddp")
    device = torch.device(device)
    if device.type == "cuda":
        rank = int(os.environ["LOCAL_RANK"])
        if rank >= torch.cuda.device_count():
            raise ValueError("DDP needs one visible GPU per local worker")
        device = torch.device("cuda", rank)
        torch.cuda.set_device(device)
    elif device.type != "cpu":
        raise ValueError("DDP supports CUDA and CPU devices")
    # Allow time for the initial archive scan and fit of the atomic baseline.
    dist.init_process_group("nccl" if device.type == "cuda" else "gloo", timeout=timedelta(hours=1))
    try:
        yield device
        dist.barrier()
    finally:
        dist.destroy_process_group()


def shard_update(update, unit, rank, world):
    """Split by step or by complete response window. Return the local data and its true size."""
    if len(update) % unit:
        raise ValueError("An optimizer update must contain complete response windows")
    count, extra = divmod(len(update) // unit, world)
    start = (rank * count + min(rank, extra)) * unit
    size = (count + (rank < extra)) * unit
    # Even a rank without data in the tail must participate in the final backward.
    return (update[start : start + size] if size else update[:unit]), size
