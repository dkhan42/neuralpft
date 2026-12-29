"""Molecular neighbor lists and smooth distance weights."""

from collections import defaultdict
from functools import lru_cache
from typing import NamedTuple

import torch
from torch import Tensor


class MolecularEdges(NamedTuple):
    source: Tensor
    target: Tensor
    displacement: Tensor
    distance: Tensor
    cutoff_weight: Tensor


@lru_cache(maxsize=32)
@torch.inference_mode(False)
def _packed_pairs(atom_counts: tuple[int, ...]) -> Tensor:
    """Build only the within-graph pairs for contiguous atom blocks."""
    offsets = defaultdict(list)
    start = 0
    for count in atom_counts:
        offsets[count].append(start)
        start += count

    pairs = []
    for count, starts in offsets.items():
        local = torch.triu_indices(count, count, offset=1, device="cpu")
        pairs.append((local[:, None, :] + torch.tensor(starts, device="cpu")[None, :, None]).flatten(1))
    return torch.cat(pairs, dim=1)


def molecular_edges(
    positions: Tensor, batch: Tensor, cutoff: float | None, *, atom_counts: tuple[int, ...] | None = None
) -> MolecularEdges:
    """Use a cell list for local attention and enumerate pairs only for global attention."""
    if cutoff is not None:
        # Only the discrete choice of neighbors is detached. Recompute distances
        # from the original positions for forces and higher derivatives.
        first, second = _radius_pairs(positions.detach(), batch, cutoff)
    elif atom_counts is None:
        first, second = torch.triu_indices(len(positions), len(positions), offset=1, device=positions.device)
        same_molecule = batch[first] == batch[second]
        first, second = first[same_molecule], second[same_molecule]
    else:
        first, second = _packed_pairs(atom_counts).to(positions.device)
    displacement = positions[first] - positions[second]
    distance = torch.linalg.vector_norm(displacement, dim=-1)
    if cutoff is None:
        weight = torch.ones_like(distance)
    else:
        # The value and its first two derivatives vanish at the cutoff.
        t = distance / cutoff
        weight = (1 - t).pow(3) * (1 + 3 * t + 6 * t.square())
    if torch.any(distance == 0):
        raise ValueError("Atoms in a molecule must have distinct positions")

    return MolecularEdges(
        source=torch.cat((first, second)),
        target=torch.cat((second, first)),
        displacement=torch.cat((displacement, -displacement)),
        distance=distance.repeat(2),
        cutoff_weight=weight.repeat(2),
    )


@torch.no_grad()
def _radius_pairs(positions: Tensor, batch: Tensor, cutoff: float) -> tuple[Tensor, Tensor]:
    """Pairs first < second of one graph closer than the cutoff, from a cell list.

    Atoms are binned into cubes of edge ``cutoff`` per graph, so each atom only
    tests the 27 surrounding cells. At bounded local density this gives O(N)
    candidates with O(N log N) sorting and lookup. Pairs come back in the row-major order of
    ``triu_indices``, which makes the edge list identical to the dense search.
    """
    n_atoms = len(positions)
    if n_atoms < 2:
        empty = batch.new_empty(0)
        return empty, empty
    graphs = int(batch.max()) + 1
    lower = positions.new_full((graphs, 3), float("inf")).scatter_reduce(
        0, batch[:, None].expand(-1, 3), positions, reduce="amin"
    )
    # One empty layer of cells on each side keeps neighbor keys inside the graph.
    cell = ((positions - lower[batch]) / cutoff).floor().long() + 1
    shape = cell.amax(dim=0) + 2
    strides = torch.stack((shape[1] * shape[2], shape[2], torch.ones_like(shape[2])))
    key = batch * (shape[0] * strides[0]) + (cell * strides).sum(-1)
    order = key.argsort()
    sorted_key = key[order]

    steps = torch.tensor([-1, 0, 1], device=positions.device)
    # Integer matmul has no CUDA kernel: contract by hand.
    offsets = (torch.cartesian_prod(steps, steps, steps) * strides).sum(-1)
    neighbor = (key[:, None] + offsets).flatten()
    start = torch.searchsorted(sorted_key, neighbor)
    counts = torch.searchsorted(sorted_key, neighbor, right=True) - start
    first = (
        torch.arange(n_atoms, device=positions.device)
        .repeat_interleave(len(offsets))
        .repeat_interleave(counts)
    )
    begin = (counts.cumsum(0) - counts).repeat_interleave(counts)
    second = order[
        start.repeat_interleave(counts) + torch.arange(len(first), device=positions.device) - begin
    ]
    keep = first < second
    first, second = first[keep], second[keep]
    inside = torch.linalg.vector_norm(positions[first] - positions[second], dim=-1) < cutoff
    first, second = first[inside], second[inside]
    pair = (first * n_atoms + second).argsort()
    return first[pair], second[pair]
