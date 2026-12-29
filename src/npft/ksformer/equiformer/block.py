"""Edge-aligned attention and atomwise feedforward blocks."""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..graph import MolecularEdges
from ..multiscale import PooledEdges
from .so2 import SO2Convolution
from .spherical import SphericalLinear, gated_activation, rotate_features
from .v3 import MergedNorm, PackedRotations, SphericalSwiGLU


def cutoff_attention(logits: Tensor, targets: Tensor, cutoff: Tensor, n_atoms: int) -> Tensor:
    """Normalize incoming edges together with a unit-weight zero message."""
    index = targets[:, None].expand_as(logits)
    zeros = logits.new_zeros((n_atoms, logits.shape[1]))
    shift = zeros.scatter_reduce(0, index, logits.detach(), reduce="amax")
    weights = cutoff[:, None] * (logits - shift[targets]).exp()
    total = (-shift).exp().index_add(0, targets, weights)
    return weights / total[targets]


class LocalAttention(nn.Module):
    def __init__(
        self,
        lmax: int,
        width: int,
        heads: int,
        radial_channels: int,
        *,
        mmax: int | None = None,
        distance_bias: bool = False,
    ):
        super().__init__()
        self.heads = heads
        self.radial = nn.Sequential(nn.Linear(radial_channels, width), nn.SiLU(), nn.Linear(width, 2 * width))
        self.mix_edge = SO2Convolution(lmax, 2 * width, width, mmax=mmax)
        self.value = SO2Convolution(lmax, width, width, mmax=mmax)
        self.logits = nn.Linear(width, heads)
        self.distance_bias = nn.Parameter(torch.zeros(heads, radial_channels)) if distance_bias else None
        self.project = SphericalLinear(lmax, width, width, bias=False)

    def forward(
        self,
        features: Tensor,
        edges: MolecularEdges | PooledEdges,
        radial: Tensor,
        rotations: tuple[Tensor, ...] | PackedRotations,
    ) -> Tensor:
        sources = features
        if isinstance(edges, PooledEdges):
            sources = edges.sources(features)
            edges = edges.edges
        if len(edges.source) == 0:
            return torch.zeros_like(features)

        pair = torch.cat((sources[edges.source], features[edges.target]), dim=-1)
        packed = isinstance(rotations, PackedRotations)
        if packed:
            local = torch.bmm(rotations.to_local, pair)
        else:
            local = rotate_features(pair, tuple(rotation.mT for rotation in rotations))
        message = gated_activation(self.mix_edge(local * self.radial(radial)[:, None, :], packed=packed))
        logits = self.logits(message[:, 0])
        if self.distance_bias is not None:
            logits = logits + F.linear(radial, self.distance_bias)
        weights = cutoff_attention(logits, edges.target, edges.cutoff_weight, len(features))
        values = self.value(message, packed=packed).unflatten(-1, (self.heads, -1))
        weighted = (values * weights[:, None, :, None]).flatten(-2)
        global_values = (
            torch.bmm(rotations.to_global, weighted) if packed else rotate_features(weighted, rotations)
        )
        aggregate = torch.zeros_like(features).index_add(0, edges.target, global_values)
        return self.project(aggregate)


class EquiformerBlock(nn.Module):
    def __init__(
        self,
        lmax: int,
        width: int,
        heads: int,
        radial_channels: int,
        *,
        mmax: int | None = None,
        distance_bias: bool = False,
    ):
        super().__init__()
        self.attention = LocalAttention(
            lmax, width, heads, radial_channels, mmax=mmax, distance_bias=distance_bias
        )
        self.attention_norm = MergedNorm(lmax, width)
        self.feedforward_norm = MergedNorm(lmax, width)
        self.expand = SphericalLinear(lmax, width, 4 * width)
        self.contract = SphericalLinear(lmax, 4 * width, width)
        self.sphere = SphericalSwiGLU(lmax, width, 4 * width)
        with torch.no_grad():
            # Both branches contribute to the scalar output.
            self.contract.weight[0].mul_(1 / math.sqrt(2))

    def forward(
        self,
        features: Tensor,
        edges: MolecularEdges | PooledEdges,
        radial: Tensor,
        rotations: tuple[Tensor, ...] | PackedRotations,
        *,
        scalar_condition: Tensor | None = None,
    ) -> Tensor:
        message = self.attention_norm(features)
        if scalar_condition is not None:
            message = torch.cat((message[:, :1] + scalar_condition[:, None], message[:, 1:]), dim=1)
        features = features + self.attention(message, edges, radial, rotations)
        normalized = self.feedforward_norm(features)
        hidden = self.expand(normalized)
        activated = self.sphere(hidden, normalized[:, 0])
        return features + self.contract(activated)
