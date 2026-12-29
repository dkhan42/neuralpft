"""KSFormer's adaptation of EquiformerV3 (Liao et al., arXiv:2604.09130).

Only the atomwise feedforward branch uses the spherical product. Attention
retains KSFormer's edge activation and logits with compact SO(2) rotations.
"""

import math
from typing import NamedTuple

import numpy as np
import torch
from e3nn import o3
from torch import Tensor, nn
from torch.nn import functional as F

from .spherical import SphericalRMSNorm


class PackedRotations(NamedTuple):
    to_local: Tensor
    to_global: Tensor


def packed_rotations(blocks: tuple[Tensor, ...], order: Tensor) -> PackedRotations:
    """Fold the SO(2) component selection into both rotations once per graph."""
    size = sum(block.size(1) for block in blocks)
    matrix = blocks[0].new_zeros(len(blocks[0]), size, size)
    for degree, block in enumerate(blocks):
        section = slice(degree**2, (degree + 1) ** 2)
        matrix[:, section, section] = block
    to_global = matrix.index_select(2, order)
    return PackedRotations(to_global.mT.contiguous(), to_global)


class MergedNorm(SphericalRMSNorm):
    """Center only the scalars before the shared, degree-balanced RMS."""

    def __init__(self, lmax: int, width: int):
        super().__init__(lmax, width)
        self.scalar_bias = nn.Parameter(torch.zeros(width))

    def forward(self, features: Tensor) -> Tensor:
        scalar = features[:, :1]
        centered = torch.cat((scalar - scalar.mean(dim=-1, keepdim=True), features[:, 1:]), dim=1)
        normalized = super().forward(centered)
        return torch.cat((normalized[:, :1] + self.scalar_bias, normalized[:, 1:]), dim=1)


def _grid_matrices(lmax: int) -> tuple[Tensor, Tensor]:
    """Real e3nn harmonics with product-exact sphere quadrature.

    Projecting a product involves three harmonics. Integrate Fourier orders
    through 3L in azimuth and polynomials through degree 3L in cos(theta).
    """
    nphi = 3 * lmax + 1
    z, w = np.polynomial.legendre.leggauss((3 * lmax + 2) // 2)
    phi = 2 * np.pi * np.arange(nphi) / nphi
    r = np.sqrt(1 - z[:, None] ** 2)
    points = np.stack(
        (r * np.cos(phi), r * np.sin(phi), np.broadcast_to(z[:, None], (len(z), nphi))), axis=-1
    )
    directions = torch.from_numpy(points.reshape(-1, 3))
    y = o3.spherical_harmonics(list(range(lmax + 1)), directions, normalize=True, normalization="component")
    weights = torch.from_numpy(np.repeat(w / (2 * nphi), nphi))
    # Equal expected grid variance from each degree for unit-variance components.
    scale = torch.cat(
        [
            torch.full((2 * degree + 1,), 1 / math.sqrt((lmax + 1) * (2 * degree + 1)), dtype=y.dtype)
            for degree in range(lmax + 1)
        ]
    )
    return (y * scale).contiguous(), ((y / scale).T * weights).contiguous()


class SphericalSwiGLU(nn.Module):
    """Scalar SwiGLU plus a scalar-gated product of two spherical functions."""

    def __init__(self, lmax: int, width: int, hidden: int):
        super().__init__()
        self.scalar = nn.Linear(width, 2 * hidden)
        self.gate = nn.Linear(width, hidden)
        self.inputs = nn.Linear(hidden, 2 * hidden, bias=False)
        self.output = nn.Linear(hidden, hidden, bias=False)
        synthesis, analysis = _grid_matrices(lmax)
        self.register_buffer("synthesis", synthesis, persistent=False)
        self.register_buffer("analysis", analysis, persistent=False)

    def forward(self, expanded: Tensor, scalar: Tensor) -> Tensor:
        a, b = self.scalar(scalar).chunk(2, dim=-1)
        # Channel maps commute with the transforms. Only multiply on the grid.
        left, right = (self.synthesis.to(expanded) @ self.inputs(expanded)).chunk(2, dim=-1)
        product = self.analysis.to(expanded) @ (left * right)
        out = self.output(product * self.gate(scalar).sigmoid()[:, None, :])
        return torch.cat((out[:, :1] + (F.silu(a) * b)[:, None], out[:, 1:]), dim=1)
