"""Operations on spherical features in the real e3nn basis."""

import math

import torch
from e3nn import o3
from torch import Tensor, nn
from torch.nn import functional as F


def degrees(lmax: int) -> Tensor:
    """Return the angular degree of each coefficient in degree-major order."""
    degree = torch.arange(lmax + 1)
    return degree.repeat_interleave(2 * degree + 1)


class SphericalLinear(nn.Module):
    """Mix channels independently at each angular degree."""

    def __init__(self, lmax: int, in_channels: int, out_channels: int, *, bias=True):
        super().__init__()
        self.register_buffer("degree", degrees(lmax), persistent=False)
        self.weight = nn.Parameter(torch.empty(lmax + 1, out_channels, in_channels))
        bound = 1 / math.sqrt(in_channels)
        nn.init.uniform_(self.weight, -bound, bound)
        self.scalar_bias = nn.Parameter(torch.zeros(out_channels)) if bias else None

    def forward(self, features: Tensor) -> Tensor:
        output = torch.einsum("nmi,moi->nmo", features, self.weight[self.degree])
        if self.scalar_bias is not None:
            output = torch.cat((output[:, :1] + self.scalar_bias, output[:, 1:]), dim=1)
        return output


class SphericalRMSNorm(nn.Module):
    """Normalize using equal weight for each angular degree."""

    def __init__(self, lmax: int, channels: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        degree = degrees(lmax)
        self.register_buffer("degree", degree, persistent=False)
        self.register_buffer("rms_weight", 1 / ((lmax + 1) * (2 * degree + 1)), persistent=False)
        self.scale = nn.Parameter(torch.ones(lmax + 1, channels))

    def forward(self, features: Tensor) -> Tensor:
        mean_square = (features.square().mean(dim=-1) * self.rms_weight).sum(dim=1)
        inverse_rms = torch.rsqrt(mean_square + self.eps)
        return features * inverse_rms[:, None, None] * self.scale[self.degree]


def gated_activation(features: Tensor) -> Tensor:
    """Apply SiLU to scalars and use them to gate higher degrees."""
    scalar = features[:, :1]
    return torch.cat((F.silu(scalar), scalar.sigmoid() * features[:, 1:]), dim=1)


class SphericalRotations(nn.Module):
    """Construct edge-frame rotations using Clebsch–Gordan couplings."""

    def __init__(self, lmax: int):
        super().__init__()
        self.lmax = lmax
        for degree in range(2, lmax + 1):
            coupling = o3.wigner_3j(degree - 1, 1, degree, dtype=torch.float64)
            coupling = coupling * math.sqrt(2 * degree + 1)
            self.register_buffer(f"coupling_{degree}", coupling, persistent=False)

    def forward(self, displacement: Tensor) -> tuple[Tensor, ...]:
        scalar = displacement.new_ones((len(displacement), 1, 1))
        if self.lmax == 0:
            return (scalar,)

        # The bond is the local y axis used by the e3nn SO(2) basis. A change
        # in the reference axis only rotates the frame about that bond.
        y_axis = F.normalize(displacement, dim=-1)
        axes = torch.eye(3, dtype=displacement.dtype, device=displacement.device)
        reference = axes[y_axis.abs().argmin(dim=-1)]
        x_axis = F.normalize(torch.linalg.cross(y_axis, reference), dim=-1)
        z_axis = torch.linalg.cross(x_axis, y_axis)
        frame = torch.stack((x_axis, y_axis, z_axis), dim=-1)

        rotations = [scalar, frame]
        for degree in range(2, self.lmax + 1):
            coupling = getattr(self, f"coupling_{degree}").to(dtype=frame.dtype)
            rotations.append(torch.einsum("ija,eik,ejl,klb->eab", coupling, rotations[-1], frame, coupling))
        return tuple(rotations)


def rotate_features(features: Tensor, rotations: tuple[Tensor, ...]) -> Tensor:
    blocks = features.split([rotation.size(-1) for rotation in rotations], dim=1)
    return torch.cat([rotation @ block for rotation, block in zip(rotations, blocks)], dim=1)
