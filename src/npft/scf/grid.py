"""Uniform orthorhombic real-space grids in atomic units."""

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor


@dataclass(frozen=True)
class UniformGrid:
    """A grid whose origin is the location of its first sample, in Bohr."""

    shape: tuple[int, int, int]
    spacing_bohr: tuple[float, float, float]
    origin_bohr: tuple[float, float, float]

    def __post_init__(self):
        if len(self.shape) != 3 or any(not isinstance(n, int) or n < 1 for n in self.shape):
            raise ValueError("shape must contain three positive integers")
        if len(self.spacing_bohr) != 3 or any(not math.isfinite(h) or h <= 0 for h in self.spacing_bohr):
            raise ValueError("spacing_bohr must contain three positive finite spacings")
        if len(self.origin_bohr) != 3 or any(not math.isfinite(x) for x in self.origin_bohr):
            raise ValueError("origin_bohr must contain three finite coordinates")

    @property
    def voxel_volume(self) -> float:
        return math.prod(self.spacing_bohr)

    def axes(self, *, dtype: torch.dtype, device: torch.device | str) -> tuple[Tensor, ...]:
        return tuple(
            origin + step * torch.arange(size, dtype=dtype, device=device)
            for origin, step, size in zip(self.origin_bohr, self.spacing_bohr, self.shape)
        )


def _grid(positions, spacing: float, padding: float) -> UniformGrid:
    lower, upper = positions.min(axis=0), positions.max(axis=0)
    center = (upper + lower) / 2
    shape = tuple(math.ceil(length / spacing) + 1 for length in upper - lower + 2 * padding)
    origin = tuple(float(value) for value in center - spacing * (np.asarray(shape) - 1) / 2)
    return UniformGrid(shape, (spacing,) * 3, origin)


def convolve(density: Tensor, kernel: Tensor, fft_shape: tuple[int, int, int]) -> Tensor:
    """Apply a precomputed isolated Coulomb spectrum on the last three axes."""
    spectrum = torch.fft.rfftn(density, s=fft_shape, dim=(-3, -2, -1))
    padded = torch.fft.irfftn(spectrum * kernel, s=fft_shape, dim=(-3, -2, -1))
    nx, ny, nz = density.shape[-3:]
    return padded[..., :nx, :ny, :nz].contiguous()
