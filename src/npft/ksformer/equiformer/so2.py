"""Mix spherical features of equal order in an edge-aligned frame."""

import math

import torch
from torch import Tensor, nn


class OrderConvolution(nn.Module):
    """Apply a complex linear map to the two real components of an order."""

    def __init__(self, degree_count: int, in_channels: int, out_channels: int):
        super().__init__()
        self.out_channels = out_channels
        self.linear = nn.Linear(degree_count * in_channels, 2 * degree_count * out_channels, bias=False)
        with torch.no_grad():
            self.linear.weight.mul_(1 / math.sqrt(2))

    def forward(self, pair: Tensor) -> Tensor:
        real, imaginary = self.linear(pair.unflatten(1, (2, -1)).flatten(2)).chunk(2, dim=-1)
        mixed = torch.stack((real[:, 0] - imaginary[:, 1], real[:, 1] + imaginary[:, 0]), dim=1)
        return mixed.reshape(len(pair), pair.shape[1], self.out_channels)


class SO2Convolution(nn.Module):
    """Mix selected edge-frame orders and restore the full degree layout."""

    def __init__(self, lmax: int, in_channels: int, out_channels: int, *, mmax: int | None = None):
        super().__init__()
        mmax = lmax if mmax is None else mmax
        if not 0 <= mmax <= lmax:
            raise ValueError("mmax must be between zero and lmax")
        self.out_channels = out_channels
        self.n_components = (lmax + 1) ** 2
        self.zero_order = nn.Linear((lmax + 1) * in_channels, (lmax + 1) * out_channels)
        self.nonzero_orders = nn.ModuleList()

        centers = [degree * (degree + 1) for degree in range(lmax + 1)]
        packing = centers.copy()
        self.group_sizes = [len(centers)]
        for order in range(1, mmax + 1):
            degree_centers = centers[order:]
            packing.extend(index + order for index in degree_centers)
            packing.extend(index - order for index in degree_centers)
            degree_count = len(degree_centers)
            self.group_sizes.append(2 * degree_count)
            self.nonzero_orders.append(OrderConvolution(degree_count, in_channels, out_channels))

        pack = torch.tensor(packing)
        self.register_buffer("pack", pack, persistent=False)
        self.register_buffer("unpack", pack.argsort() if mmax == lmax else None, persistent=False)

    def forward(self, features: Tensor, *, packed: bool = False) -> Tensor:
        """With packed rotations, keep the retained orders contiguous on both sides."""
        compact = features if packed else features[:, self.pack]
        zero, *pairs = compact.split(self.group_sizes, dim=1)
        zero = self.zero_order(zero.flatten(1)).reshape(len(features), zero.shape[1], self.out_channels)
        groups = [zero, *(layer(pair) for layer, pair in zip(self.nonzero_orders, pairs))]
        mixed = torch.cat(groups, dim=1)
        if packed:
            return mixed
        if self.unpack is not None:
            return mixed[:, self.unpack]
        return mixed.new_zeros((len(features), self.n_components, self.out_channels)).index_copy_(
            1,
            self.pack,
            mixed,
        )
