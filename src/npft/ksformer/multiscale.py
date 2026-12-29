"""Multiscale KSFormer edges. Geometry, moments and near-field subtraction use FP64.

The far field is a sum of Gaussian Gram products on occupied grid nodes.
For fixed density and polynomial spatial extent there are O(N) entries per
level and O(log N) levels. Never construct the atom-by-atom kernel matrix.
"""

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from ._sparse import FixedGram, Sparse, csr_pair
from .graph import MolecularEdges, _radius_pairs, molecular_edges

_HALF_WIDTH = 8
_RATIO = 1 / 16  # Gaussian widths double, so the envelope decays as r^-4.
_PAIR_LIMIT = 64  # Bound the small-graph shortcut independently of the physical switch.


def _down(t):
    """Quintic step from one to zero with zero slope and curvature at both ends."""
    t = t.clamp(0, 1)
    return (1 - t) ** 3 * (1 + 3 * t + 6 * t * t)


def _stencil(p, b, length):
    h = _HALF_WIDTH
    # Positive tensor-product C2 basis. Only occupied nodes are materialized.
    # The exact integral of exp(-2|x-a|²) exp(-2|x-b|²) is proportional to exp(-|a-b|²).
    step = math.sqrt(math.pi / (2 * h * math.sqrt(2.0)))
    u = p / (length * step)
    base = u.detach().floor().long()
    offsets = torch.arange(1 - h, h + 1, device=p.device)
    delta = (u - base)[:, :, None] - offsets
    a = torch.exp(-2 * (delta * step).square()) * _down(delta.abs() - (h - 1))
    a = a / torch.linalg.vector_norm(a, dim=-1, keepdim=True)
    width = 2 * h
    # Encode a grid point by (batch, ix, iy, iz) in a fixed-width integer key.
    lower = base.amin(0)
    shape = (base.amax(0) - lower) + width
    if math.prod(shape.tolist()) * (int(b.max()) + 1) >= 2**63:
        raise OverflowError("Grid index exceeded int64")

    def keys(ijk):
        i, j, k = ijk.unbind(-1)
        return (i * shape[1] + j) * shape[2] + k

    origin = keys(base - lower) + b * shape.prod()
    steps = keys(torch.cartesian_prod(*(offsets + h - 1,) * 3))
    nodes, inverse = torch.unique((origin[:, None] + steps).flatten(), return_inverse=True)
    phi = (a[:, 0, :, None, None] * a[:, 1, None, :, None] * a[:, 2, None, None, :]).reshape(len(p), -1)

    def overlap(src, dst):
        # Dot product of two separable stencils, O(3 * width) per sparse correction.
        j = (base[src] - base[dst])[:, :, None] + (offsets + h - 1)
        y = a[dst].gather(-1, j.clamp(0, width - 1))
        return (a[src] * y * ((j >= 0) & (j < width))).sum(-1).prod(-1)

    return phi, inverse, len(nodes), overlap


class _Gram:
    """One sparse Phi Phi^T. Reuse both CSR directions at fixed CUDA geometry."""

    def __init__(self, phi, nodes, size, atoms):
        self.fixed = phi.is_cuda and not phi.requires_grad and max(len(atoms), size) < 2**31
        if self.fixed:
            self.matrices = csr_pair(phi, nodes, size, atoms)
        else:
            self.weights = phi.flatten()
            self.nodes, self.size, self.atoms = nodes, size, atoms

    def __call__(self, x):
        if self.fixed:
            return FixedGram.apply(x.contiguous(), *self.matrices)
        values = Sparse.apply(self.weights, self.nodes, self.atoms, self.size, x)
        return Sparse.apply(self.weights, self.atoms, self.nodes, len(x), values)


class _FarKernel:
    """Apply (1 - near) * sum_k (1-rho) rho^k exp(-r^2 / L_k^2) to atom features."""

    def __init__(self, positions, batch, edges, inner, outer):
        length = outer - inner
        rho = _RATIO
        self.batch = batch
        self.graphs = int(batch.max()) + 1
        ix = torch.arange(len(positions), device=positions.device)
        src = self.source = torch.cat((ix, edges.source))
        dst = self.target = torch.cat((ix, edges.target))
        distance = (positions[edges.source] - positions[edges.target]).norm(dim=1)
        remove = torch.cat((positions.new_ones(len(ix)), _down((distance - inner) / length)))

        # Close broad Gaussians with 1 - u, u = |x_i - x_j|^2 / 4^k.
        # The pair gate turns on only when both atoms satisfy the expansion
        # bound (weighted error <= 8 R^4 / 2^(8k)). Remote spectators can
        # add levels but cannot change the approximation for existing pairs.
        x = positions / length
        d2 = x.square().sum(1)
        radius = (1 + d2).sqrt()
        start = 1 + (4 * radius + (8e13 * radius**4) ** (1 / 8)).log2()
        levels = math.ceil(float(start.max().detach()))
        right = torch.cat((torch.ones_like(d2[:, None]), x, d2[:, None]), 1)
        pair_d2 = (x[src] - x[dst]).square().sum(1)
        self.polynomials = []

        def taylor(a, b, gate):
            # Five separable terms for gate_i gate_j (a - b |x_i - x_j|^2).
            left = torch.cat(((a - b * d2)[:, None], 2 * b * x, -b * right[:, :1]), 1)
            self.polynomials.append((left * gate[:, None], right * gate[:, None]))
            return gate[src] * gate[dst] * (a - b * pair_d2)

        # Sum the infinite polynomial tail using two geometric series.
        coeff = taylor(rho**levels, (1 - rho) / (1 - rho / 4) * (rho / 4) ** levels, torch.ones_like(d2))
        atoms = ix.repeat_interleave((2 * _HALF_WIDTH) ** 3)
        self.layers = []
        for k in range(levels):
            phi, nodes, size, overlap = _stencil(positions, batch, length * 2**k)
            weight = (1 - rho) * rho**k
            gate = _down(start - k)
            active = bool((gate > 0).any())
            if active:
                coeff = coeff + taylor(weight, weight / 4**k, gate)
            # Subtract the same discretized kernel used for the moments,
            # including its self term. Analytic Gaussians would leak locally.
            coeff = coeff + weight * (overlap(src, dst) * (1 - gate[src] * gate[dst]))
            self.layers.append((_Gram(phi, nodes, size, atoms), weight, gate if active else None))
        self.subtract = coeff * remove

    def __call__(self, x):
        result = -torch.zeros_like(x).index_add(0, self.target, self.subtract[:, None] * x[self.source])
        for left, right in self.polynomials:
            moments = x.new_zeros(self.graphs, 5, x.shape[1]).index_add(
                0, self.batch, right[:, :, None] * x[:, None, :]
            )
            result = result + (left[:, :, None] * moments[self.batch]).sum(1)
        for gram, weight, gate in self.layers:
            value = gram(x)
            if gate is not None:
                value = value - gate[:, None] * gram(gate[:, None] * x)
            result = result + weight * value
        return result


@dataclass
class PooledEdges:
    """Additional sources have no incoming edges, residuals or readout."""

    edges: MolecularEdges
    kernel: _FarKernel
    targets: Tensor
    mass: Tensor
    isotropic: int

    def sources(self, features):
        # Recompute the pooled scalar channels after each block's conditioning.
        pooled = self.kernel(features[:, 0].double())[self.targets] / self.mass[:, None]
        zeros = features.new_zeros(len(pooled), features.shape[1] - 1, features.shape[2])
        extra = torch.cat((pooled.to(features)[:, None], zeros), dim=1)
        return torch.cat((features, extra))

    def encoding(self, radial, rotations):
        # Use the large-distance limit of the existing radial basis. If the
        # centroid cancels, keep only l=0 at both ends of the SO(2) message.
        n = len(self.targets)
        radial = torch.cat((radial[:-n], torch.zeros_like(radial[-n:])))
        if self.isotropic:

            def scalar_only(matrix):
                tail = matrix.new_zeros((self.isotropic, *matrix.shape[1:]))
                tail[:, 0, 0] = 1
                return torch.cat((matrix[: -self.isotropic], tail))

            rotations = type(rotations)(*(scalar_only(m) for m in rotations))
        return radial, rotations


def multiscale_edges(
    positions: Tensor,
    batch: Tensor,
    inner: float,
    outer: float,
    *,
    atom_counts: tuple[int, ...] | None = None,
) -> MolecularEdges | PooledEdges:
    """Return the original ordered edges on the plateau, else a cell list and far sources."""
    if max(atom_counts or (len(positions),)) <= _PAIR_LIMIT:
        edges = molecular_edges(positions, batch, None, atom_counts=atom_counts)
        if not (edges.distance > inner).any():
            return edges

    first, second = _radius_pairs(positions, batch, outer)
    src, dst = torch.cat((first, second)), torch.cat((second, first))
    v = positions[src] - positions[dst]
    r = v.norm(dim=1)
    if (r == 0).any():
        raise ValueError("Atoms in a molecule must have distinct positions")
    edges = MolecularEdges(src, dst, v, r, _down((r - inner) / (outer - inner)))
    counts = torch.bincount(batch)
    # Ignore roundoff from self/near subtraction on fully covered targets,
    # including compact graphs sharing a batch with an extended graph.
    covered = torch.bincount(dst[r <= inner], minlength=len(positions)) == counts[batch] - 1
    if covered.all():
        return edges

    x = positions.double()
    kernel = _FarKernel(x, batch, edges, inner, outer)
    mean = x.new_zeros(len(counts), 3).index_add(0, batch, x) / counts.clamp_min(1)[:, None]
    dx = x - mean[batch]
    moments = kernel(torch.cat((x.new_ones(len(x), 1), dx), 1))
    raw = moments[:, 0]
    # C2 at zero mass, even if cancellation produces a negative last bit.
    mass = (raw.square() + 1e-20).sqrt()
    weight = (raw.clamp_min(0).pow(3) / mass.square()).masked_fill(covered, 0)
    delta = (moments[:, 1:] - raw[:, None] * dx) / mass[:, None]
    alpha = _down(2 - delta.square().sum(1) / (0.25 * outer) ** 2)
    directed, isotropic = weight * alpha, weight * (1 - alpha)
    j, k = torch.where(directed > 0)[0], torch.where(isotropic > 0)[0]
    targets = torch.cat((j, k))
    if not len(targets):
        return edges
    dummy = x.new_tensor([0.0, outer, 0.0]).expand(len(k), 3)
    disp = torch.cat((delta[j], dummy)).to(positions)
    extra = MolecularEdges(
        torch.arange(len(targets), device=x.device) + len(x),
        targets,
        disp,
        disp.norm(dim=1),
        torch.cat((directed[j], isotropic[k])).to(positions),
    )
    combined = MolecularEdges(*(torch.cat(pair) for pair in zip(edges, extra)))
    return PooledEdges(combined, kernel, targets, mass[targets], len(k))
