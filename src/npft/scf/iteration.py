"""Pulay mixing and spin-resolved predictions at a fixed potential."""

from collections import defaultdict

import cupy as cp
import torch
from pyscf import gto

from .corrections import seed_correction
from .fields import ProjectedField


class CudaDIIS:
    """Pulay extrapolation with the same absolute singular-mode cutoff as PySCF DIIS."""

    def __init__(self, space):
        self.space = space
        self.errors = []
        self.vectors = []

    def update(self, vector, error):
        if self.space < 2:
            return vector
        self.vectors.append(vector)
        self.errors.append(error.flatten())
        if len(self.errors) > self.space:
            self.errors.pop(0)
            self.vectors.pop(0)
        if len(self.errors) == 1:
            return vector
        errors = torch.stack(self.errors)
        h = errors.new_ones((len(errors) + 1, len(errors) + 1))
        h[0, 0] = 0
        h[1:, 1:] = errors @ errors.T
        values, axes = torch.linalg.eigh(h)
        inverse = torch.where(values.abs() > 1e-14, values.reciprocal(), 0.0)
        weights = axes[1:] @ (axes[0] * inverse)
        return (weights @ torch.stack(self.vectors).flatten(1)).view_as(vector)


def _packed_predictions(states, fields, model, basis):
    """A disconnected graph per occupied spin, with independent gauges and gradients."""
    raw, projected, shifts = [], [], []
    occupied = [s for s in states if s.n_channels]
    with torch.enable_grad():
        for s, f in zip(states, fields):
            if s.n_channels:
                m = f.moments.index_select(0, s.channels).to(s.positions.dtype).detach().requires_grad_(True)
                p = basis.project_with_tables(m, torch.zeros_like(s.populations), s.slots, s.q, s.n_atoms)
                raw.append(m)
                projected.append(p.coefficients.flatten(0, -3))
                shifts.append(p.gauge_average * s.populations)
        if occupied:
            band = model(
                torch.cat([s.positions for s in occupied]),
                torch.cat([s.numbers for s in occupied]),
                torch.cat(projected),
                torch.cat([s.populations for s in occupied]),
                atom_counts=tuple(s.n_atoms for s in occupied for _ in range(s.n_channels)),
            )
            band = band + torch.cat(shifts)
            densities = iter(torch.autograd.grad(band.sum(), raw))
            bands = iter(band.detach().double().split([s.n_channels for s in occupied]))
    outputs = []
    for s, f in zip(states, fields):
        b, c = f.moments.new_zeros(2), torch.zeros_like(f.moments)
        if s.n_channels:
            bs, cs = next(bands), next(densities).double()
            if s.restricted:
                b, c = bs.expand_as(b), cs.expand_as(c)
            else:
                b.index_copy_(0, s.channels, bs)
                c.index_copy_(0, s.channels, cs)
        outputs.append((b, c))
    return outputs


class Timer:
    """Use stream events to separate physical fields from the unmodified network."""

    def __init__(self, enabled):
        self.enabled = enabled
        self.events = []
        self.mark("start")

    def mark(self, stage):
        if not self.enabled:
            return
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        self.events.append((stage, event))

    def report(self):
        if not self.enabled:
            return {}
        self.events[-1][1].synchronize()
        secs = defaultdict(float)
        for (_, a), (stage, b) in zip(self.events, self.events[1:]):
            secs[stage] += a.elapsed_time(b) / 1000
        return dict(secs)


class State:
    """The same spin and gauge convention consumed by _packed_predictions."""

    def __init__(self, mol, basis, like, mode):
        elements = mol.elements
        species = tuple(map(gto.charge, elements))
        self.n_atoms = len(species)
        self.restricted = mode == "rks"
        spins = [0] if self.restricted else [i for i, n in enumerate(mol.nelec) if n]
        self.channels = torch.tensor(spins, dtype=torch.long, device=like.device)
        self.n_channels = len(spins)
        self.populations = like.new_tensor([mol.nelec[i] for i in spins])
        self.positions = like.new_tensor(mol.atom_coords()).repeat(len(spins), 1)
        self.numbers = torch.tensor(species, device=like.device).repeat(len(spins))
        self.slots, self.q = basis.projection_tables(species, like)
        self.aux = basis.pyscf_molecule(species, mol.atom_coords())


def project(fields, x, potential):
    v, eh = potential
    if x is None:
        rho = fields.screened.seed_density(fields.seed_products)
        sample, de = seed_correction(fields, rho)
        eh = eh + torch.from_dlpack(de)
    else:
        rho = fields.screened.density(cp.from_dlpack(x))
        sample = cp.zeros_like(fields.weights)
    weak, _, exc, pairing = fields._integrate(slice(None), rho, sample)
    m = torch.from_dlpack(fields.screened.moments(weak)) + v
    return ProjectedField(m.expand(2, -1), eh, torch.from_dlpack(exc), torch.from_dlpack(pairing))
