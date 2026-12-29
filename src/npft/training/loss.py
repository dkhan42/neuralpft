"""Spin-resolved Sobolev and direct total-energy objectives."""

from collections import defaultdict

import numpy as np
import torch
from pyscf.data.nist import BOHR, HARTREE2EV


def fit_offsets(model, basis, archives, fields):
    """Fit a composition baseline on training energies only, in hartree."""
    elements = basis.atomic_numbers
    counts = np.array([[a.species.count(z) for z in elements] for a in archives])
    labels = [fields.total_energy_ha(a) for a in archives]
    offsets = np.linalg.lstsq(counts, labels, rcond=None)[0]
    table = model.sad_baseline.energy_offsets
    table[elements] = table.new_tensor(offsets)


def packed(groups):
    """Build a disjoint graph for each occupied spin at each selected step."""
    xyz, species, inputs, sizes = [], [], [], []
    for group in groups:
        n = group.electrons.numel()
        xyz.append(group.positions.repeat(n, 1))
        species.extend(group.species * n)
        inputs.append(group.projected.coefficients.flatten(0, -3))
        sizes.extend([len(group.species)] * n)
    populations = torch.cat([g.electrons.flatten() for g in groups])
    return (
        torch.cat(xyz),
        torch.tensor(species, device=populations.device),
        torch.cat(inputs),
        populations,
        tuple(sizes),
    )


def direct_energy(model, groups):
    """Average spin invariants per atom before the nonlinear energy readout."""
    xyz, z, x, counts, sizes = packed(groups)
    dtype = next(model.parameters()).dtype
    features, _ = model._encode(xyz.to(dtype), z, x.to(dtype), counts[:, None].to(dtype), atom_counts=sizes)
    invariants = model._invariants(features)
    lengths = [g.electrons.numel() * len(g.species) for g in groups]
    # The residual head predicts eV, while the fitted offsets are in hartree.
    values = []
    for part, atoms, group in zip(invariants.split(lengths), z.split(lengths), groups, strict=True):
        n = len(group.species)
        combined = part.view(group.electrons.numel(), n, -1).mean(0)
        residual = model.readout(combined).sum() / HARTREE2EV
        values.append(residual.double() + model.sad_baseline.energy_offsets[atoms[:n]].double().sum())
    return torch.stack(values)


def selected(sample, last_n):
    return not last_n or sample.step.row >= len(sample.archive.trace.steps) - last_n


def response_loss(error, moments, q, gram):
    """Density change error per squared potential step, averaged over adjacent pairs and occupied spins."""
    dc = error.diff(dim=0)
    squared = ((dc @ gram) * dc).sum(-1).clamp_min(0)
    # Use native Gaussian moments and project out a spatially constant potential.
    dm = moments.detach().diff(dim=0)
    dm = dm - ((dm @ q) / (q @ q)).unsqueeze(-1) * q
    return (squared / (dm.square().sum(-1) + 1e-8)).mean()


def batch_loss(model, basis, fields, batch, config, force_fraction):
    by_archive = defaultdict(list)
    for s in batch:
        by_archive[s.archive].append(s)
    settings = config.train
    derivative = settings.needs_density
    groups = [
        fields.read_direct(a, samples, basis)
        if config.objective == "direct"
        else fields.read(a, samples, basis, derivative, response=bool(settings.response_weight))
        for a, samples in by_archive.items()
    ]
    if config.objective == "direct":
        energy = direct_energy(model, groups)
        targets = energy.new_tensor([fields.total_energy_ha(a) for a in by_archive])
        mae = (energy - targets).abs().mean()
        return mae * HARTREE2EV, {"energy_mae_mha": mae.detach() * 1000}

    xyz, z, coefficients, counts, sizes = packed(groups)
    shift = torch.cat([g.projected.gauge_average.flatten() for g in groups])
    energy = model(xyz, z, coefficients, counts, atom_counts=sizes) + counts * shift
    target = torch.cat([g.band_reference.flatten() for g in groups])
    # Each step has equal weight, irrespective of the number of occupied spins.
    parts = (energy - target).abs().split([g.electrons.numel() for g in groups])
    band = torch.cat([p.view_as(g.electrons).mean(1) for p, g in zip(parts, groups, strict=True)]).mean()
    metrics = {"eigenvalue_sum_mae_mha": band.detach() * 1000}
    loss = settings.band_weight * band
    if not derivative:
        return loss, metrics

    densities = torch.autograd.grad(energy.sum(), [g.moments for g in groups], create_graph=model.training)
    norms, forces, responses = [], [], []
    for (a, samples), g, pred in zip(by_archive.items(), groups, densities, strict=True):
        error = pred.double() - g.density_reference
        if settings.density_weight or settings.response_weight:
            gram = torch.as_tensor(fields.overlap(a, basis), device=pred.device, dtype=torch.float64)
        if settings.response_weight:
            responses.append(response_loss(error, g.moments, g.charge_integrals, gram))
        if settings.density_weight:
            norms.append(((error @ gram) * error).sum(-1).clamp_min(0).mean(1))
        if settings.force_weight:
            total = error.sum(1)
            if a.trace.metadata["mode"] == "rks" and error.shape[1] == 1:
                total = 2 * total
            keep = [i for i, s in enumerate(samples) if selected(s, settings.force_last_n)]
            if keep:
                forces.append(total[keep] @ fields.electronic_force_integrals(a, basis))
    if norms:
        density = torch.cat(norms).mean()
        metrics["density_l2_squared"] = density.detach()
        loss = loss + settings.density_weight * density
    if responses:
        response = torch.stack(responses).mean()
        metrics["response_loss"] = response.detach()
        loss = loss + settings.response_weight * response
    if settings.force_weight:
        # Normalize over eligible steps in the entire split, including batches without labels.
        mae = loss.new_zeros(())
        if forces:
            denom = len(batch) * force_fraction
            mse = sum(f.square().mean(1).sum() for f in forces) / denom
            mae = sum(f.detach().abs().mean(1).sum() for f in forces) / denom
            loss = loss + settings.force_weight * mse
        metrics["electronic_force_mae_ev_angstrom"] = mae * (HARTREE2EV / BOHR)
    return loss, metrics
