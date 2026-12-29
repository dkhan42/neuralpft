"""Fit the fixed SAD and elemental energy terms of a Gaussian delta model."""

from collections import defaultdict

import numpy as np
import torch
from pyscf import df, gto, scf
from pyscf.data.elements import ELEMENTS
from scipy.linalg import null_space

from .gaussian import read_gaussian_labels


def _atomic_profile(z, shells, charge_integrals, *, all_electron=False):
    """Fit spherical MINAO in the archived s shells at the reference atom's electron count."""
    symbol = ELEMENTS[z]
    atoms = [(symbol, (0, 0, 0))]
    if all_electron:
        from scf_traces.all_electron import BASIS, orbital_basis

        basis, pseudo = orbital_basis(BASIS, atoms), None
    else:
        basis, pseudo = "gth-tzvp", "gth-pbe"
    atom = gto.M(atom=atoms, basis=basis, pseudo=pseudo, spin=z % 2, verbose=0)
    electrons = atom.atom_charge(0) / 2
    dm = scf.hf.init_guess_by_minao(atom)
    dm *= electrons / np.sum(dm * atom.intor_symmetric("int1e_ovlp"))
    aux = df.addons.make_auxmol(atom, {symbol: [[0, [a, 1.0]] for degree, a in shells if degree == 0]})
    rhs = np.einsum("ij,ijk->k", dm, df.incore.aux_e2(atom, aux, intor="int3c1e", aosym="s1"))
    gram = aux.intor_symmetric("int1e_ovlp")
    q = charge_integrals[charge_integrals != 0]
    base = electrons * q / (q @ q)
    free = null_space(q[None, :])
    if free.shape[1]:
        coeff, *_ = np.linalg.lstsq(free.T @ gram @ free, free.T @ (rhs - gram @ base), rcond=1e-12)
        base += free @ coeff
    return base, electrons


def fit_sad_baseline(baseline, basis, train_samples=None, *, all_electron=False):
    """Fit atomic profiles. Supplying training rows also fits the elemental band-energy offsets."""
    elements = basis.atomic_numbers
    profiles = {}
    charges = []
    for z in elements:
        radial, charge = _atomic_profile(z, basis.shells[z], basis.charges[z], all_electron=all_electron)
        native = np.zeros_like(basis.charges[z])
        native[basis.charges[z] != 0] = radial
        profiles[z] = native
        charges.append(charge)
        buffer = baseline.radial_coefficients[z]
        buffer[: len(radial)].copy_(torch.as_tensor(radial))
        baseline.neutral_spin_counts[z] = charge

    metadata = {"density": "charge-constrained spherical isolated-atom MINAO", "elements": elements}
    if train_samples is None:
        return {**metadata, "energy_fit": None}

    by_archive = defaultdict(list)
    for sample in train_samples:
        by_archive[sample.archive].append(sample)
    design, labels = [], []
    for archive, samples in by_archive.items():
        counts = np.asarray(archive.trace.metadata["spin_electrons"])
        occupied = counts > 0
        if not occupied.any():
            continue
        composition = np.array([archive.species.count(z) for z in elements])
        scale = counts / (composition @ charges)
        profile = np.concatenate([profiles[z] for z in archive.species])
        moments, gauge, energy, _ = read_gaussian_labels(archive, samples)
        # Since q.c_SAD = N, c_SAD.m + N*g equals c_SAD.x + N*mu for
        # either the archive gauge (m, g) or the model's recentered gauge (x, mu).
        residual = energy - counts * gauge - (moments @ profile) * scale
        # Composition is fixed over these steps. Weighted means give exactly
        # the per-step least-squares solution with equal weight per sample.
        weight = np.sqrt(len(samples) / occupied.sum())
        design.extend(weight * scale[occupied, None] * composition)
        labels.extend(weight * residual[:, occupied].mean(axis=0))
    if design:
        offsets, _, rank, _ = np.linalg.lstsq(design, labels, rcond=None)
        baseline.energy_offsets[elements] = baseline.energy_offsets.new_tensor(offsets)
    else:
        rank = 0
    return {
        **metadata,
        "energy_fit": "training-step least squares",
        "composition_rank": int(rank),
        "training_steps": len(train_samples),
        "energy_offsets_ha": baseline.energy_offsets[elements].tolist(),
    }
