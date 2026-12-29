"""Fixed-basis, atom-local MINAO products and cell lists."""

from itertools import product

import cupy as cp
import numpy as np
from gpu4pyscf.scf.hf import _atomic_minao_configs
from pyscf import gto

from npft.scf.cuda_fields import _seed_products
from npft.scf.cuda_quadrature import SeedProducts


def neighbors(centers, targets, radius):
    """Fixed-radius cell list. Return center indices for each target, by distance."""
    buckets = {}
    for i, b in enumerate(np.floor(centers / radius).astype(np.int64)):
        buckets.setdefault(tuple(b), []).append(i)
    offsets = np.array(list(product((-1, 0, 1), repeat=3)))
    for point in targets:
        cell = np.floor(point / radius).astype(np.int64)
        idx = np.array([i for b in cell + offsets for i in buckets.get(tuple(b), ())], dtype=np.int32)
        d2 = np.sum((centers[idx] - point) ** 2, axis=1)
        keep = np.flatnonzero(d2 <= radius**2)
        yield idx[keep[np.argsort(d2[keep], kind="stable")]]


def add_spin_seed(products, spin_seed):
    """Insert opposite s-p products into the two MINAO rows in atom order."""
    atom, alpha, coefficients = spin_seed
    i = np.searchsorted(products.atom, atom, side="right")
    degree = products.degree[:i]
    j = int(((degree + 1) * (degree + 2) // 2).sum())
    delta = cp.asarray(coefficients.ravel())
    rows = products.coefficients
    return SeedProducts(
        np.insert(products.atom, i, np.full(len(alpha), atom)),
        np.insert(products.degree, i, np.ones(len(alpha), dtype=np.int32)),
        np.insert(products.alpha, i, alpha),
        cp.concatenate((rows[:, :j], cp.stack((delta, -delta)), rows[:, j:]), axis=1),
    )


def minao(mol, restricted):
    """Construct only atomic matrices. Match GPU4PySCF 1.9.3 RKS and UKS spin rules."""
    symbols = mol.elements
    # The small ANO projection and solve are performed once per distinct element.
    atoms = _atomic_minao_configs(mol)
    if restricted:
        fractions = cp.asarray([0.5, 0.5])
    else:
        total = cp.hstack([atoms[s][0] for s in symbols]).sum()
        fractions = (cp.asarray(mol.nelec, dtype=cp.float64) / mol.nelectron) * (mol.nelectron / total)
    table = {}
    for s, (_, _, dm) in atoms.items():
        atom = gto.M(atom=[(s, (0, 0, 0))], basis={s: mol._basis[s]}, spin=gto.charge(s) % 2, verbose=0)
        pair = _seed_products(atom, dm[None, :, :] * fractions[:, None, None])
        if pair is None:
            raise ValueError(f"No local s/p MINAO representation for {s}")
        table[s] = pair
    blocks = [table[s] for s in symbols]
    return SeedProducts(
        np.repeat(np.arange(len(blocks)), [len(b.degree) for b in blocks]),
        np.concatenate([b.degree for b in blocks]),
        np.concatenate([b.alpha for b in blocks]),
        cp.concatenate([b.coefficients for b in blocks], axis=1),
    )
