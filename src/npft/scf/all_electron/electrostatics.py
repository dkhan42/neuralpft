"""Open-boundary nuclear and electronic Coulomb terms in the checkpoint basis."""

from types import SimpleNamespace

import cupy as cp
import numpy as np
import torch
from pyscf import gto

from npft.scf.ewald import Ewald
from npft.scf.source import tables

# Narrow normalized Gaussians approximate point evaluation. They enter only
# the Ewald operator. Its mesh samples the analytically *smoothed* functions.
_ALPHA = 1.0e12
_Q = (2 * np.pi / _ALPHA) ** 0.75  # Integral of an L2-normalized s probe.
_OMEGA = 0.36


def _with_probes(aux):
    """Insert one s and three real p functions per site, retaining native order."""
    shells = {symbol: rows + [[0, [_ALPHA, 1.0]], [1, [_ALPHA, 1.0]]] for symbol, rows in aux._basis.items()}
    full = gto.M(atom=aux._atom, unit="Bohr", basis=shells, spin=aux.spin, verbose=0)
    _, degree, exponent = tables(full)
    probe = exponent == _ALPHA
    angular = np.repeat(degree, 2 * degree + 1)
    mask = np.repeat(probe, 2 * degree + 1)
    s = np.flatnonzero(mask & (angular == 0))
    p = np.flatnonzero(mask & (angular == 1))
    keep = np.flatnonzero(~mask)
    if (
        len(s) != aux.natm
        or len(p) != 3 * aux.natm
        or len(keep) != aux.nao
        or any(not np.array_equal(x[~probe], y) for x, y in zip(tables(full), tables(aux)))
    ):
        raise ValueError("Could not preserve auxiliary shell order when adding nuclear probes")
    return full, s, p, keep


def _remove_short_self(blocks, s):
    """Zero only the s-probe diagonal in packed diagonal atom blocks.

    Subtracting the full narrow-probe self energy after contraction would
    cancel terms of order sqrt(alpha). The smooth self term is finite.
    """
    offsets = []
    for i, j, ni, _, _, start in blocks.meta.get():
        if i == j:
            lo, hi = np.searchsorted(s, (i, i + ni))
            offsets.extend(start + (ni + 1) * (s[lo:hi] - i))
    if len(offsets) != len(s):
        raise RuntimeError("Incomplete Ewald self-interaction table")
    blocks.data[cp.asarray(offsets)] = 0.0


class Coulomb:
    """One matrix-free Ewald operator for charged nuclei, Hartree and forces."""

    def __init__(self, aux, basis, field, pad):
        full, s, p, keep = _with_probes(aux)
        self.operator = Ewald(full, h=0.90, omega=_OMEGA, pad=pad, rc=22.0)
        _remove_short_self(self.operator.short, s)
        self.keep = torch.as_tensor(keep, device="cuda")
        self.p = torch.as_tensor(p, device="cuda")
        z = torch.as_tensor(aux.atom_charges(), device="cuda", dtype=torch.float64)
        self.source = z.new_zeros(full.nao)
        self.source[torch.as_tensor(s, device="cuda")] = -z / _Q
        potential, energy = self.operator(self.source)
        self.source.zero_()
        # Each half of the smoothed pair has exponent beta.
        beta = _ALPHA / (1.0 + _ALPHA / (2.0 * _OMEGA**2))
        self.ion = energy - 0.5 * (z @ z) * np.sqrt(2.0 * beta / np.pi)
        self.external = potential[self.keep]
        # d(s/Q)/dR = sqrt(alpha) p/Q in PySCF real (x,y,z) order.
        self.force_scale = z[:, None] * (np.sqrt(_ALPHA) / _Q)
        self.ionic_force = self.force_scale * potential[self.p].reshape(-1, 3)

        if any(field):
            xyz = aux.atom_coords()
            species = tuple(map(int, aux.atom_charges()))
            geometry = SimpleNamespace(species=species, trace=SimpleNamespace(coordinates_bohr=xyz))
            # The training dipole table is about the centroid. Translate the
            # electronic and nuclear field energy to the fixed laboratory origin.
            q = np.concatenate([basis.charges[a] for a in species])
            r = basis.dipole_integrals(geometry) + q[:, None] * xyz.mean(0)
            self.external += z.new_tensor(r @ np.asarray(field))
            self.ion -= z @ z.new_tensor(xyz @ np.asarray(field))
            self.ionic_force += z[:, None] * z.new_tensor(field)

    def __call__(self, density):
        """Return bare nuclear + applied + Hartree moments and Hartree energy."""
        self.source[self.keep] = density
        potential, energy = self.operator(self.source)
        return self.external + potential[self.keep], energy

    def forces(self, density):
        """Use the unmixed output density, which can differ from the last input."""
        self.source[self.keep] = density
        potential, _ = self.operator(self.source)
        return self.ionic_force + self.force_scale * potential[self.p].reshape(-1, 3)
