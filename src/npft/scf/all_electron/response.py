"""All-electron force changes at stationary SCF solutions, in atomic units.

Hold the Cartesian electric field fixed. The network derivative holds raw
moments fixed, while the physical energy derivatives hold Gaussian density
coefficients fixed. No derivative passes through the SCF iterations.
"""

import numpy as np
import torch
from pyscf import gto


@torch.enable_grad()
def band_force(model, basis, state, moments):
    """Explicit nuclear force from the occupied KS eigenvalue sum."""
    positions = state.positions.detach().requires_grad_(True)
    raw = moments.detach().index_select(0, state.channels)
    p = basis.project_with_tables(
        raw, torch.zeros_like(state.populations), state.slots, state.q, state.n_atoms
    )
    bands = model(
        positions,
        state.numbers,
        p.coefficients.flatten(0, -3),
        state.populations,
        atom_counts=(state.n_atoms,) * state.n_channels,
    )
    # At fixed moments the gauge term is independent of coordinates.
    energy = (2 if state.restricted else 1) * bands.sum()
    if not energy.requires_grad:
        return np.zeros((state.n_atoms, 3))
    (grad,) = torch.autograd.grad(energy, positions, allow_unused=True, materialize_grads=True)
    return -grad.detach().reshape(-1, state.n_atoms, 3).sum(0).cpu().numpy()


def electrostatic_change(mol, aux, charges, field, density):
    """Force difference from external and Hartree energies, including moving centres.

    density holds spin-summed coefficients in (zero, applied) order. Nuclear
    repulsion cancels. int2c2e_ip1 differentiates the first Gaussian in space.
    """
    z = mol.atom_charges()
    delta = density[1] - density[0]
    centers = aux.aoslice_by_atom()[:, 2]
    ip = gto.intor_cross("int2c2e_ip1", aux, gto.fakemol_for_charges(mol.atom_coords()), comp=3)
    electronic = z[:, None] * np.einsum("xij,i->jx", ip, delta)
    nuclear = -np.add.reduceat((ip @ z) * delta, centers, axis=1).T
    populations = np.add.reduceat(density[1] * charges, centers)
    applied = (z - populations)[:, None] * field
    # Both centres move in the symmetric Hartree quadratic form, cancelling 1/2.
    ipj = aux.intor("int2c2e_ip1", comp=3)
    pair = density[None] * (density @ ipj.transpose(0, 2, 1))
    hartree = np.add.reduceat(pair[:, 1] - pair[:, 0], centers, axis=1).T
    return electronic + nuclear + applied + hartree


def xc_change(mol, aux, density, restricted, level, radial_cache, h=2e-4):
    """Central differences of the XC energy change on displaced atomic grids."""
    import cupy as cp
    from gpu4pyscf.dft import numint

    from npft.scf.cuda_quadrature import ScreenedBasis
    from npft.scf.partition import integration_grid
    from npft.scf.radial import RadialBasis
    from npft.scf.source import cartesian

    xyz = mol.atom_coords()
    mol, aux = mol.copy(), aux.copy()
    transform = cartesian(aux)
    ni = numint.NumInt()
    basis_type = RadialBasis if radial_cache else ScreenedBasis
    coeff = density.sum(axis=1) if restricted else density.reshape(4, -1)
    coeff = cp.ascontiguousarray(cp.asarray(coeff))

    def difference(coords):
        mol.set_geom_(coords, unit="Bohr")
        aux.set_geom_(coords, unit="Bohr")
        targets, weights, _, keep = integration_grid(mol, level)
        rho = basis_type(aux, targets[keep], transform).density(coeff)
        rho *= (rho[:, 0] > 0)[:, None, :]
        # Evaluate zero and applied fields together with identical points and
        # weights, retaining both spin rows for unrestricted PBE.
        if restricted:
            packed = rho.transpose(1, 0, 2).reshape(4, -1)
            total = rho[:, 0]
        else:
            spin = rho.reshape(2, 2, 4, -1)
            packed = spin.transpose(1, 2, 0, 3).reshape(2, 4, -1)
            total = spin[:, :, 0].sum(axis=1)
        eps = ni.eval_xc_eff(
            "PBE", cp.ascontiguousarray(packed), deriv=1, xctype="GGA", spin=int(not restricted)
        )[0]
        energies = (eps.reshape(2, -1) * total) @ weights
        return energies[1] - energies[0]

    change = cp.empty(xyz.shape)
    for i, j in np.ndindex(xyz.shape):
        step = np.zeros_like(xyz)
        step[i, j] = h
        change[i, j] = (difference(xyz - step) - difference(xyz + step)) / (2 * h)
    return change.get()
