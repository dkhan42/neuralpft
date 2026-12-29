"""Atomic all-electron start, screened PBE and orbital-free SCF on CUDA."""

import math
import time
from copy import deepcopy

import cupy as cp
import numpy as np
import torch
from gpu4pyscf.dft import numint
from gpu4pyscf.scf.hf import _atomic_minao_configs
from pyscf import gto

from npft.scf.corrections import radial_potential
from npft.scf.cuda_fields import CudaMolecularFields, _seed_products
from npft.scf.cuda_quadrature import ScreenedBasis, SeedProducts
from npft.scf.driver import Cycle, SCFResult
from npft.scf.energy import harris_foulkes_total
from npft.scf.integrals import Metric
from npft.scf.iteration import CudaDIIS, State, Timer, _packed_predictions, project
from npft.scf.partition import integration_grid
from npft.scf.radial import RadialBasis
from npft.scf.source import cartesian, seed_fit

from .electrostatics import Coulomb
from .response import band_force, electrostatic_change, xc_change


def _spherical_sp(atom, dm):
    """Remove roundoff from neutral-atom MINAO, rejecting real non-s/p content."""
    loc = atom.ao_loc_nr()
    result = np.zeros_like(dm)
    for i in range(atom.nbas):
        degree = atom.bas_angular(i)
        if degree > 1:
            continue
        sl = slice(loc[i], loc[i + 1])
        n, k = 2 * degree + 1, atom.bas_nctr(i)
        block = dm[sl, sl].reshape(k, n, k, n)
        radial = np.trace(block, axis1=1, axis2=3) / n
        result[sl, sl] = np.kron(radial, np.eye(n))
    if not np.allclose(dm, result, atol=1e-10, rtol=0):
        raise ValueError(f"Cannot represent {atom.atom_symbol(0)} MINAO with local spherical s/p products")
    return result


def _minao(mol, restricted):
    """Retain the neutral RKS guess even for an ion, as in scf-traces."""
    symbols = mol.elements
    fractions = np.array([0.5, 0.5]) if restricted else np.asarray(mol.nelec) / mol.atom_charges().sum()
    table = {}
    for symbol, (_, _, dm) in _atomic_minao_configs(mol).items():
        atom = gto.M(
            atom=[(symbol, (0, 0, 0))],
            basis={symbol: mol._basis[symbol]},
            spin=gto.charge(symbol) % 2,
            verbose=0,
        )
        radial = _spherical_sp(atom, dm.get())
        pair = _seed_products(atom, cp.asarray(fractions[:, None, None] * radial))
        if pair is None:
            raise ValueError(f"Missing MINAO products for {symbol}")
        table[symbol] = pair
    parts = [table[s] for s in symbols]
    return SeedProducts(
        np.repeat(np.arange(len(parts)), [len(p.degree) for p in parts]),
        np.concatenate([p.degree for p in parts]),
        np.concatenate([p.alpha for p in parts]),
        cp.concatenate([p.coefficients for p in parts], axis=1),
    )


class Fields(CudaMolecularFields):
    """Reuse the weak PBE contraction. Nuclear moments bypass quadrature."""

    def __init__(self, mol, aux, restricted, level, cache, timer, stats):
        if not ScreenedBasis.supports(aux):
            raise ValueError("Need uncontracted spherical Gaussian shells through g")
        self.restricted = restricted
        self.seed_products = _minao(mol, restricted)
        self.seed = seed_fit(aux, self.seed_products)
        timer.mark("minao")
        targets, self.weights, stencil, keep = integration_grid(mol, level)
        self.points = targets[keep]
        self.weighted_external = cp.zeros_like(self.weights)
        self.radial = radial_potential(mol, aux, self.seed_products, self.seed, targets, stencil, keep)
        timer.mark("partition_and_seed_correction")
        basis_type = RadialBasis if cache else ScreenedBasis
        self.screened = basis_type(aux, self.points, cartesian(aux), self.seed_products)
        self.ni = numint.NumInt()
        if not all(xc.on_gpu for xc, _ in self.ni._init_xcfuns("PBE", int(not restricted))):
            raise RuntimeError("GPU Libxc required")
        stats.update(
            points=len(self.weights),
            max_neighbors=stencil.max_neighbors,
            radial_cache_bytes=self.screened.cache_bytes if cache else 0,
        )
        timer.mark("screening_plan")


def _run(
    mol,
    model,
    basis,
    mode,
    field,
    forces,
    response,
    initial_density,
    pad,
    grid_level,
    radial_cache,
    max_cycle,
    density_tol,
    energy_tol,
    mixing,
    diis_space,
    callback,
    stats,
    timer,
):
    state = State(mol, basis, next(model.parameters()), mode)
    timer.mark("geometry")
    fields = Fields(mol, state.aux, state.restricted, grid_level, radial_cache, timer, stats)
    metric = Metric(state.aux)
    timer.mark("overlap")
    coulomb = Coulomb(state.aux, basis, field, pad)
    seed = torch.as_tensor(fields.seed, device=state.positions.device)
    stats.update(
        naux=state.aux.nao,
        fft=coulomb.operator.mesh.shape,
        short_pairs=coulomb.operator.pairs,
        short_nnz=coulomb.operator.short.nnz,
    )
    timer.mark("electrostatics_setup")

    diis = CudaDIIS(diis_space)
    history = []
    current = previous = None
    if initial_density is not None:
        current = torch.as_tensor(initial_density, dtype=torch.float64, device=seed.device).detach()
        if current.shape != (2, state.aux.nao) or not torch.isfinite(current).all():
            raise ValueError("initial_density must contain two finite spin densities in the checkpoint basis")
        if state.restricted and not torch.allclose(current[0], current[1]):
            raise ValueError("RKS needs identical initial spin densities")
        charges = current.new_tensor(np.concatenate([basis.charges[int(z)] for z in mol.atom_charges()]))
        if not torch.allclose(current @ charges, current.new_tensor(mol.nelec), rtol=1e-5, atol=1e-5):
            raise ValueError("Initial density has different spin populations")
    for i in range(1, max_cycle + 1):
        potential = coulomb(seed if current is None else current.sum(0))
        timer.mark("hartree")
        x = current[:1] if current is not None and state.restricted else current
        f = project(fields, x, potential)
        timer.mark("pbe_and_projection")
        [(bands, c)] = _packed_predictions([state], [f], model, basis)
        timer.mark("model")
        energy = harris_foulkes_total(bands.sum(), f.hartree_energy, f.xc_energy, f.xc_pairing, coulomb.ion)
        change = residual = energy.new_zeros(())
        if current is not None:
            delta = c - current
            dual, norm = metric.apply(torch.cat([delta, current])).chunk(2)
            norm2 = (current * norm).sum(1).clamp_min(1e-30)
            residual = ((delta * dual).sum(1).clamp_min(0) / norm2).sqrt().amax()
            if previous is not None:
                change = energy - previous
        e, a, b, de, dr, finite = torch.stack(
            (energy, *bands.unbind(), change, residual, torch.isfinite(c).all())
        ).tolist()
        if not finite or not all(map(math.isfinite, (e, a, b, de, dr))):
            raise FloatingPointError(f"Nonfinite value on SCF cycle {i}")
        cycle = Cycle(i, e, (a, b), de if i > 1 else None, dr if i > 1 else None)
        history.append(cycle)
        if callback is not None:
            callback(cycle)
        converged = i > 1 and dr <= density_tol and abs(de) <= energy_tol
        if converged or i == max_cycle:
            timer.mark("mix_and_sync")
            break
        current = c if current is None else diis.update(current + mixing * delta, dual)
        previous = energy
        timer.mark("mix_and_sync")

    hf = None
    if converged and forces and not (response and any(field)):
        hf = coulomb.forces(c.sum(0)).cpu().numpy()
        if not np.isfinite(hf).all():
            raise FloatingPointError("Nonfinite Hellmann-Feynman forces")
        timer.mark("hellmann_feynman")
    band = None
    if converged and response:
        # Rebuild the moments at the final unmixed output, matching the
        # density used for the other derivatives even at finite tolerance.
        final = project(fields, c[:1] if state.restricted else c, coulomb(c.sum(0)))
        band = band_force(model, basis, state, final.moments)
        timer.mark("band_force")
    stats.update(times=timer.report(), cycles=i, converged=converged)
    result = SCFResult(
        converged,
        history,
        c.cpu().numpy(),
        f.moments.cpu().numpy(),
        attention=getattr(model, "attention", None),
        hartree="ewald",
        padding_bohr=pad,
        forces_ha_bohr=hf,
        force_method="hellmann-feynman" if hf is not None else None,
    )
    return result, band


def _solve(mol, model, basis, *, field, tight, stats, profile, **options):
    if tight:
        # Preserve the caller's weights, dtype and device, including for
        # subsequent lower-precision calls made with the same checkpoint.
        if next(model.parameters()).dtype != torch.float64:
            model = deepcopy(model).double()
        if any(b.is_floating_point() and b.dtype != torch.float64 for b in basis.buffers()):
            basis = deepcopy(basis).double()
    response = tight and any(field)
    result, band = _run(
        mol, model, basis, field=field, response=response, stats=stats, timer=Timer(profile), **options
    )
    if not response or not result.converged:
        return result

    # Keep the callback scoped to the requested field. The independent
    # reference has its own history and is never a fallback for a failed SCF.
    stats["zero_field"] = {}
    zero, band0 = _run(
        mol,
        model,
        basis,
        field=(0.0, 0.0, 0.0),
        response=True,
        stats=stats["zero_field"],
        timer=Timer(profile),
        **dict(options, callback=None, initial_density=None),
    )
    result.zero_field_history = zero.history
    if not zero.converged:
        result.converged = stats["converged"] = False
        return result

    start = time.perf_counter()
    species = tuple(map(int, mol.atom_charges()))
    aux = basis.pyscf_molecule(species, mol.atom_coords())
    charges = np.concatenate([basis.charges[z] for z in species])
    density = np.stack([zero.density_coefficients, result.density_coefficients])
    electrostatic = electrostatic_change(mol, aux, charges, np.asarray(field), density.sum(axis=1))
    xc = xc_change(
        mol, aux, density, options["mode"] == "rks", options["grid_level"], options["radial_cache"]
    )
    result.forces_ha_bohr = zero.forces_ha_bohr + (band - band0) + electrostatic + xc
    if not np.isfinite(result.forces_ha_bohr).all():
        raise FloatingPointError("Nonfinite field-response forces")
    result.force_method = "field-response"
    stats["response_seconds"] = time.perf_counter() - start
    return result


def solve(mol, model, basis, *, diagnostics=None, **options):
    device = next(model.parameters()).device
    stats = diagnostics if diagnostics is not None else {}
    with (
        torch.cuda.device(device),
        cp.cuda.Device(device.index),
        torch.inference_mode(False),
        cp.cuda.Stream.from_external(torch.cuda.current_stream()),
    ):
        start = time.perf_counter()
        try:
            result = _solve(mol, model, basis, **options, stats=stats, profile=diagnostics is not None)
        finally:
            cp.get_default_memory_pool().free_all_blocks()
            torch.cuda.empty_cache()
        stats["seconds"] = time.perf_counter() - start
        return result
