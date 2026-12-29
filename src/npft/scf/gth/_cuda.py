"""CUDA implementation for fresh atomic MINAO, local PBE quadrature and split electrostatics."""

import math
import time

import cupy as cp
import torch
from gpu4pyscf.dft import numint

from npft.scf.cuda_fields import CudaMolecularFields
from npft.scf.cuda_quadrature import ScreenedBasis
from npft.scf.driver import Cycle, SCFResult
from npft.scf.energy import harris_foulkes_total
from npft.scf.iteration import CudaDIIS, State, Timer, _packed_predictions, project

from ..atomic import add_spin_seed, minao
from ..corrections import radial_potential
from ..electrostatics import ionic
from ..ewald import Ewald
from ..integrals import Metric
from ..partition import quadrature
from ..radial import RadialBasis
from ..source import cartesian, seed_fit


class Fields(CudaMolecularFields):
    """GTH electrostatics and PBE quadrature for one fixed geometry."""

    def __init__(
        self,
        mol,
        aux,
        restricted,
        level,
        radial_cache,
        clock,
        stats,
        spin_seed=None,
    ):
        if not ScreenedBasis.supports(aux):
            raise ValueError("Need uncontracted spherical Gaussian shells through g")
        self.restricted = restricted
        transform = cartesian(aux)
        self.seed_products = minao(mol, restricted)
        clock.mark("minao_and_deposition_plan")
        targets, self.weights, st = quadrature(mol, level)
        self.points = targets[: len(self.weights)]
        clock.mark("partition")
        external, self.ion, ion_fft = ionic(mol, targets, st)
        # Discard numerically negligible points with a smooth weight taper.
        # In particular, this never prunes by the iterated density.
        original = len(self.weights)
        keep = cp.flatnonzero(cp.abs(self.weights) > 1.0e-14)
        self.points = self.points[keep]
        w = self.weights[keep]
        t = cp.clip((cp.abs(w) - 1.0e-14) / 9.0e-14, 0.0, 1.0)
        self.weights = w * t**3 * (10.0 + t * (-15.0 + 6.0 * t))
        self.weighted_external = external[keep] * self.weights
        self.seed = seed_fit(aux, self.seed_products)
        self.radial = radial_potential(mol, aux, self.seed_products, self.seed, targets, st, keep)
        # The perturbation cancels in the spin sum. Only the first XC
        # quadrature needs it, never the radial fit or the Hartree source.
        if spin_seed is not None:
            self.seed_products = add_spin_seed(self.seed_products, spin_seed)
        clock.mark("ionic")
        basis_type = RadialBasis if radial_cache else ScreenedBasis
        self.screened = basis_type(aux, self.points, transform, self.seed_products)
        self.ni = numint.NumInt()
        if not all(xc.on_gpu for xc, _ in self.ni._init_xcfuns("PBE", int(not restricted))):
            raise RuntimeError("GPU Libxc required")
        clock.mark("screening_plan")
        stats.update(
            original_points=original,
            points=len(self.points),
            ion_fft=ion_fft,
            max_neighbors=st.max_neighbors,
            tile_pairs=self.screened.n_pairs,
            radial_cache_bytes=self.screened.cache_bytes if radial_cache else 0,
        )


def _attempt(
    mol,
    model,
    basis,
    mode,
    attempt,
    pad,
    stats,
    *,
    profile,
    spin_seed,
    radial_cache,
    grid_level,
    max_cycle,
    density_tol,
    energy_tol,
    mixing,
    diis_space,
    callback,
):
    timer = Timer(profile)
    state = State(mol, basis, next(model.parameters()), mode)
    timer.mark("geometry")
    fields = Fields(mol, state.aux, state.restricted, grid_level, radial_cache, timer, stats, spin_seed)
    metric = Metric(state.aux)
    timer.mark("overlap")
    torch.cuda.empty_cache()
    seed = torch.as_tensor(fields.seed, device=state.positions.device)
    hartree = Ewald(state.aux, fields.screened.transform, pad=pad)
    stats.update(
        grid=hartree.mesh.grid.shape,
        short_nnz=hartree.short.nnz,
        short_pairs=hartree.pairs,
        naux=state.aux.nao,
        nnz=metric.data.nnz,
        atom_pairs=metric.pairs,
        fft=hartree.mesh.shape,
    )
    timer.mark("spectrum")
    history = []
    diis = CudaDIIS(diis_space)
    current = previous = None
    for i in range(1, max_cycle + 1):
        potential = hartree(seed if current is None else current.sum(0))
        timer.mark("hartree")
        x = current[:1] if current is not None and state.restricted else current
        f = project(fields, x, potential)
        del potential
        timer.mark("pbe_and_projection")
        [(bands, c)] = _packed_predictions([state], [f], model, basis)
        timer.mark("model")
        energy = harris_foulkes_total(bands.sum(), f.hartree_energy, f.xc_energy, f.xc_pairing, fields.ion)
        change = residual = energy.new_zeros(())
        if current is not None:
            delta = c - current
            dual, norm = metric.apply(torch.cat([delta, current])).chunk(2)
            norm2 = (current * norm).sum(1).clamp_min(1e-30)
            residual = ((delta * dual).sum(1).clamp_min(0) / norm2).sqrt().amax()
            change = energy - previous
        e, a, b, de, dr, finite = torch.stack(
            (energy, *bands.unbind(), change, residual, torch.isfinite(c).all())
        ).tolist()
        if not finite or not all(map(math.isfinite, (e, a, b, de, dr))):
            raise FloatingPointError(f"Nonfinite value on SCF cycle {i}")
        cycle = Cycle(i, e, (a, b), de if i > 1 else None, dr if i > 1 else None, attempt)
        history.append(cycle)
        if callback is not None:
            callback(cycle)
        converged = i > 1 and dr <= density_tol and abs(de) <= energy_tol
        if converged or i == max_cycle:
            timer.mark("mix_and_sync")
            stats.update(times=timer.report(), cycles=i, padding=pad, converged=converged)
            return SCFResult(
                converged,
                history,
                c.cpu().numpy(),
                f.moments.cpu().numpy(),
                attention=getattr(model, "attention", None),
                hartree="ewald",
                padding_bohr=pad,
            )
        current = c if i == 1 else diis.update(current + mixing * delta, dual)
        previous = energy
        timer.mark("mix_and_sync")


def solve(mol, model, basis, *, mode, pads, diagnostics, **options):
    device = next(model.parameters()).device
    attempts = []
    previous = None
    with (
        torch.cuda.device(device),
        cp.cuda.Device(device.index),
        torch.inference_mode(False),
        cp.cuda.Stream.from_external(torch.cuda.current_stream()),
    ):
        for attempt, pad in enumerate(pads, 1):
            stats = {}
            start = time.perf_counter()
            try:
                result = _attempt(
                    mol, model, basis, mode, attempt, pad, stats, profile=diagnostics is not None, **options
                )
            finally:
                cp.get_default_memory_pool().free_all_blocks()
                torch.cuda.empty_cache()
            stats["seconds"] = time.perf_counter() - start
            attempts.append(stats)
            result.initial_history = previous
            if result.converged:
                break
            previous = result.history
    if diagnostics is not None:
        diagnostics["attempts"] = attempts
    return result
