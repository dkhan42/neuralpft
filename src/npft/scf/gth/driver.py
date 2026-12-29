"""Fresh-start molecular SCF. Import CUDA extensions only when a solve is requested."""

import math


def _validate_molecule(mol, basis, mode):
    from pyscf import gto

    if mol.cart or mode not in ("rks", "uks") or (mode == "rks" and mol.spin):
        raise ValueError("Expected spherical AOs and a spin-compatible RKS or UKS mode")
    if mol.nelectron < 1:
        raise ValueError("The local MINAO guess requires electrons.")
    for symbol in set(mol.elements):
        pseudo = gto.basis.load_pseudo("gth-pbe", symbol)
        orbitals = gto.basis.load("gth-tzvp", symbol)
        if mol._pseudo.get(symbol) != pseudo or mol._basis.get(symbol) != orbitals:
            raise ValueError(f"Expected GTH-TZVP and GTH-PBE for {symbol}")
        degrees = {degree for degree, _ in basis.shells.get(gto.charge(symbol), ())}
        if 0 not in degrees or max(degrees) > 4:
            raise ValueError(f"Checkpoint basis for {symbol} needs an s shell and supports up to g")


def _spin_seed(mol, atom, amplitude):
    """Cartesian Gaussian products for +2 eta (2s)(normal . 2p) in alpha."""
    import numpy as np
    from pyscf import gto

    if isinstance(atom, bool) or not isinstance(atom, (int, np.integer)) or not 0 <= atom < mol.natm:
        raise ValueError("spin_seed_atom must be a zero-based atom index")
    if mol.atom_pure_symbol(atom) != "C":
        raise ValueError("spin_seed_atom must select a GTH carbon")
    if mol.natm < 3 or not min(mol.nelec):
        raise ValueError("The spin seed requires two neighbours and two occupied spin channels")
    if not math.isfinite(amplitude) or not amplitude:
        raise ValueError("spin_seed_amplitude must be finite and nonzero")
    offset = mol.atom_coords() - mol.atom_coord(atom)
    distances = np.linalg.norm(offset, axis=1)
    distances[atom] = np.inf
    i, j = np.argsort(distances, kind="stable")[:2]
    normal = np.cross(offset[i], offset[j])
    length = np.linalg.norm(normal)
    if length <= 1e-10 * distances[i] * distances[j]:
        raise ValueError("The two nearest neighbours must define a non-collinear plane with the carbon")
    normal /= length

    # In GTH-TZVP the first contractions of the first s and p shells are
    # the valence 2s and 2p orbitals. Use the same normalization as MINAO.
    start, stop = mol.aoslice_by_atom()[atom, :2]

    def radial(degree):
        shell = next(k for k in range(start, stop) if mol.bas_angular(k) == degree)
        alpha = mol.bas_exp(shell)
        return alpha, mol.bas_ctr_coeff(shell)[:, 0] * gto.gto_norm(degree, alpha) * gto.cart2sph(degree)[
            0, 0
        ]

    s, cs = radial(0)
    p, cp = radial(1)
    exponents = np.add.outer(s, p).ravel()
    # The symmetric s-p and p-s entries contribute equally.
    coefficients = 2 * amplitude * np.outer(cs, cp).reshape(-1, 1) * normal
    return atom, exponents, coefficients


def run_scf(
    mol,
    model,
    basis,
    *,
    mode=None,
    dm0=None,
    guess="minao",
    spin_seed_atom=None,
    spin_seed_amplitude=0.05,
    padding_bohr=None,
    grid_level=3,
    radial_cache=True,
    max_cycle=60,
    density_tol=1e-4,
    energy_tol=1e-5,
    mixing=0.5,
    diis_space=6,
    callback=None,
    retry=True,
    diagnostics=None,
):
    """Solve one GTH-TZVP/GTH-PBE molecule on the checkpoint's CUDA device.

    Always build local atomic MINAO products. The Ewald mesh uses 15 bohr of
    padding per side and one optional fresh attempt at 16 bohr. Explicit
    padding disables that retry. Only the initial MINAO fit needs a radial
    correction. Later cycles use the Ewald potential and energy directly.
    Results and callbacks use SCFResult and Cycle from npft.scf.driver. Pass a dict as
    diagnostics to collect per-attempt CUDA timings and operator sizes.
    Set radial_cache=False to recompute the auxiliary Gaussians on every
    contraction. The default caches screened FP64 exponentials per attempt.
    Set spin_seed_atom to a zero-based carbon index for a UKS start with
    opposite 2s-2p density-matrix perturbations normal to the local bond plane.
    """
    if dm0 is not None or guess != "minao":
        raise ValueError("GTH inference requires the MINAO initial guess")
    if model.training:
        raise ValueError("Call model.eval() before SCF inference")
    if next(model.parameters()).device.type != "cuda":
        raise ValueError("Subquadratic SCF requires a CUDA model.")
    mode = mode or ("uks" if mol.spin or spin_seed_atom is not None else "rks")
    _validate_molecule(mol, basis, mode)
    spin_seed = None
    if spin_seed_atom is not None:
        if mode != "uks":
            raise ValueError("spin_seed_atom requires UKS")
        spin_seed = _spin_seed(mol, spin_seed_atom, spin_seed_amplitude)
    elif spin_seed_amplitude != 0.05:
        raise ValueError("Set spin_seed_atom to use spin_seed_amplitude")
    pad = 15.0 if padding_bohr is None else padding_bohr
    if (
        not all(math.isfinite(x) and x > 0 for x in (pad, density_tol, energy_tol))
        or not 0 < mixing <= 1
        or max_cycle < 1
        or diis_space < 0
        or grid_level < 0
    ):
        raise ValueError("Invalid SCF grid, convergence or mixing settings")
    pads = (pad, 16.0) if retry and padding_bohr is None and max_cycle > 1 else (pad,)
    from ._cuda import solve

    return solve(
        mol,
        model,
        basis,
        mode=mode,
        pads=pads,
        spin_seed=spin_seed,
        grid_level=grid_level,
        radial_cache=radial_cache,
        max_cycle=max_cycle,
        density_tol=density_tol,
        energy_tol=energy_tol,
        mixing=mixing,
        diis_space=diis_space,
        callback=callback,
        diagnostics=diagnostics,
    )


def run_scf_batch(molecules, model, basis, *, modes=None, callback=None, diagnostics=None, **options):
    """Solve in input order, one geometry at a time. Callback receives (index, cycle)."""
    mols = list(molecules)
    inputs = list(zip(mols, modes if modes is not None else [None] * len(mols), strict=True))
    results = []
    if diagnostics is not None:
        diagnostics["molecules"] = []
    for i, (mol, mode) in enumerate(inputs):
        hook = (lambda cycle, index=i: callback(index, cycle)) if callback is not None else None
        if diagnostics is not None:
            options["diagnostics"] = {}
            diagnostics["molecules"].append(options["diagnostics"])
        results.append(run_scf(mol, model, basis, mode=mode, callback=hook, **options))
    return results
