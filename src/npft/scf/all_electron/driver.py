"""All-electron entry points. Import CUDA code only for a solve."""

import math
from pathlib import Path


def make_molecule(atom, *, charge=0, spin=0, unit="Angstrom"):
    """Build a spherical PBE/sigma-TZHF molecule from PySCF atoms or an XYZ file."""
    from pyscf import gto
    from scf_traces.all_electron import BASIS, orbital_basis

    atoms = gto.format_atom(str(atom) if isinstance(atom, Path) else atom, unit=unit)
    return gto.M(
        atom=atoms, unit="Bohr", basis=orbital_basis(BASIS, atoms), charge=charge, spin=spin, verbose=0
    )


def _validate_molecule(mol, basis, mode):
    from pyscf import gto
    from scf_traces.all_electron import BASIS, orbital_basis

    if mol.cart or mol._pseudo or mol._ecp or mol.nelectron < 1:
        raise ValueError("Expected a spherical all-electron molecule with at least one electron")
    if mode not in ("rks", "uks") or (mode == "rks" and mol.spin):
        raise ValueError("Expected a spin-compatible RKS or UKS mode")
    expected = orbital_basis(BASIS, mol._atom)
    for symbol in set(mol.elements):
        if mol._basis.get(symbol) != expected[symbol]:
            raise ValueError(f"Expected sigma-TZHF orbitals for {symbol}")
        degrees = {degree for degree, _ in basis.shells.get(gto.charge(symbol), ())}
        if 0 not in degrees or max(degrees) > 4:
            raise ValueError(f"Checkpoint basis for {symbol} needs an s shell and supports up to g")


def run_scf(
    mol,
    model,
    basis,
    *,
    mode=None,
    field_au=(0.0, 0.0, 0.0),
    forces=True,
    initial_density=None,
    force_method="auto",
    padding_bohr=16.0,
    grid_level=3,
    radial_cache=True,
    max_cycle=None,
    density_tol=None,
    energy_tol=None,
    mixing=0.5,
    diis_space=6,
    callback=None,
    diagnostics=None,
):
    """Solve from atomic MINAO. Return an npft.scf.driver.SCFResult.

    field_au is a uniform electric field in the input Cartesian frame.
    The electron potential is +field_au . r with a fixed origin at zero.
    At zero field the force is always Hellmann-Feynman (HF). At nonzero
    field, auto adds the energy-gradient force change to a separate zero-field
    HF solution. Set force_method="hf" for direct HF at the applied field.
    "response" selects the same tight FP64 settings even at zero field.
    For field continuation, initial_density accepts the two spin coefficient
    arrays returned at the same geometry and basis. DIIS starts afresh.
    forces=False skips force work and the reference solve entirely.
    """
    if model.training:
        raise ValueError("Call model.eval() before SCF inference")
    if next(model.parameters()).device.type != "cuda":
        raise ValueError("All-electron SCF requires a CUDA model")
    mode = mode or ("uks" if mol.spin else "rks")
    _validate_molecule(mol, basis, mode)
    baseline = getattr(model, "sad_baseline", None)
    if baseline is not None:
        for z in set(map(int, mol.atom_charges())):
            if float(baseline.neutral_spin_counts[z]) != z / 2:
                raise ValueError(f"Expected an all-electron SAD population for Z={z}")
    field = tuple(float(x) for x in field_au)
    if len(field) != 3 or not all(math.isfinite(x) for x in field):
        raise ValueError("field_au requires three finite Cartesian components")
    if force_method not in ("auto", "hf", "response"):
        raise ValueError("force_method must be auto, hf or response")
    tight = forces and (force_method == "response" or (force_method == "auto" and any(field)))
    if max_cycle is None:
        max_cycle = 80 if tight else 60
    if density_tol is None:
        density_tol = 1e-8 if tight else 1e-4
    if energy_tol is None:
        energy_tol = 1e-10 if tight else 1e-5
    if (
        not all(math.isfinite(x) and x > 0 for x in (padding_bohr, density_tol, energy_tol))
        or not 0 < mixing <= 1
        or max_cycle < 1
        or diis_space < 0
        or grid_level < 0
    ):
        raise ValueError("Invalid SCF grid, convergence or mixing settings")

    from ._cuda import solve

    return solve(
        mol,
        model,
        basis,
        mode=mode,
        field=field,
        initial_density=initial_density,
        forces=forces,
        tight=tight,
        pad=padding_bohr,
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
    """Process geometries in order with fresh MINAO and one shared field."""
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
