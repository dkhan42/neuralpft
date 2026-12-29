"""Load a trained model and calculate molecular observables from XYZ coordinates."""

import argparse
import json
from contextlib import closing
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from pyscf import gto
from pyscf.data.elements import ELEMENTS

from .data.gaussian import GaussianSamples
from .scf import all_electron, gth
from .training.config import Config
from .training.dataset import index
from .training.engine import load_run
from .training.loss import direct_energy


@dataclass
class NeuralPFT:
    """A trained model, its Gaussian basis and the corresponding reference settings."""

    config: Config
    model: torch.nn.Module
    basis: torch.nn.Module

    @classmethod
    def load(cls, directory, device=None, *, double=False):
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        instance = cls(*load_run(directory, device))
        if double:
            instance.model.double()
            instance.basis.double()
        return instance

    @property
    def device(self):
        return next(self.model.parameters()).device

    def _molecule(self, xyz, charge, spin):
        if self.device.type != "cuda":
            raise ValueError("Inference from XYZ requires the CUDA installation and a CUDA device")
        xyz = Path(xyz)
        if not xyz.is_file():
            raise FileNotFoundError(xyz)
        if self.config.data.all_electron:
            mol = all_electron.make_molecule(xyz, charge=charge, spin=spin)
        else:
            mol = gto.M(
                atom=str(xyz),
                unit="Angstrom",
                basis="gth-tzvp",
                pseudo="gth-pbe",
                charge=charge,
                spin=spin,
                verbose=0,
            )
        missing = set(mol.elements) - {ELEMENTS[z] for z in self.basis.atomic_numbers}
        if missing:
            raise ValueError(f"Elements absent from the training set: {sorted(missing)}")
        return mol

    def scf(self, xyz, *, charge=0, spin=0, **options):
        """Return the SCF history, total energy (Ha), spin densities and dipole (e bohr).

        spin is the integer electron count difference N_alpha - N_beta.
        For all-electron models, field_au is a Cartesian vector and forces are
        returned in Ha/bohr by default. GTH accepts a UKS spin_seed_atom.
        """
        if self.config.objective == "direct":
            raise ValueError("Use predict() for direct total-energy checkpoints")
        mol = self._molecule(xyz, charge, spin)
        solver = all_electron if self.config.data.all_electron else gth
        result = solver.run_scf(mol, self.model, self.basis, **options)
        if result.converged:
            # Integrals are centered on the nuclear centroid. Restore the XYZ
            # origin for charged systems using the integrated electron density.
            positions = mol.atom_coords()
            species = tuple(gto.charge(x) for x in mol.elements)
            geometry = SimpleNamespace(species=species, trace=SimpleNamespace(coordinates_bohr=positions))
            q = np.concatenate([self.basis.charges[z] for z in species])
            r = self.basis.dipole_integrals(geometry) + q[:, None] * positions.mean(axis=0)
            result.dipole_au = mol.atom_charges() @ positions - result.density_coefficients.sum(0) @ r
        return result

    @torch.no_grad()
    def predict(self, geometry, *, charge=None, spin=None):
        """Predict a direct energy in hartree from a trace or the MINAO potential of an XYZ file."""
        if self.config.objective != "direct":
            raise ValueError("Use scf() for potential functional checkpoints")
        if Path(geometry).suffix == ".npz":
            if charge is not None or spin is not None:
                raise ValueError("A trace already specifies charge and spin")
            archives, samples = index(geometry, self.config, self.basis)
            with closing(GaussianSamples(self.device)) as fields:
                group = fields.read_direct(archives[0], samples, self.basis)
        else:
            mol = self._molecule(geometry, charge or 0, spin or 0)
            group = self._initial(mol)
        return float(direct_energy(self.model, [group])[0])

    def _initial(self, mol):
        """Project the initial field using the same Ewald operators as SCF."""
        import cupy as cp

        from .scf.iteration import State, Timer, project

        with (
            torch.cuda.device(self.device),
            cp.cuda.Device(self.device.index),
            cp.cuda.Stream.from_external(torch.cuda.current_stream()),
        ):
            state = State(mol, self.basis, next(self.model.parameters()), "uks" if mol.spin else "rks")
            if self.config.data.all_electron:
                from .scf.all_electron._cuda import Fields
                from .scf.all_electron.electrostatics import Coulomb

                fields = Fields(mol, state.aux, state.restricted, 3, True, Timer(False), {})
                potential = Coulomb(state.aux, self.basis, (0.0, 0.0, 0.0), 16.0)
            else:
                from .scf.ewald import Ewald
                from .scf.gth._cuda import Fields

                fields = Fields(mol, state.aux, state.restricted, 3, True, Timer(False), {})
                potential = Ewald(state.aux, fields.screened.transform, pad=15.0)
            seed = torch.as_tensor(fields.seed, device=self.device)
            physical = project(fields, None, potential(seed)).moments
            moments = physical[:1] if state.restricted else physical
            counts = moments.new_tensor(mol.nelec[: len(moments)])
            numbers = tuple(gto.charge(x) for x in mol.elements)
            p = self.basis.project(moments, torch.zeros_like(counts), numbers)
            return SimpleNamespace(
                species=numbers,
                positions=state.positions[: mol.natm],
                electrons=counts.float(),
                projected=p._replace(coefficients=p.coefficients.float()),
            )


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run a trained NeuralPFT checkpoint on an XYZ geometry.")
    parser.add_argument("run", type=Path)
    parser.add_argument("xyz", type=Path)
    parser.add_argument("--charge", type=int, default=0)
    parser.add_argument("--spin", type=int, default=0, help="N_alpha minus N_beta")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--field-au", nargs=3, type=float, metavar=("X", "Y", "Z"))
    parser.add_argument("--force-method", choices=("hf", "auto", "response"))
    parser.add_argument("--no-forces", action="store_true")
    parser.add_argument(
        "--spin-seed-atom", type=int, help="Zero-based GTH carbon index for a broken-symmetry guess"
    )
    parser.add_argument("--mode", choices=("rks", "uks"))
    parser.add_argument("--max-cycle", type=int)
    parser.add_argument("--density-tol", type=float)
    parser.add_argument("--energy-tol", type=float)
    parser.add_argument("--diis-space", type=int)
    parser.add_argument("--mixing", type=float)
    parser.add_argument("--output", type=Path, help="Write the SCF report as JSON")
    parser.add_argument("--double", action="store_true", help="Use double precision for model inference")
    parser.add_argument(
        "--initial-density", type=Path, help="All-electron spin coefficients from a previous field (.npy)"
    )
    parser.add_argument("--density", type=Path, help="Save the two spin coefficient arrays as .npy")
    args = parser.parse_args(argv)
    if not args.device.startswith("cuda") or not torch.cuda.is_available():
        parser.error("SCF requires CUDA. Install the cuda12 extra and check the NVIDIA driver.")
    try:
        engine = NeuralPFT.load(args.run, args.device, double=args.double)
        options = {
            key: value
            for key, value in vars(args).items()
            if value is not None
            and key in {"mode", "max_cycle", "density_tol", "energy_tol", "diis_space", "mixing"}
        }
        if engine.config.data.all_electron:
            if args.spin_seed_atom is not None:
                parser.error("--spin-seed-atom requires a GTH checkpoint")
            if args.initial_density:
                options["initial_density"] = np.load(args.initial_density, allow_pickle=False)
            options.update(
                field_au=args.field_au or (0.0, 0.0, 0.0),
                forces=not args.no_forces,
                force_method=args.force_method or "auto",
            )
        else:
            if args.field_au or args.force_method or args.initial_density:
                parser.error("Field, density restart and force options require an all-electron checkpoint")
            options["spin_seed_atom"] = args.spin_seed_atom
        result = engine.scf(args.xyz, charge=args.charge, spin=args.spin, **options)
        report = {
            "converged": result.converged,
            "energy_ha": result.energy_ha,
            "iterations": result.iterations,
            "attention": result.attention,
            "cycles": [asdict(c) for c in result.history],
        }
        if result.initial_history:
            report["initial_cycles"] = [asdict(c) for c in result.initial_history]
        if result.zero_field_history:
            report["zero_field_cycles"] = [asdict(c) for c in result.zero_field_history]
        if result.dipole_au is not None:
            report["dipole_au"] = result.dipole_au.tolist()
        if result.forces_ha_bohr is not None:
            report["forces_ha_bohr"] = result.forces_ha_bohr.tolist()
            report["force_method"] = result.force_method
        if args.density:
            if result.converged:
                np.save(args.density, result.density_coefficients)
        text = json.dumps(report, indent=2, allow_nan=False)
        if args.output:
            args.output.write_text(text + "\n")
        else:
            print(text)
        return 0 if result.converged else 1
    except (ValueError, OSError, ImportError) as exc:
        parser.error(str(exc))
