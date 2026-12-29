"""Read paired Gaussian labels directly from scf-traces v1 archives."""

import json
import math
import os
from collections import Counter, OrderedDict
from dataclasses import dataclass
from tempfile import SpooledTemporaryFile
from typing import NamedTuple

import numpy as np
import torch
from e3nn import o3
from pyscf import gto, lib
from pyscf.data.elements import ELEMENTS
from pyscf.symm.sph import real_sph_vec
from torch import Tensor, nn


class ProjectedPotential(NamedTuple):
    coefficients: Tensor
    gauge_average: Tensor


@dataclass(frozen=True)
class GaussianStep:
    index: int
    row: int


@dataclass
class GaussianTrace:
    metadata: dict
    atomic_numbers: np.ndarray
    coordinates_bohr: np.ndarray
    steps: list[GaussianStep]
    shells: dict
    n_functions: int
    file_version: tuple


def _file_version(stat):
    return stat.st_ino, stat.st_size, stat.st_mtime_ns


def read_header(path):
    """Index the archive without inflating any AO arrays or per-step coefficient tensors."""
    with path.open("rb") as stream, np.load(stream, allow_pickle=False) as data:
        version = _file_version(os.fstat(stream.fileno()))
        if "metadata_json" not in data.files:
            raise ValueError(f"Missing trace metadata in {path}")
        meta = json.loads(data["metadata_json"].item())
        projection = meta.get("gaussian_projection")
        if projection is None and "gaussian_steps" not in data.files:
            return None
        if (
            data["schema_version"].item() != 1
            or not isinstance(projection, dict)
            or projection.get("format_version") != 1
            or projection.get("basis") != "gaussian-plus-diffuse"
            or projection.get("spherical_order") != "PySCF real spherical, shell-major"
            or projection.get("label_source") != "unmixed physical KS diagonalization"
            or projection.get("gauge") != "sum of cubic cutoff envelopes"
        ):
            raise ValueError(f"Unsupported Gaussian coefficient convention in {path}")
        required = {
            "gaussian_steps",
            "steps",
            "vks_moments",
            "vks_gauge_ha",
            "density_coefficients",
            "band_energy_ha",
        }
        if missing := required.difference(data.files):
            raise ValueError(f"Missing Gaussian pair arrays in {path}: {sorted(missing)}")
        indices = data["gaussian_steps"]
        if (
            indices.ndim != 1
            or indices.dtype != np.int64
            or not len(indices)
            or len(np.unique(indices)) != len(indices)
            or not np.array_equal(indices, data["steps"])
        ):
            raise ValueError(f"Gaussian rows do not match unique SCF steps in {path}")
        numbers, coords = data["atomic_numbers"], data["coordinates_bohr"]
    if (
        numbers.ndim != 1
        or not len(numbers)
        or not np.issubdtype(numbers.dtype, np.integer)
        or not ((numbers >= 1) & (numbers <= 118)).all()
        or coords.shape != (len(numbers), 3)
        or not np.isfinite(coords).all()
    ):
        raise ValueError(f"Invalid geometry in {path}")
    by_atom = [[] for _ in numbers]
    previous = (-1, -1)
    for atom, degree, exponent in projection["shells"]:
        if (
            not 0 <= atom < len(numbers)
            or degree < 0
            or (atom, degree) < previous
            or not math.isfinite(exponent)
            or exponent <= 0
        ):
            raise ValueError(f"Invalid or unordered Gaussian shells in {path}")
        by_atom[atom].append((degree, exponent))
        previous = atom, degree
    size = sum(2 * degree + 1 for shells in by_atom for degree, _ in shells)
    if size != projection["n_functions"] or not all(by_atom):
        raise ValueError(f"Gaussian shell count disagrees with archive dimension in {path}")
    shells_by_element = {}
    for z, shells in zip(numbers, by_atom, strict=True):
        shells = tuple(shells)
        if shells_by_element.setdefault(int(z), shells) != shells:
            raise ValueError(f"Inconsistent Gaussian shells for element {z} in {path}")
    keys = ("converged", "basis", "pseudopotential", "xc", "charge", "spin", "mode", "spin_electrons")
    if any(k not in meta for k in keys) or len(meta["spin_electrons"]) != 2:
        raise ValueError(f"Incomplete spin or SCF metadata in {path}")
    metadata = {k: meta[k] for k in keys}
    metadata["initial_guess"] = meta.get("initial_guess")
    metadata["all_electron"] = meta.get("all_electron", False)
    return GaussianTrace(
        metadata,
        numbers,
        coords,
        [GaussianStep(int(i), r) for r, i in enumerate(indices)],
        shells_by_element,
        size,
        version,
    )


def _harmonic_rotations(lmax):
    # Both conventions are orthonormal. Determine the small per-degree orthogonal
    # maps once from the two libraries' own real spherical harmonics.
    directions = np.random.default_rng(0).normal(size=(max(64, 8 * lmax + 4), 3))
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    native = real_sph_vec(directions, lmax, reorder_p=True)
    target = o3.spherical_harmonics(
        list(range(lmax + 1)), torch.from_numpy(directions), normalize=False, normalization="integral"
    ).numpy()
    return [
        torch.from_numpy(
            np.linalg.lstsq(y.T, target[:, degree * degree : (degree + 1) ** 2], rcond=None)[0].T.copy()
        )
        for degree, y in enumerate(native)
    ]


class ArchiveGaussianBasis(nn.Module):
    """Pack archived moments into KSFormer channels and expose their density derivative."""

    def __init__(self, archives, *, lmax=None):
        super().__init__()
        self.shells = {}
        for archive in archives:
            for z, shells in archive.trace.shells.items():
                if self.shells.setdefault(z, shells) != shells:
                    raise ValueError(f"Incompatible Gaussian shells for element {z} in {archive.path}")
        self.atomic_numbers = sorted(self.shells)
        # Preserve the full shell layout for density targets, integrals and SCF.
        # Only the angular channels entering KSFormer are capped.
        archive_lmax = max(degree for shells in self.shells.values() for degree, _ in shells)
        self._components = (archive_lmax + 1) ** 2
        self.lmax = archive_lmax if lmax is None else min(lmax, archive_lmax)
        self.radial_features = max(
            max(Counter(degree for degree, _ in shells).values()) for shells in self.shells.values()
        )
        for degree, rot in enumerate(_harmonic_rotations(self.lmax)):
            self.register_buffer(f"rotation_{degree}", rot, persistent=False)
        self.slots = {}
        self.charges = {}
        for z, shells in self.shells.items():
            radial = Counter()
            slots, q = [], []
            for degree, exponent in shells:
                slots.extend(
                    m * self.radial_features + radial[degree]
                    for m in range(degree * degree, (degree + 1) ** 2)
                )
                radial[degree] += 1
                if degree == 0:
                    q.append(gto.gto_norm(0, exponent) * (math.pi / exponent) ** 1.5 / math.sqrt(4 * math.pi))
                else:
                    q.extend([0.0] * (2 * degree + 1))
            self.slots[z], self.charges[z] = np.array(slots), np.array(q)

    def project(self, moments, gauge, species):
        """Recenter moments in the charge-neutral subspace, retaining the analytic energy shift."""
        slots, q = self.projection_tables(species, moments)
        return self.project_with_tables(moments, gauge, slots, q, len(species))

    def projection_tables(self, species, like):
        """Static Gaussian routing and integrals for successive fields on one geometry."""
        stride = self._components * self.radial_features
        slots = torch.as_tensor(
            np.concatenate([self.slots[z] + i * stride for i, z in enumerate(species)]), device=like.device
        )
        return slots, like.new_tensor(np.concatenate([self.charges[z] for z in species]))

    def project_with_tables(self, moments, gauge, slots, q, n_atoms):
        stride = self._components * self.radial_features
        shift = (moments @ q) / q.square().sum()
        centered = moments - shift.unsqueeze(-1) * q
        padded = moments.new_zeros((*moments.shape[:-1], n_atoms * stride)).index_copy(-1, slots, centered)
        padded = padded.unflatten(-1, (n_atoms, self._components, self.radial_features))
        blocks = [
            getattr(self, f"rotation_{degree}").to(moments)
            @ padded[..., degree * degree : (degree + 1) ** 2, :]
            for degree in range(self.lmax + 1)
        ]
        return ProjectedPotential(torch.cat(blocks, dim=-2), gauge + shift)

    def pyscf_molecule(self, species, coordinates_bohr):
        """Reconstruct the checkpoint's normalized Gaussians in native shell order."""
        basis = {
            ELEMENTS[z]: [[degree, [alpha, 1.0]] for degree, alpha in self.shells[z]] for z in set(species)
        }
        return gto.M(
            atom=list(zip(species, coordinates_bohr.tolist())),
            unit="Bohr",
            basis=basis,
            spin=sum(species) % 2,
            verbose=0,
        )

    def overlap(self, archive):
        """Exact overlap of archived Gaussian functions in native shell order."""
        return self.pyscf_molecule(archive.species, archive.trace.coordinates_bohr).intor_symmetric(
            "int1e_ovlp"
        )

    def electronic_force_integrals(self, archive):
        """Point-Coulomb force per coefficient in native shell order, shape (n_functions, 3*n_atoms)."""
        xyz = archive.trace.coordinates_bohr
        aux = self.pyscf_molecule(archive.species, xyz)
        # Differentiate the Gaussian by parts to obtain integral b_i(r) (r-R) / |r-R|^3.
        field = gto.intor_cross("int2c2e_ip1", aux, gto.fakemol_for_charges(xyz), comp=3)
        # Weight by atomic number, including for the valence-density diagnostic on GTH traces.
        force = field.transpose(1, 2, 0) * np.asarray(archive.species)[None, :, None]
        return np.ascontiguousarray(force.reshape(aux.nao, -1))

    def dipole_integrals(self, archive):
        """Integral of (r - centroid) b_i(r) in native PySCF order, shape (n_functions, 3)."""
        xyz = np.asarray(archive.trace.coordinates_bohr, dtype=np.float64)
        blocks = []
        for z, center in zip(archive.species, xyz - xyz.mean(axis=0), strict=True):
            # Only s functions carry charge. Only p functions have a local first moment.
            block = self.charges[z][:, None] * center
            start = 0
            for degree, alpha in self.shells[z]:
                if degree == 1:
                    norm = gto.gto_norm(1, alpha) * math.sqrt(3 / (4 * math.pi))
                    block[start : start + 3] = np.eye(3) * (norm * (math.pi / alpha) ** 1.5 / (2 * alpha))
                start += 2 * degree + 1
            blocks.append(block)
        return np.concatenate(blocks)


class GaussianBatch(NamedTuple):
    species: tuple
    positions: Tensor
    electrons: Tensor
    projected: ProjectedPotential
    band_reference: Tensor
    moments: Tensor
    density_reference: Tensor | None
    charge_integrals: Tensor | None = None


def _check_version(archive, stat):
    if _file_version(stat) != archive.trace.file_version:
        raise ValueError(f"Gaussian archive changed during training: {archive.path}")


def _read_label_arrays(archive, rows, needs_density):
    spins = (len(archive.trace.steps), 2)
    shape = (*spins, archive.trace.n_functions)
    fields = [("vks_moments", shape), ("vks_gauge_ha", spins), ("band_energy_ha", spins)]
    if needs_density:
        fields.append(("density_coefficients", shape))

    arrays = []
    with archive.path.open("rb") as stream, np.load(stream, allow_pickle=False) as data:
        _check_version(archive, os.fstat(stream.fileno()))
        for name, expected in fields:
            array = data[name]
            if array.shape != expected or array.dtype != np.float64:
                raise ValueError(f"Invalid {name} in {archive.path}: expected float64 {expected}")
            arrays.append(array[rows])
    return tuple(arrays)


def _finite_rows(arrays):
    valid = np.ones(len(arrays[0]), dtype=bool)
    for array in arrays:
        valid &= np.isfinite(array).all(axis=tuple(range(1, array.ndim)))
    return valid


def read_gaussian_labels(archive, samples, needs_density=False):
    """Read both physical spin channels, including for the atomic baseline fit."""
    arrays = _read_label_arrays(archive, [s.step.row for s in samples], needs_density)
    if not _finite_rows(arrays).all():
        raise ValueError(f"Non-finite Gaussian labels in {archive.path}")
    return arrays if needs_density else (*arrays, None)


class _SpinLabels:
    def __init__(self, arrays, metadata):
        # Check both physical channels before folding. Only selected rows are
        # required to be finite, including when an archive is read from cache.
        self.valid = _finite_rows(arrays)
        alpha, beta = metadata["spin_electrons"]
        self.spins = slice(None)
        if beta == 0 and alpha > 0:
            self.spins = slice(0, 1)
        elif alpha == 0 and beta > 0:
            self.spins = slice(1, 2)
        elif (
            metadata["mode"] == "rks"
            and alpha == beta
            and all(np.array_equal(a[:, 0], a[:, 1]) for a in arrays)
        ):
            self.spins = slice(0, 1)
        self.arrays = arrays if self.spins == slice(None) else tuple(a[:, self.spins].copy() for a in arrays)
        self.nbytes = self.valid.nbytes + sum(a.nbytes for a in self.arrays)


class GaussianSamples:
    _label_budget = 256 * 2**20

    def __init__(self, device):
        self.device = device
        self._labels = OrderedDict()
        self._total_energies = {}
        self._label_bytes = 0
        self._integral_store = None
        self._integral_offsets = {}

    def total_energy_ha(self, archive):
        """Cache the converged total energy for direct prediction."""
        if archive not in self._total_energies:
            with archive.path.open("rb") as stream, np.load(stream, allow_pickle=False) as data:
                _check_version(archive, os.fstat(stream.fileno()))
                if not archive.trace.metadata["converged"] or "total_energy_ha" not in data.files:
                    raise ValueError(f"Missing converged total energy in {archive.path}")
                energy = data["total_energy_ha"]
                if (
                    energy.shape != ()
                    or not np.issubdtype(energy.dtype, np.floating)
                    or not np.isfinite(energy)
                ):
                    raise ValueError(f"Invalid total_energy_ha in {archive.path}")
                self._total_energies[archive] = float(energy)
        return self._total_energies[archive]

    def _step_labels(self, archive, samples, needs_density):
        rows = [s.step.row for s in samples]
        key = (archive, needs_density)
        if key in self._labels:
            _check_version(archive, archive.path.stat())
            self._labels.move_to_end(key)
            labels = self._labels[key]
        else:
            trace = archive.trace
            # For an oversized trajectory retain only the requested rows as
            # each NPZ member is decoded. Account for both spins before folding.
            coefficient_fields = 2 if needs_density else 1
            bytes_per_spin = 8 * (2 + coefficient_fields * trace.n_functions)
            cacheable = len(trace.steps) * (2 * bytes_per_spin + 1) <= self._label_budget
            arrays = _read_label_arrays(archive, slice(None) if cacheable else rows, needs_density)
            labels = _SpinLabels(arrays, trace.metadata)
            if cacheable:
                while self._label_bytes + labels.nbytes > self._label_budget:
                    _, evicted = self._labels.popitem(last=False)
                    self._label_bytes -= evicted.nbytes
                self._labels[key] = labels
                self._label_bytes += labels.nbytes
            else:
                rows = slice(None)

        if not labels.valid[rows].all():
            raise ValueError(f"Non-finite Gaussian labels in {archive.path}")
        return labels.spins, tuple(a[rows] for a in labels.arrays)

    def _cached_integrals(self, archive, basis, kind, build):
        """Spool geometry-dependent FP64 arrays without retaining the dataset on the GPU."""
        # The split key identifies rotations and permutations. The matrix in native
        # shell order depends on both the Cartesian frame and the ordering of atoms.
        coordinates = np.asarray(archive.trace.coordinates_bohr, dtype=np.float64)
        key = (kind, basis, archive.species, coordinates.tobytes())
        if key not in self._integral_offsets:
            matrix = build(archive)
            packed = lib.pack_tril(matrix.T) if kind == "overlap" else matrix
            if self._integral_store is None:
                self._integral_store = SpooledTemporaryFile(max_size=64 * 2**20)
            offset = self._integral_store.seek(0, os.SEEK_END)
            self._integral_store.write(packed)
            self._integral_offsets[key] = (offset, packed.nbytes, matrix.shape)
            return matrix

        offset, nbytes, shape = self._integral_offsets[key]
        self._integral_store.seek(offset)
        packed = np.frombuffer(self._integral_store.read(nbytes), dtype=np.float64)
        # Match the Fortran layout of PySCF's symmetric integral on cache hits.
        return lib.unpack_tril(packed).T if kind == "overlap" else packed.reshape(shape)

    def overlap(self, archive, basis):
        return self._cached_integrals(archive, basis, "overlap", basis.overlap)

    def electronic_force_integrals(self, archive, basis):
        matrix = self._cached_integrals(archive, basis, "electronic_force", basis.electronic_force_integrals)
        return torch.tensor(matrix, device=self.device)

    def close(self):
        self._labels.clear()
        self._total_energies.clear()
        self._label_bytes = 0
        if self._integral_store is not None:
            self._integral_store.close()
            self._integral_store = None
            self._integral_offsets.clear()

    def read(self, archive, samples, basis, needs_density, differentiable=False, *, response=False):
        trace = archive.trace
        spins, arrays = self._step_labels(archive, samples, needs_density)
        # Late SCF differences can be smaller than the rounding error of FP32 moments.
        dtype = torch.float64 if response else torch.float32
        moments, gauge, energies = (torch.as_tensor(v, dtype=dtype, device=self.device) for v in arrays[:3])
        density = torch.as_tensor(arrays[3], device=self.device) if needs_density else None
        positions = moments.new_tensor(trace.coordinates_bohr, dtype=torch.float32)
        electrons = positions.new_tensor(trace.metadata["spin_electrons"][spins]).expand(len(samples), -1)
        moments.requires_grad_(needs_density or differentiable)
        slots, q = basis.projection_tables(archive.species, moments)
        projected = basis.project_with_tables(moments, gauge, slots, q, len(archive.species))
        if response:
            projected = projected._replace(coefficients=projected.coefficients.float())
        return GaussianBatch(archive.species, positions, electrons, projected, energies, moments, density, q)

    def read_direct(self, archive, samples, basis):
        """Project the initial pair in double precision, retaining an empty spin if present."""
        moments, gauge, energies, _ = read_gaussian_labels(archive, samples)
        m = torch.as_tensor(moments, device=self.device)
        g = torch.as_tensor(gauge, device=self.device)
        counts = g.new_tensor(archive.trace.metadata["spin_electrons"]).view(1, 2)
        projected = basis.project(m, g, archive.species)
        coeff = projected.coefficients.float()
        if counts[0, 0] == counts[0, 1] and torch.equal(coeff[:, 0], coeff[:, 1]):
            coeff, counts = coeff[:, :1], counts[:, :1]
        return GaussianBatch(
            archive.species,
            coeff.new_tensor(archive.trace.coordinates_bohr),
            counts.float(),
            projected._replace(coefficients=coeff),
            m.new_tensor(energies),
            m,
            None,
        )
