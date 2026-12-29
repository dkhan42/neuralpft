"""Equivariant KSFormer backbone and scalar band-energy model."""

import math

import torch
from torch import Tensor, nn

from .equiformer.block import EquiformerBlock
from .equiformer.spherical import SphericalLinear, SphericalRotations
from .equiformer.v3 import packed_rotations
from .graph import molecular_edges
from .multiscale import PooledEdges, multiscale_edges

DEFAULT_RADIUS = 13.22808  # 7 angstrom in bohr
SWITCH_WIDTH = 8.0


class AtomicSADDensity(nn.Module):
    """Frozen isolated-atom spin densities, rescaled to the molecule's spin population."""

    def __init__(self, radial_features):
        super().__init__()
        self.register_buffer("radial_coefficients", torch.zeros(119, radial_features))
        # Species outside the fitted Gaussian basis have no defined SAD profile.
        self.register_buffer("neutral_spin_counts", torch.full((119,), float("nan")))

    def neutral_population(self, numbers, batch, spin_counts):
        return torch.zeros_like(spin_counts).index_add(0, batch, self.neutral_spin_counts[numbers])

    def spin_scale(self, numbers, batch, spin_counts):
        return spin_counts / self.neutral_population(numbers, batch, spin_counts)


class AtomicSADBaseline(AtomicSADDensity):
    """Frozen element tables for centered energy. The caller supplies the gauge term."""

    def __init__(self, radial_features):
        super().__init__(radial_features)
        self.register_buffer("energy_offsets", torch.zeros(119))

    def forward(self, numbers, scalar_moments, batch, spin_counts):
        # Each radial profile carries half the neutral atom's modeled electrons. Scale
        # its contribution to the actual population of this molecular spin graph.
        atomic_terms = (self.radial_coefficients[numbers] * scalar_moments).sum(-1) + self.energy_offsets[
            numbers
        ]
        summed = torch.zeros_like(spin_counts).index_add(0, batch, atomic_terms)
        return summed * self.spin_scale(numbers, batch, spin_counts)


class KSFormerBackbone(nn.Module):
    """Encode centered spin potentials and scalar spin populations on atomic graphs."""

    def __init__(
        self,
        radial_features: int,
        *,
        lmax: int = 2,
        mmax: int | None = None,
        width: int = 32,
        heads: int = 4,
        depth: int = 3,
        cutoff: float = 5.0,
        radial_distances: int = 16,
        attention: str = "local",
        radial_range: float | None = None,
        switch_start: float | None = None,
        distance_bias: bool = False,
        population_features: int,
    ):
        super().__init__()
        if min(radial_features, width, heads, depth) < 1 or lmax < 0 or radial_distances < 2:
            raise ValueError("Layer dimensions must be positive, lmax >= 0, and radial_distances >= 2")
        mmax = lmax if mmax is None else mmax
        if not 0 <= mmax <= lmax:
            raise ValueError("mmax must be between zero and lmax")
        if width % heads != 0:
            raise ValueError("width must be divisible by heads")
        if not math.isfinite(cutoff) or cutoff <= 0:
            raise ValueError("cutoff must be positive and finite")
        if attention not in ("local", "global", "multiscale"):
            raise ValueError("attention must be local, global or multiscale")
        radial_range = cutoff if radial_range is None else radial_range
        if not math.isfinite(radial_range) or radial_range <= 0:
            raise ValueError("radial_range must be positive and finite")

        # Historically the radial range also set the start of the multiscale switch.
        self.switch_start = radial_range if switch_start is None else switch_start
        if attention == "multiscale" and not 0 < self.switch_start < cutoff:
            raise ValueError("Multiscale switch must start inside the outer cutoff")
        self._geometry_cache = None
        self.radial_features = radial_features
        self.lmax = lmax
        self.mmax = mmax
        self.cutoff = cutoff
        self.attention = attention
        self.radial_range = radial_range
        self.degree_sizes = [2 * degree + 1 for degree in range(lmax + 1)]
        self.potential_encoder = SphericalLinear(lmax, radial_features, width)
        self.species_embedding = nn.Embedding(119, width)
        self.population_features = population_features
        self.rotation = SphericalRotations(lmax)
        self.register_buffer("radial_centers", torch.linspace(0, 1, radial_distances), persistent=False)
        self.blocks = nn.ModuleList(
            EquiformerBlock(lmax, width, heads, radial_distances, mmax=mmax, distance_bias=distance_bias)
            for _ in range(depth)
        )

    def _occupation_features(self, numbers: Tensor, batch: Tensor, populations: Tensor) -> Tensor | None:
        if self.occupation is None:
            return None
        counts = populations[:, 0]
        neutral = self.sad_baseline.neutral_population(numbers, batch, counts)
        # The SAD table includes cores for all-electron runs. Empty spins have zero output.
        delta = torch.where(counts == 0, 0, 2 * (counts - neutral))
        if not ((counts >= 0) & (counts == counts.round()) & (delta.abs() <= 2)).all():
            raise ValueError(
                "Repeated occupation conditioning requires fitted SAD counts and integer spin "
                "populations with 2*N_spin - N_neutral in [-2, 2] for occupied channels"
            )
        return self.occupation(delta.long() + 2)

    def _invariants(self, features: Tensor) -> Tensor:
        """Concatenate scalars and the mean squared components of each higher degree."""
        scalar, *higher = features.split(self.degree_sizes, dim=1)
        return torch.cat((scalar[:, 0], *(part.square().mean(dim=1) for part in higher)), dim=-1)

    def _apply(self, fn, recurse=True):
        # Discard cached geometry on device or dtype changes.
        self._geometry_cache = None
        return super()._apply(fn, recurse=recurse)

    def _edge_inputs(self, positions, batch, atom_counts):
        # At fixed nuclei only the geometry is reusable. Never cache a live
        # derivative graph, inference tensor or potential-dependent feature.
        cache = (
            self.attention in ("local", "multiscale")
            and not self.training
            and not positions.requires_grad
            and not torch.is_inference_mode_enabled()
            and not torch.is_autocast_enabled(positions.device.type)
        )
        key = (self.attention, self.radial_range, self.switch_start, self.cutoff, atom_counts)
        if cache and self._geometry_cache is not None:
            cached_key, p, b, values = self._geometry_cache
            if (
                cached_key == key
                and positions.device == p.device
                and positions.dtype == p.dtype
                and torch.equal(p, positions)
                and torch.equal(b, batch)
            ):
                return values
        self._geometry_cache = None
        if cache:
            # Callers can recycle their input tensors in place between solves.
            positions, batch = positions.clone(), batch.clone()

        if self.attention == "multiscale":
            graph = multiscale_edges(
                positions, batch, self.switch_start, self.cutoff, atom_counts=atom_counts
            )
        else:
            cutoff = self.cutoff if self.attention == "local" else None
            graph = molecular_edges(positions, batch, cutoff, atom_counts=atom_counts)
        edges = graph.edges if isinstance(graph, PooledEdges) else graph
        distance = edges.distance[:, None] / self.radial_range
        scaled_offset = (distance - self.radial_centers) * (len(self.radial_centers) - 1)
        radial = (-scaled_offset.square()).exp()
        rotations = self.rotation(edges.displacement) if len(edges.source) else ()
        if rotations:
            rotations = packed_rotations(rotations, self.blocks[0].attention.mix_edge.pack)
        if isinstance(graph, PooledEdges):
            radial, rotations = graph.encoding(radial, rotations)
        values = (graph, radial, rotations)
        if cache:
            self._geometry_cache = (key, positions, batch, values)
        return values

    def _encode(
        self,
        positions: Tensor,
        atomic_numbers: Tensor,
        potential_coefficients: Tensor,
        populations: Tensor,
        batch: Tensor | None = None,
        *,
        atom_counts: tuple[int, ...] | None = None,
    ) -> tuple[Tensor, Tensor]:
        n_atoms = len(positions)
        if n_atoms == 0 or positions.shape != (n_atoms, 3):
            raise ValueError("positions must have shape [atoms, 3] with at least one atom")
        if atomic_numbers.shape != (n_atoms,) or atomic_numbers.dtype != torch.long:
            raise ValueError("atomic_numbers must be a long tensor of shape [atoms]")
        expected_shape = (n_atoms, (self.lmax + 1) ** 2, self.radial_features)
        if potential_coefficients.shape != expected_shape:
            raise ValueError(f"potential_coefficients must have shape {expected_shape}")
        if populations.ndim != 2 or not len(populations) or populations.shape[1] != self.population_features:
            raise ValueError("Expected one row of spin populations per graph")
        if atom_counts is not None:
            if (
                batch is not None
                or len(atom_counts) != len(populations)
                or any(count < 1 for count in atom_counts)
                or sum(atom_counts) != n_atoms
            ):
                raise ValueError("atom_counts must describe contiguous graphs and replace batch")
            counts = torch.tensor(atom_counts, device=positions.device)
            batch = torch.repeat_interleave(counts, output_size=n_atoms)
        if batch is None:
            if len(populations) != 1:
                raise ValueError("batch is required for more than one molecule")
            batch = torch.zeros_like(atomic_numbers)
        if batch.shape != (n_atoms,) or batch.dtype != torch.long:
            raise ValueError("batch must be a long tensor of shape [atoms]")

        edges, radial, rotations = self._edge_inputs(positions, batch, atom_counts)
        features = self.potential_encoder(potential_coefficients)
        populations = populations.to(features.dtype)
        occupation = self._occupation_features(atomic_numbers, batch, populations)
        per_atom = occupation[batch] if occupation is not None else None
        condition = self.species_embedding(atomic_numbers)
        if per_atom is not None:
            condition = condition + per_atom
        features = torch.cat((features[:, :1] + condition[:, None], features[:, 1:]), dim=1)
        for block in self.blocks:
            features = block(features, edges, radial, rotations, scalar_condition=per_atom)
        return features, batch


class KSFormer(KSFormerBackbone):
    """Map centered spherical potential coefficients to molecular band energies."""

    def __init__(
        self,
        radial_features: int,
        *,
        lmax: int = 2,
        mmax: int | None = None,
        width: int = 32,
        heads: int = 4,
        depth: int = 3,
        cutoff: float | None = None,
        radial_distances: int = 16,
        attention: str = "local",
        radial_range: float | None = None,
        switch_start: float | None = None,
        distance_bias: bool = False,
        delta_learning: bool = False,
        occupation_conditioning: str = "none",
    ):
        if occupation_conditioning not in ("none", "repeated"):
            raise ValueError("occupation_conditioning must be none or repeated")
        if occupation_conditioning == "repeated" and not delta_learning:
            raise ValueError(
                "Repeated occupation conditioning requires delta_learning for neutral atom counts"
            )
        if cutoff is None:
            cutoff = DEFAULT_RADIUS if radial_range is None else radial_range
            if attention == "multiscale":
                radial_range = cutoff
                cutoff += SWITCH_WIDTH
        super().__init__(
            radial_features,
            lmax=lmax,
            mmax=mmax,
            width=width,
            heads=heads,
            depth=depth,
            cutoff=cutoff,
            radial_distances=radial_distances,
            attention=attention,
            radial_range=radial_range,
            switch_start=switch_start,
            distance_bias=distance_bias,
            population_features=1,
        )
        self.readout = nn.Sequential(
            nn.Linear((self.lmax + 1) * width, width), nn.SiLU(), nn.Linear(width, 1)
        )
        self.sad_baseline = AtomicSADBaseline(radial_features) if delta_learning else None
        if delta_learning:
            nn.init.zeros_(self.readout[-1].weight)
            nn.init.zeros_(self.readout[-1].bias)
        self.occupation = nn.Embedding(5, width) if occupation_conditioning == "repeated" else None

    def forward(
        self,
        positions: Tensor,
        atomic_numbers: Tensor,
        potential_coefficients: Tensor,
        spin_electrons: Tensor,
        batch: Tensor | None = None,
        *,
        atom_counts: tuple[int, ...] | None = None,
    ) -> Tensor:
        """Return one scalar per molecule for the supplied spin channel.

        Positions have shape ``[atoms, 3]`` and use the cutoff's length unit.
        Coefficients have shape ``[atoms, (lmax + 1)**2, radial_features]``
        in the real e3nn basis, packed by degree and order. ``batch`` maps
        atoms to the entries of ``spin_electrons`` and is optional for one
        molecule. For contiguous graphs, supply ``atom_counts`` in place of
        ``batch`` to build edges directly within each graph.
        """
        if spin_electrons.ndim != 1:
            raise ValueError("spin_electrons must have one entry per molecule")
        features, batch = self._encode(
            positions,
            atomic_numbers,
            potential_coefficients,
            spin_electrons[:, None],
            batch,
            atom_counts=atom_counts,
        )
        counts = spin_electrons.to(features.dtype)

        atom_energy = self.readout(self._invariants(features)).squeeze(-1)
        # Keep the geometry derivative defined for an isolated atom.
        atom_energy = atom_energy + 0 * positions.sum(dim=-1)
        energy = atom_energy.new_zeros(len(counts)).index_add(0, batch, atom_energy)
        if self.sad_baseline is not None:
            energy = energy + self.sad_baseline(atomic_numbers, potential_coefficients[:, 0], batch, counts)
        return torch.where(counts == 0, 0, energy)
