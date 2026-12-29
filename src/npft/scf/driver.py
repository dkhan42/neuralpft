"""Molecular fixed-point iteration for a Gaussian-basis NeuralPFT checkpoint."""

from dataclasses import dataclass

import numpy as np


@dataclass
class Cycle:
    index: int
    energy_ha: float
    band_ha: tuple[float, float]
    delta_energy_ha: float | None
    density_residual: float | None
    attempt: int = 1


@dataclass
class SCFResult:
    converged: bool
    history: list[Cycle]
    density_coefficients: np.ndarray  # Unmixed model output at the final input field.
    input_moments: np.ndarray  # Raw KS moments in native shell order.
    hartree: str = "fp64"
    padding_bohr: float | None = None
    initial_history: list[Cycle] | None = None  # Set only when the returned endpoint is a retry.
    forces_ha_bohr: np.ndarray | None = None  # Forces in input atom order.
    attention: str | None = None
    force_method: str | None = None
    zero_field_history: list[Cycle] | None = None  # Reference SCF for all-electron force response.
    dipole_au: np.ndarray | None = None

    @property
    def total_cycles(self):
        return len(self.history) + len(self.initial_history or ()) + len(self.zero_field_history or ())

    @property
    def energy_ha(self):
        return self.history[-1].energy_ha

    @property
    def energy(self):
        """Final energy in hartree. Check converged before using it."""
        return self.energy_ha

    @property
    def iterations(self):
        return self.total_cycles
