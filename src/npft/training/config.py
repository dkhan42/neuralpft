"""Configuration for KSFormer training and fine-tuning."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeFloat,
    NonNegativeInt,
    PositiveFloat,
    PositiveInt,
    model_validator,
)
from pyscf.data.nist import BOHR

from ..ksformer.model import SWITCH_WIDTH, KSFormer


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Data(Settings):
    train: Path
    validation: Path
    all_electron: bool = False
    first_n: NonNegativeInt = Field(default=0, strict=True)
    last_n: NonNegativeInt = 0
    validation_last_n: PositiveInt | None = None
    train_first_n: NonNegativeInt = Field(default=0, strict=True)
    stride: PositiveInt = Field(default=1, strict=True)

    @model_validator(mode="after")
    def check_sampling(self):
        if self.train_first_n and (self.first_n or self.last_n):
            raise ValueError("Use train_first_n with first_n and last_n both set to zero")
        return self

    def window(self, validation):
        return (self.validation_last_n or self.last_n) if validation else self.last_n


class Basis(Settings):
    # Gaussian archives contain geometrically gauge-fixed moments only.
    gauge: Literal["geometric"] = "geometric"
    lmax: NonNegativeInt | None = Field(default=None, strict=True)


class Model(Settings):
    attention: Literal["local", "global", "multiscale"] = "local"
    cutoff: PositiveFloat = 7.0
    radial_range: PositiveFloat | None = None
    distance_bias: bool = True
    occupation_conditioning: Literal["none", "repeated"] = "repeated"
    width: PositiveInt = 64
    depth: PositiveInt = 6
    heads: PositiveInt = 4
    mmax: NonNegativeInt = 2
    radial_distances: int = Field(22, ge=2)

    def build(self, basis):
        # XYZ and user-facing cutoffs are in angstrom. Internal distances are in bohr.
        radius = self.cutoff / BOHR
        outer = radius + SWITCH_WIDTH if self.attention == "multiscale" else radius
        return KSFormer(
            basis.radial_features,
            lmax=basis.lmax,
            mmax=min(self.mmax, basis.lmax),
            width=self.width,
            depth=self.depth,
            heads=self.heads,
            cutoff=outer,
            radial_range=(self.radial_range or self.cutoff) / BOHR,
            switch_start=radius if self.attention == "multiscale" else None,
            radial_distances=self.radial_distances,
            attention=self.attention,
            distance_bias=self.distance_bias,
            delta_learning=True,
            occupation_conditioning=self.occupation_conditioning,
        )


class Training(Settings):
    output: Path
    device: str = Field(default="auto", pattern=r"^(auto|cpu|cuda(:[0-9]+)?)$")
    ddp: bool = False
    init_checkpoint: Path | None = None
    epochs: PositiveInt = 50
    validation_every: PositiveInt = 1
    batch_size: PositiveInt = 4
    accumulate: PositiveInt = 1
    learning_rate: PositiveFloat = 1e-3
    weight_decay: NonNegativeFloat = 1e-4
    warmup_steps: NonNegativeInt = 0
    scheduler: Literal["cosine", "cosine_full"] = "cosine"
    min_lr_ratio: float = Field(0.05, ge=0, le=1)
    grad_clip_norm: PositiveFloat | None = 5.0
    monitor: str = "auto"
    band_weight: NonNegativeFloat = 1
    density_weight: NonNegativeFloat = 16
    force_weight: NonNegativeFloat = 0
    force_last_n: NonNegativeInt = 0
    response_weight: NonNegativeFloat = 0
    seed: NonNegativeInt = 42

    @property
    def needs_density(self):
        return bool(self.density_weight or self.force_weight or self.response_weight)

    @property
    def validation_metric(self):
        if self.monitor != "auto":
            return self.monitor
        if self.force_weight and not self.response_weight:
            return "electronic_force_mae_ev_angstrom"
        return "loss"


class Config(Settings):
    objective: Literal["neuralpft", "direct"] = "neuralpft"
    data: Data
    basis: Basis = Field(default_factory=Basis)
    model: Model = Field(default_factory=Model)
    train: Training

    @model_validator(mode="after")
    def check(self):
        if self.model.width % self.model.heads:
            raise ValueError("width must be divisible by heads")
        if self.train.force_weight and not self.data.all_electron:
            raise ValueError("Electronic force training requires all-electron archives")
        if self.train.force_last_n and not self.train.force_weight:
            raise ValueError("force_last_n requires a positive force_weight")
        subsample = self.data.first_n or self.data.train_first_n or self.data.stride != 1
        if self.objective == "direct":
            if self.train.needs_density or self.train.band_weight != 1:
                raise ValueError(
                    "Density, force, response and eigenvalue sum weights only apply to NeuralPFT"
                )
            if subsample or self.data.last_n or self.data.validation_last_n:
                raise ValueError("Direct energy prediction only uses the first SCF step")
        elif not (self.train.band_weight or self.train.needs_density):
            raise ValueError("At least one loss weight must be positive")
        if self.train.response_weight:
            if subsample:
                raise ValueError("Response supervision requires first_n = train_first_n = 0 and stride = 1")
            if self.data.last_n < 2 or self.data.validation_last_n == 1:
                raise ValueError("Response supervision needs at least two consecutive steps per window")
            if self.train.batch_size % self.data.last_n:
                raise ValueError("Response supervision requires batch_size to be a multiple of last_n")
        metrics = ["loss", "energy_mae_mha" if self.objective == "direct" else "eigenvalue_sum_mae_mha"]
        if self.train.density_weight:
            metrics.append("density_l2_squared")
        if self.train.force_weight:
            metrics.append("electronic_force_mae_ev_angstrom")
        if self.train.response_weight:
            metrics.append("response_loss")
        if self.train.validation_metric not in metrics:
            raise ValueError(f"train.monitor must be auto or one of {', '.join(metrics)} for this objective")
        return self

    @classmethod
    def read(cls, path):
        return cls.model_validate(yaml.safe_load(Path(path).read_text()))
