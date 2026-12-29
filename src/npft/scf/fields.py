from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class ProjectedField:
    moments: np.ndarray | torch.Tensor
    hartree_energy: float | torch.Tensor
    xc_energy: float | torch.Tensor
    xc_pairing: float | torch.Tensor
