# NeuralPFT

**[Read the preprint (PDF)](NeuralPFT.pdf)**

Neural potential functional theory (NeuralPFT) is an orbital-free framework for **spin-polarized molecular electronic structure**. Its self-consistent field (SCF) solver uses a single learned potential functional to predict variationally consistent total energies and electron densities. At convergence, it also evaluates first-order properties such as dipole moments and, for all-electron calculations, nuclear forces.

NeuralPFT replaces orbital diagonalization in Kohn–Sham density functional theory (KS-DFT) with KSFormer, an equivariant transformer. At fixed nuclear positions, KSFormer learns the sum of occupied KS eigenvalues for a spin potential $v_{s,\sigma}$ and population $N_\sigma$. Differentiating this scalar with respect to the potential gives the output spin density.

```math
\mathcal E_\theta[v_{s,\sigma},N_\sigma]
\simeq \sum_{i=1}^{N_\sigma}\varepsilon_{i\sigma},
\qquad
\rho^{\rm out}_\sigma(\mathbf r)
= \frac{\delta\mathcal E_\theta[v_{s,\sigma},N_\sigma]}
       {\delta v_{s,\sigma}(\mathbf r)} .
```

**A single KSFormer model is trained on both spin channels.** In an unrestricted calculation, the same network acts on the $\alpha$ and $\beta$ potentials with their respective electron counts. In a restricted calculation, the two inputs are identical and one evaluation suffices. The [SCF solver](#self-consistent-field-inference) couples the channels through the Hartree and spin-dependent exchange–correlation potentials.

This repository provides [model training and evaluation](#training), [response fine-tuning](#loss-functions) and [self-consistent inference](#self-consistent-field-inference) for GTH pseudopotential and all-electron PBE calculations. The [water walkthrough](examples/README.md) takes you from XYZ geometries to a trained checkpoint and a converged density.

## Installation

Clone [SCF-Traces](https://github.com/dkhan42/scf-traces) alongside this repository. From the NeuralPFT directory, use a fresh Python 3.12 virtual environment. The full workflow runs on Linux with an NVIDIA GPU and a CUDA 12 compatible driver.

```bash
python -m pip install ../scf-traces '.[cuda12]'
python -m scf_traces.cuda --link
```

The second command checks GPU4PySCF and links the cuSOLVER library inside the virtual environment if necessary. For CPU training, archive evaluation and all-electron reference generation, install with `python -m pip install ../scf-traces .`. NeuralPFT SCF inference requires CUDA.

## Training

Generate reference trajectories with [SCF-Traces](https://github.com/dkhan42/scf-traces). Each labelled SCF step supplies a KS spin potential, its occupied eigenvalue sum and the corresponding output spin density. Keep related geometries and electronic states in the same split. Use separate directories for converged training and validation archives.

| Configuration | Supervision |
|---|---|
| [neuralpft.yaml](configs/neuralpft.yaml) | KS eigenvalue sum and spin density at every SCF step |
| [neuralpft_forces.yaml](configs/neuralpft_forces.yaml) | Additional electronic force loss on the last three steps of all-electron trajectories |
| [neuralpft-R.yaml](configs/neuralpft-R.yaml) | Fine-tune an all-electron NeuralPFT checkpoint on density changes between consecutive SCF steps |
| [ksformer_direct.yaml](configs/ksformer_direct.yaml) | Direct total energy from the initial MINAO spin potentials, without SCF iteration |

Set `train_first_n: 5` under `data` to train on the first five SCF steps of each trajectory and keep all steps for validation and testing, as in Fig. 2 of the manuscript.

Train a model and score its best checkpoint on the reference SCF steps.

```bash
npft-train --config configs/neuralpft.yaml --train data/train --validation data/validation --output runs/neuralpft
npft-evaluate --run runs/neuralpft --data data/validation
```

The base and direct presets default to GTH-PBE/GTH-TZVP. Pass `--all-electron` for PBE/σTZHF archives. The force and response presets already select all-electron data. Each run writes `config.yaml`, `metrics.jsonl` and `best.pt` to a new or empty output directory.

Set `train.monitor` to a validation metric from `metrics.jsonl` to select the checkpoint with the lowest value. The default `auto` minimizes electronic force MAE for `neuralpft_forces.yaml` and validation loss for the other presets.

All four presets support distributed data parallel training (DDP). Set `ddp: true` under `train` or pass `--ddp`, then launch one process per GPU with `torchrun`. The global batch size stays at `batch_size × accumulate` across all GPUs. NeuralPFT-R keeps each trajectory window on one GPU.

```bash
torchrun --standalone --nproc-per-node=2 -m npft.training.cli --ddp --config configs/neuralpft.yaml
```

To fine-tune a force-trained model with [NeuralPFT-R](examples/README.md#neuralpft-r), reuse its zero-field archives. The preset takes the last eight consecutive steps of each training trajectory and the last four of each validation trajectory.

```bash
npft-train --config configs/neuralpft-R.yaml --init-checkpoint runs/neuralpft_forces
```

## KSFormer attention

KSFormer adapts the EquiformerV3 backbone to process atom-centred Gaussian moments of the KS spin potential. Rotating the molecule and potential together leaves the predicted eigenvalue sum unchanged and rotates the resulting spin density with the molecule.

The three presets for training from scratch use local attention with a 7 Å cutoff. Even with local attention, the KS potential at each atom includes electrostatic contributions from the entire molecule.

For systems where the model may benefit from exchanging learned features over longer distances, we also implement two non-local variants of KSFormer. Global attention treats every atom pair explicitly, so its cost grows quadratically with the number of atoms. Multiscale attention pools features from distant atoms to retain a molecule-wide receptive field at sub-quadratic cost.

| Attention | Interactions | Geometry setup | Model evaluation |
|---|---|---|---|
| `local` | Smooth finite-radius attention with a cell list | O(N log N) | O(N) |
| `global` | Explicit attention between all atom pairs | O(N²) | O(N²) |
| `multiscale` | Explicit nearby pairs and pooled long-range features | O(N log² N) | O(N log N) |

Costs are for N atoms at fixed network dimensions, bounded local atomic density, fixed radii and at most polynomial spatial extent. Evaluation includes the density derivative with cached geometry at fixed nuclei. Training and coordinate gradients rebuild the geometry. These costs exclude the KS potential construction and the number of SCF iterations.

Set `model.attention` and `model.cutoff` in YAML or override them at training time. For example, pass `--attention local --cutoff 5` to `npft-train` to use a 5 Å local cutoff. NeuralPFT-R and SCF inference inherit these settings from the checkpoint.

`model.radial_range` sets the range of the radial features in Å and defaults to `model.cutoff`. Global attention includes all pairs at any range. Multiscale attention switches from explicit to pooled interactions over the 8 bohr beyond the cutoff. Its finite grid approximates rotational and translational symmetry. Check forces near the switch before using it for dynamics.

SCF-Traces stores Gaussian moments in the geometric gauge (`basis.gauge: geometric`). Lowering `basis.lmax` limits the angular degrees passed to KSFormer. The density derivative is zero for omitted degrees, and density errors are still measured in the full archive basis.

## Loss functions

**NeuralPFT** fits both the occupied KS eigenvalue sum $\mathcal E_\theta$ and its derivative with respect to the Gaussian potential moments $\mathbf m$. For each occupied spin channel, the derivative gives the predicted density coefficients. Write their error as

```math
\mathbf e = \nabla_{\mathbf m}\mathcal E_\theta - \mathbf c^{\mathrm{ref}}.
```

The [training objective](src/npft/training/loss.py) combines four terms in atomic units. Set their weights under `train` in the YAML file. A zero weight disables that term.

```math
\mathcal L = w_E\mathcal L_E + w_\rho\mathcal L_\rho
           + w_F\mathcal L_F + w_R\mathcal L_R .
```

| Preset | `band_weight` | `density_weight` | `force_weight` | `response_weight` |
|---|---:|---:|---:|---:|
| NeuralPFT | 1 | 16 | 0 | 0 |
| NeuralPFT with forces | 1 | 300 | 1000 | 0 |
| NeuralPFT-R | 1 | 3000 | 50000 | 5000 |

**Eigenvalue sum and density.** The Sobolev loss averages the absolute eigenvalue-sum error and the integrated squared density error over occupied spins, then over the selected SCF steps. The Gaussian overlap matrix $\mathbf S$ accounts for the nonorthogonality of the basis.

```math
\mathcal L_E = \left\langle \left|\mathcal E_\theta-\mathcal E^{\mathrm{ref}}\right|\right\rangle,
\qquad
\mathcal L_\rho = \left\langle \mathbf e^{\mathsf T}\mathbf S\mathbf e \right\rangle .
```

**Electronic forces.** Both force-supervised presets compute the electronic Hellmann–Feynman force from the spin-summed density. They compare it with the force from the fitted reference density, so no separate force labels are needed. For $N$ atoms, the loss averages the squared error per Cartesian component over the last three steps (`force_last_n`).

```math
\mathcal L_F = \left\langle \frac{1}{3N}\sum_{A=1}^{N}
\left\|\mathbf F^{\mathrm{el}}_{\theta,A}-\mathbf F^{\mathrm{el,ref}}_A\right\|_2^2
\right\rangle .
```

**Density response.** NeuralPFT-R learns how the density changes between consecutive SCF steps. Let $\delta_k x=x_{k+1}-x_k$ within one trajectory. We normalize the squared error in the density change by the squared change in centred potential moments $\widetilde{\mathbf m}$. Centring removes constant shifts of the potential.

```math
\mathcal L_R = \left\langle
\frac{(\delta_k\mathbf e)^{\mathsf T}\mathbf S(\delta_k\mathbf e)}
{\left\|\delta_k\widetilde{\mathbf m}\right\|_2^2+10^{-8}}
\right\rangle .
```

The average runs over occupied spins, adjacent pairs and trajectories. The final eight training steps give seven pairs per trajectory. The small denominator offset stabilizes the ratio near convergence. This term reuses the density gradients without computing a Hessian or requiring finite-field data.

**KSFormer Direct** minimizes a separate loss, the mean absolute error in the converged total energy in eV. Each prediction uses only the initial MINAO spin potentials. The trainer fits elemental energy offsets on the training set and learns the remaining energy.

## Self-consistent field inference

The [CUDA solver](src/npft/scf) starts from a superposition of atomic densities. At each step it builds the KS spin potentials from the external potential and the current spin densities, with $\rho=\rho_\alpha+\rho_\beta$.

```math
v_{s,\sigma}=v_{\rm ext}+v_{\rm H}[\rho]+v_{{\rm xc},\sigma}[\rho_\alpha,\rho_\beta].
```

The Hartree potential couples the entire molecule even when KSFormer uses local attention. For the ionic and Hartree potentials, an Ewald split combines analytic short-range integrals with fast Fourier transforms on a coarse grid for the long-range part.

KSFormer takes Gaussian moments of each spin potential and returns the eigenvalue sum. Its gradient gives the output density coefficients. Pulay mixing (DIIS) updates the densities until both the density residual and the energy change meet their tolerances.

At self-consistency, the total energy is stationary. The Hartree and exchange–correlation terms correct for interactions already included in the eigenvalue sum.

```math
E_{\rm tot}=\sum_\sigma\mathcal E_{\theta,\sigma}
-E_{\rm H}[\rho]+E_{\rm xc}[\rho_\alpha,\rho_\beta]
-\sum_\sigma\int \rho_\sigma(\mathbf r)\,v_{{\rm xc},\sigma}(\mathbf r)\,d\mathbf r
+E_{\rm ion}.
```

```bash
npft-scf runs/neuralpft molecule.xyz --output result.json --density rho.npy
```

XYZ coordinates use angstrom. Set `--charge` and `--spin` for the desired state, with spin $N_\alpha-N_\beta$. The occupation embedding supports $|2N_\sigma-N_0|\leq 2$ for each occupied channel, where $N_0$ is the neutral electron count (valence only for GTH).

Check `converged` before using the energy or dipole. The density file contains the two spin channels in the checkpoint’s Gaussian basis. All-electron models also support [nuclear forces and uniform electric fields](examples/README.md#all-electron-forces-and-field-response).

## Tests

Install the test extra with `python -m pip install '.[test]'` after the companion package, then run `python -m pytest -q`.

## License

A license for noncommercial academic research is planned. Until then, all rights not otherwise granted are reserved.

Third-party components remain subject to their respective licenses. See [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES).
