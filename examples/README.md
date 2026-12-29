# A self-consistent calculation on water

Train on four H–O–H angles and predict the density at a fifth. Both O–H distances stay fixed at 0.958 Å. The GTH and all-electron examples each train a small KSFormer for 50 epochs. These five geometries are enough to check the workflow, but assessing accuracy requires a larger dataset.

Run the commands from the NeuralPFT repository root after [installation](../README.md#installation). The GTH calculation and all NeuralPFT SCF runs require CUDA. For CPU reference generation and training, start with the geometry script and follow the [all-electron instructions](#all-electron-forces-and-field-response).

## Prepare the geometries

```bash
python examples/geometries.py
```

The [script](geometries.py) writes five XYZ files and a manifest to `data/water/`. Angles of 102.5°, 103.5°, 105.5° and 106.5° go into the training split. The 104.5° geometry, `water.xyz`, is reserved for validation and SCF inference.

## Train and run NeuralPFT

Generate GTH-PBE trajectories with SCF-Traces. Train a small KSFormer on the spin potentials, eigenvalue sums and output densities along these trajectories.

```bash
scf-traces batch data/water/molecules.csv --output-root data/gth
npft-train --config configs/neuralpft.yaml --train data/gth/train --validation data/gth/validation \
  --width 16 --depth 2 --epochs 50 --accumulate 1 --output runs/water
npft-evaluate --run runs/water --data data/gth/validation
```

Evaluation scores the model on the saved reference steps. To run a fresh SCF calculation from the held-out geometry, supply the XYZ file.

```bash
npft-scf runs/water data/water/water.xyz --double --output result.json --density rho.npy
```

Check `converged` in `result.json`. The report includes the total energy in hartree, the dipole in electron bohr and the iteration history. The two rows of `rho.npy` contain the alpha and beta density coefficients.

The same calculation is available in Python.

```python
from npft import NeuralPFT

model = NeuralPFT.load("runs/water", double=True)
result = model.scf("data/water/water.xyz", charge=0, spin=0)
if result.converged:
    print(result.energy_ha, result.iterations, result.dipole_au)
```

## All-electron forces and field response

Use the same geometries with all-electron PBE/σTZHF. The force loss uses the fitted densities, which preserve the electronic field at each nucleus. No separate force files are needed.

```bash
scf-traces batch data/water/molecules.csv --all-electron --device cpu --output-root data/ae
npft-train --config configs/neuralpft_forces.yaml --train data/ae/train --validation data/ae/validation \
  --width 16 --depth 2 --epochs 50 --output runs/forces
```

On a GPU, converge the zero-field density and use it to initialize a field of 0.001 a.u. along the bisector of the H–O–H angle.

```bash
npft-scf runs/forces data/water/water.xyz --double --density zero.npy --output zero.json
npft-scf runs/forces data/water/water.xyz --double --field-au 0 0 0.001 \
  --initial-density zero.npy --output field.json
```

Reuse a density only at the same geometry, electronic state and basis. Each field starts a fresh DIIS history. The electronic potential includes $+\mathbf E\cdot\mathbf r$. The default finite-field force adds the change in the stationary energy gradient force to the zero-field Hellmann–Feynman force. Use `--force-method hf` for the electrostatic force directly. Forces are in hartree per bohr.

## NeuralPFT-R

Fine-tune the all-electron model on density changes between consecutive steps of the same zero-field trajectories. The [response preset](../configs/neuralpft-R.yaml) inherits the parent architecture, Gaussian basis and atomic baseline.

```bash
npft-train --config configs/neuralpft-R.yaml --init-checkpoint runs/forces \
  --train data/ae/train --validation data/ae/validation --epochs 4 --output runs/response
npft-evaluate --run runs/response --data data/ae/validation
npft-scf runs/response data/water/water.xyz --double
```

The preset uses the final eight training steps, four validation steps and three steps for forces in both splits. For shorter trajectories, reduce `--last-n` or `--validation-last-n` to a window of at least two consecutive steps. Set `--batch-size` to a multiple of the training window length. The trainer interleaves complete windows across charge states, logs the unweighted `response_loss` and selects the checkpoint with the lowest weighted validation loss.
