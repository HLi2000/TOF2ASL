# TOF-to-ASL reconstruction

This repository accompanies *From 3D Time-of-Flight Angiography to Accelerated 4D Arterial Spin Labeling Angiography: A Fast Few-Shot Transfer Learning Approach*.

Simulate pseudo-ASL from public IXI TOF volumes, pretrain a 3D VarNet, and fine-tune it on two acquired four-frame ASL scans. The evaluation command exports full magnitude volumes on the input grid, in acquired frame and slice order.

## Quick start

Use Python 3.11 or 3.12 and PyTorch 2.6 or later. The CPU phantom is small. Full-size training is intended for CUDA.

```sh
python -m pip install .
tof2asl smoke
```

Copy `config.example.toml` to `run.toml` and fill in your local inputs. Keep that run configuration with your data.

```sh
tof2asl run --config run.toml
```

Run stages individually with `simulate`, `pretrain`, `finetune`, and `eval`, each with `--config run.toml`. Compressed sensing and locally low-rank outputs require the executable on `PATH`. [BART Toolbox](https://mrirecon.github.io/bart/)

```sh
tof2asl eval --config run.toml --baselines cs llr
```

## Inputs

| Command | What to provide |
| --- | --- |
| `import-twix` | Siemens Cartesian ASL `.dat` input and the output slab matrix. An optional matching NIfTI supplies geometry. |
| `simulate` | An IXI MRA folder or manifest. |
| `pretrain` | The simulation cache and two fully sampled ASL scans with supplied targets. The weights are trained on simulated data and selected using the two acquired scans. |
| `finetune` | The pretraining checkpoints and the same two ASL scans. |
| `eval` | One compatible checkpoint and the ASL acquisitions to reconstruct. An inference-only config can omit IXI and the two training scans. |

### IXI TOF data

Set `inputs.ixi_dir` to a folder of extracted 3D TOF magnitude `.nii` or `.nii.gz` files. Subfolders are searched recursively. In a standard IXI download with mixed modalities, the loader selects files ending in `-MRA.nii` or `-MRA.nii.gz`. For a folder of renamed MRA files, or to specify the exact cohort, use `inputs.ixi_manifest` with one NIfTI filename per line. The directory mode selects 341 volumes by a fixed seed. Set `ixi_count` if running a smaller cohort. Each volume must have depth for five overlapping 24-slice slabs. [IXI dataset](https://brain-development.org/ixi-dataset/)

Run `simulate` again after changing the IXI selection. The simulation stage reuses cached slabs for unchanged volumes. An eight-coil cache at the default grid and cohort size takes about 182 GB.

### Acquired ASL data

Use one NumPy `.npz` file per acquisition. You can put all bundles in one folder and list each file in `run.toml`. The loader uses those entries to assign the two distinct subjects under `[[inputs.finetune]]` and the held-out scans under `[[inputs.eval]]`. Each entry has an anonymous `id`, pseudonymous `subject`, and `file`. Relative input locations are resolved from the config, or from the manifest for its NIfTI entries.

#### Import Siemens Twix directly

Install the optional Twix reader and run the converter. Set `--matrix` to the size of one output slab after readout oversampling removal. Use the acquisition's subtraction order when assigning the two `Ave` indices. The example replays a scan with `Ave 0 − Ave 1` and fits the legacy coil basis on `Ave 1`.

```sh
python -m pip install '.[twix]'
tof2asl import-twix scan.dat --output scan.npz --matrix 256 256 24 \
  --mode prospective --control-ave 0 --label-ave 1 --grid pics
```

The importer uses the `Phs` counters for the four frames and the imaging headers to mark acquired samples, including zero-valued acquired lines. Like the original sorted reader, it keeps the last repeated readout at each location within a segment, then sums across distinct segments. It checks that control and label share the sampling pattern. `--mode retrospective` requires full phase encoding. Use the same mode when listing the resulting NPZ in the run config. For Twix files with multiple measurements, the last containing imaging data is selected by default. `--measurement-index` selects a zero-based entry explicitly. [pyMapVBVD 0.6.1](https://zenodo.org/records/14018818)

Use `--grid pics` when reproducing a center-cropped k-space array from `pics.py`. The default `--grid mdh` centers phase encoding from the Twix acquisition headers. The two choices can differ for asymmetric or undersampled grids. Both use the original readout oversampling removal, asymmetric-readout padding, and segment sum.

`--geometry` takes a NIfTI on the assembled voxel grid in the same orientation as the Twix data. An existing four-frame NIfTI can be supplied with `--target` and can also provide its affine. If both options are omitted, the converter writes an identity affine and the output geometry is in voxel coordinates. For a multi-slab acquisition, list the integer offsets with `--slab-starts`, for example `--slab-starts 0 16 32 48` for four 20-slice slabs. Pass one multi-slab Twix or list single-slab Twix files in output order.

#### NPZ format

| Key | Shape | Meaning |
| --- | --- | --- |
| `control`, `label` | `[S, 4, C, X, Y, Z]` | Complex Cartesian k-space with DC centered along all three spatial axes. Keep the four dynamic frames in acquisition order. Use all physical coils or data already compressed to the checkpoint's coil count (default eight). The model uses control minus label. |
| `target` | `[S, 4, X, Y, Z]` | Supplied reference volume on the same voxel grid. Required for pretraining checkpoint selection and fine-tuning. Optional for evaluation. |
| `mask` | `[S, 4, Y, Z]` or `[S, 4, X, Y, Z]` | Recorded binary sampling mask, required for prospective evaluation. Use the 3D mask when sampling also varies along readout. |
| `readout_mask` | `[S, X]` | Optional acquired readout support for fully phase-encoded scans with asymmetric readout. Twix import generates it when needed. |
| `affine` | `[4, 4]` | Voxel-to-world affine for the assembled output volume. |
| `slab_starts` | `[S]` | Integer slice offset for each slab on the output grid. Start at zero. Optional for one slab. |

Keep `S = 1` as an explicit dimension for a single slab. For training and `mode = "retrospective"`, supply fully sampled phase encoding. The pipeline applies its own masks. For `mode = "prospective"`, supply acquired k-space and the recorded mask shared by control and label for each slab and frame.

For example, if your single-slab arrays are `control` and `label` in `[C, X, Y, Z, 4]` order and a supplied `target` in `[X, Y, Z, 4]` order, package the acquisition as follows.

```python
import numpy as np

np.savez(
    "scan.npz",
    control=np.moveaxis(control, -1, 0)[None].astype(np.complex64),
    label=np.moveaxis(label, -1, 0)[None].astype(np.complex64),
    target=np.moveaxis(np.abs(target), -1, 0)[None].astype(np.float32),
    affine=affine,
)
```

For a prospective bundle whose recorded mask is `[Y, Z, 4]`, add `mask=np.moveaxis(mask, -1, 0)[None]` and omit `target` if you have no reference. When starting from a combined control/label array, identify the two states from your acquisition export before splitting the last axis.

## Model weights

Training creates `pretrain.pt` and `finetune.pt` under `checkpoints` in the configured output directory (`artifacts` by default). Pretraining also writes `pretrain_a.pt` and `pretrain_b.pt` for the two fine-tuning folds. The repository contains the training code. It ships without study weights.

```sh
# Use the final 4D weights from this run
tof2asl eval --config run.toml

# Reconstruct each frame independently with this run's static weights
tof2asl eval --config run.toml --checkpoint pretrain

# Use a standalone checkpoint copied from another run or machine
tof2asl eval --config inference.toml --weights finetune.pt

# Load the original repository's 3D VarNet Lightning checkpoint
python -m pip install '.[legacy]'
tof2asl eval --config inference.toml --weights model.ckpt

# Initialize both folds and the final fit from an external static model
tof2asl finetune --config run.toml --weights pretrain.ckpt
```

An inference-only config needs only the `[[inputs.eval]]` entries. You can also put `weights = "model.ckpt"` at the top of the TOML file for `eval` or `finetune`. That filename is relative to the config. A `--weights` argument is relative to the shell’s working directory. The loader handles the original static and three-frame temporal 3D VarNet layouts, infers the pooling schedule from the upsampling kernels, and reads calibration and coil metadata when available. New training defaults to four depth-pooling stages, matching the verified static checkpoint. Set `architecture.depth_pools = 2` for the variant that pools along depth in the first two encoder stages. When checkpoint metadata is absent, set `calibration` and `virtual_coils` in your config. Exports from `--weights` go under `volumes/external` in the configured output directory.

If a Lightning checkpoint requires Python training metadata, use `--trust-checkpoint` only for files from a trusted source. Checkpoints with plain tensors load without this option. [PyTorch checkpoint serialization](https://docs.pytorch.org/docs/stable/notes/serialization)

## Outputs and reproducibility

Each scan produces `recon.nii.gz` and `rss.nii.gz`, plus `target.nii.gz` when a target is supplied and `cs.nii.gz` or `llr.nii.gz` when requested. Each file has shape `[X, Y, Z, 4]`. NIfTI export uses the supplied affine and every slice. Overlapping slabs use the original cosine blend on the declared grid. RSS is computed from the masked, coil-compressed difference. Legacy checkpoints fit a separate SVD basis for each frame on the first of the two subtracted acquisitions, which is `label` for the documented ordering. Standalone checkpoints use `control` for coil compression. CS and LLR use the same acquisition as their corresponding model for coil calibration.

To reproduce the original NIfTI layouts, run `tof2asl eval --config inference.toml --weights model.ckpt --legacy-export`. This also writes `recon_stack.nii.gz` with all slices of each frame concatenated as `[Y, X, 4 × Z]`, and `recon_mip5.nii.gz` with five planes as `[Y, X, 5]`. The first projection is the maximum over all slices and frames. The next four are the slice maxima for each frame in acquisition order. RSS, requested baselines, and any supplied target get the same exports. Both legacy layouts use an identity affine and swap X and Y without flips, following the original voxel-coordinate convention.

The default run caches one simulation per IXI slab, pretrains up to 50 epochs with batch size 3, and selects a fine-tuning duration by two-fold validation capped at 300 epochs before refitting on both scans. For two-fold validation with an external initializer, use weights selected independently of both fold subjects. SSIM and orthogonal projections are part of the training loss. The simulation follows the original code’s lower clip at mean plus 1.5 standard deviations and upper clip at 0.9 after gamma correction. The paper describes a lower threshold of mean minus 1.5 standard deviations. The retrospective mask generator uses the configured 12 × 6 calibration region and nominal 8× sampling. The supplied mask determines prospective sampling, including 12× inference with an 8× checkpoint.

For matching an earlier retrospective reconstruction, supply its binary `.npy` sampling mask as `mask_file` in that scan’s `[[inputs.eval]]` entry. Use the same mask shape as the NPZ format. This replaces the generated mask. Standalone simulation and generated masks use their own deterministic random streams. Exact study replication requires the original IXI selection, acquisitions, and masks.

The checkpoint records the seed, training options, architecture, acceleration, and calibration size. `tof2asl smoke` exercises simulation, both training stages, retrospective and prospective export, and the PyTorch LLR solver. Add `--baselines cs llr` to the smoke command to exercise BART integration as well.

## Tests

Run the test suite from the repository root.

```sh
python -m pip install '.[twix,legacy]'
python -m unittest discover -s tests -v
```

The suite generates its own phantoms, Twix files, and checkpoints in temporary directories. The training and reconstruction tests run on CPU.
