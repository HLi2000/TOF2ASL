from __future__ import annotations

import tempfile
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from .baselines import reconstruct_baselines, require_bart
from .config import Architecture, Config, Scan
from .data import Acquisition, broadcast_mask, coil_basis, compress, ifft, poisson_mask, read_acquisition, seed_for, tensor_kspace, validate_mask
from .model import VarNet
from .train import checkpoint_file, device_for, read_checkpoint, set_seed


def blend_slabs(slabs: list[torch.Tensor], starts: tuple[int, ...]) -> torch.Tensor:
    if len(slabs) == 1:
        return slabs[0]
    depth = slabs[0].shape[-1]
    output = slabs[0].new_zeros((*slabs[0].shape[:-1], starts[-1] + depth))
    weights = output.new_zeros(output.shape[-1])
    for index, (slab, start) in enumerate(zip(slabs, starts)):
        taper = output.new_ones(depth)
        before = max(0, starts[index - 1] + depth - start) if index > 0 else 0
        after = max(0, start + depth - starts[index + 1]) if index + 1 < len(starts) else 0
        if before:
            angles = torch.linspace(0, torch.pi, before, device=output.device)
            taper[:before] *= (1 - angles.cos()) / 2
        if after:
            angles = torch.linspace(0, torch.pi, after, device=output.device)
            taper[-after:] *= (1 + angles.cos()) / 2
        output[..., start:start + depth] += slab * taper
        weights[start:start + depth] += taper
    return output / weights


def _write_nifti(directory: Path, name: str, voxels: torch.Tensor, affine: np.ndarray) -> None:
    directory.mkdir(exist_ok=True, parents=True)
    data = voxels.contiguous().numpy().astype(np.float32, copy=False)
    if not np.isfinite(data).all():
        raise RuntimeError(f"The {name} volume contains non-finite values.")
    image = nib.Nifti1Image(data, affine)
    with tempfile.TemporaryDirectory(dir=directory) as folder:
        temporary = Path(folder) / f"{name}.nii.gz"
        nib.save(image, temporary)
        temporary.replace(directory / temporary.name)


def _write_volume(directory: Path, name: str, volume: torch.Tensor, affine: np.ndarray,
                  *, legacy_export: bool = False) -> None:
    _write_nifti(directory, name, volume.movedim(0, -1), affine)
    if legacy_export:
        # The original save_outputs_as_nii swaps the two in-plane axes.
        identity = np.eye(4)
        _write_nifti(directory, f"{name}_stack", volume.permute(2, 1, 0, 3).flatten(2), identity)
        frames = volume.amax(dim=-1)
        projections = torch.cat((frames.amax(dim=0, keepdim=True), frames), dim=0)
        _write_nifti(directory, f"{name}_mip5", projections.permute(2, 1, 0), identity)


def sampling_mask(config: Config, scan: Scan, acquisition: Acquisition, index: int,
                  replay: np.ndarray | None = None) -> torch.Tensor:
    readout = torch.from_numpy(acquisition.readout_mask[index]) if acquisition.readout_mask is not None else None
    if replay is not None:
        return broadcast_mask(torch.from_numpy(replay[index]), readout)
    if scan.mode == "prospective":
        return broadcast_mask(torch.from_numpy(acquisition.mask[index]), readout)
    acceleration = config.acceleration if scan.acceleration is None else scan.acceleration
    seed = seed_for(config.seed, "retrospective-mask", scan.id, repr(acceleration), index)
    plane = poisson_mask(acquisition.control.shape[-2:], acceleration, config.calibration, seed)
    return broadcast_mask(plane.expand(acquisition.control.shape[1], -1, -1), readout)


@torch.inference_mode()
def evaluate(config: Config, baselines: tuple[str, ...] = (), *, checkpoint: str = "finetune",
             weights: Path | None = None, trust_checkpoint: bool = False, legacy_export: bool = False) -> None:
    if not config.evaluation:
        raise ValueError("Add at least one held-out scan to inputs.eval.")
    if set(baselines) - {"cs", "llr"}:
        raise ValueError("Baseline names are cs and llr.")
    bart = require_bart() if baselines else None
    set_seed(config.seed)
    device = device_for(config.device)
    file = checkpoint_file(config, checkpoint) if weights is None else weights
    state = read_checkpoint(file, calibration=config.calibration, virtual_coils=config.virtual_coils,
                            trust_checkpoint=trust_checkpoint)
    config = replace(config, calibration=tuple(state["calibration"]), virtual_coils=state["virtual_coils"])
    output_group = checkpoint if weights is None else "external"
    legacy_math = state.get("legacy_math", False)
    model = VarNet(Architecture(**state["architecture"]), config.calibration, temporal=state["temporal"],
                   legacy_math=legacy_math).to(device)
    model.load_state_dict(state["weights"])
    del state
    model.eval()
    for scan in config.evaluation:
        acquisition = read_acquisition(scan)
        replay = None
        if scan.mask_file is not None:
            if scan.mode != "retrospective" or scan.mask_file.suffix.lower() != ".npy":
                raise ValueError("Provide a .npy mask file for retrospective evaluation.")
            replay = validate_mask(np.load(scan.mask_file, allow_pickle=False), acquisition.control.shape, scan.id)
        outputs = defaultdict(list)
        for index, (control_data, label_data) in enumerate(zip(acquisition.control, acquisition.label)):
            mask = sampling_mask(config, scan, acquisition, index, replay)
            control = torch.where(mask, tensor_kspace(control_data), 0)
            label = torch.where(mask, tensor_kspace(label_data), 0)
            basis = coil_basis(label if legacy_math else control, config.virtual_coils, legacy=legacy_math)
            difference = compress(control - label, basis)
            measured = difference.to(device)
            outputs["recon"].append(model.reconstruct(measured, mask.to(device)).cpu())
            outputs["rss"].append(torch.linalg.vector_norm(ifft(measured), dim=1).cpu())
            if bart is not None:
                seed = seed_for(config.seed, "llr", scan.id, index)
                calibration_data = label if legacy_math else control
                extras = reconstruct_baselines(bart, compress(calibration_data, basis), difference, mask,
                                               baselines, device, seed, legacy=legacy_math)
                for name, volume in extras.items():
                    outputs[name].append(volume)
            if acquisition.target is not None:
                outputs["target"].append(torch.from_numpy(np.abs(acquisition.target[index]).astype(np.float32)))
        directory = config.output / "volumes" / output_group / scan.id
        for name, slabs in outputs.items():
            _write_volume(directory, name, blend_slabs(slabs, acquisition.slab_starts), acquisition.affine,
                          legacy_export=legacy_export)
        print(f"Exported {', '.join(outputs)} for {scan.id}")
