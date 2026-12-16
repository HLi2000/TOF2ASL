from __future__ import annotations

import math
import os
import pickle
import tempfile
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .config import Architecture, Config, Scan
from .data import augment, broadcast_mask, coil_basis, compress, poisson_mask, read_acquisition, seed_for, tensor_kspace
from .legacy import convert_legacy
from .model import VarNet, transfer_spatial_weights
from .simulate import cached_slabs


def device_for(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type not in {"cpu", "cuda"} or (device.type == "cuda" and not torch.cuda.is_available()):
        raise ValueError("Use CPU or an available CUDA device.")
    return device


def set_seed(seed: int) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def _ssim_loss(prediction: torch.Tensor, target: torch.Tensor, data_range: torch.Tensor) -> torch.Tensor:
    dimensions = prediction.ndim - 2
    width = min(7, *prediction.shape[2:])
    if width < 2:
        raise ValueError("Training volumes must contain at least two voxels per spatial dimension.")
    pool = F.avg_pool3d if dimensions == 3 else F.avg_pool2d
    mean_prediction, mean_target = pool(prediction, width, stride=1), pool(target, width, stride=1)
    correction = width ** 2 / (width ** 2 - 1)
    variance_prediction = correction * (pool(prediction.square(), width, stride=1) - mean_prediction.square())
    variance_target = correction * (pool(target.square(), width, stride=1) - mean_target.square())
    covariance = correction * (pool(prediction * target, width, stride=1) - mean_prediction * mean_target)
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    mean_term = (2 * mean_prediction * mean_target + c1) / (mean_prediction.square() + mean_target.square() + c1)
    contrast_term = (2 * covariance + c2) / (variance_prediction.clamp_min(0) + variance_target.clamp_min(0) + c2)
    return 1 - (mean_term * contrast_term).mean()


def training_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    prediction, target = prediction.float().unsqueeze(1), target.float().unsqueeze(1)
    peak = target.max()
    scale = torch.where(peak > 0, peak, 1)
    prediction, target = prediction / scale, target / scale
    data_range = target.max() - target.min()
    data_range = torch.where(data_range > 0, data_range, 1)
    with torch.no_grad():
        intensity = torch.maximum(prediction, target)
        low, high = intensity.min(), intensity.max()
        span = high - low
        position = (intensity - low) / torch.where(span > 0, span, 1)
        histogram = torch.histc(position, bins=100, min=0, max=1)
        indices = (position * 99).long().clamp(0, 99)
        weights = (histogram + 1000).reciprocal()[indices]
        weights /= weights.sum()
    weighted_error = (weights * (prediction - target).abs()).sum()
    pooled_prediction, pooled_target = prediction.amax(0, keepdim=True), target.amax(0, keepdim=True)
    projections = []
    for axis in (2, 3, 4):
        projected_prediction = pooled_prediction.amax(axis)
        projected_target = pooled_target.amax(axis)
        projections.append(0.5 * _ssim_loss(projected_prediction, projected_target, data_range)
                           + 0.5 * scale * F.l1_loss(projected_prediction, projected_target))
    return 0.1 * _ssim_loss(prediction, target, data_range) + 0.9 * weighted_error + 0.1 * torch.stack(projections).mean()


def checkpoint_file(config: Config, name: str) -> Path:
    return config.output / "checkpoints" / f"{name}.pt"


def save_checkpoint(model: VarNet, config: Config, name: str, epoch: int) -> None:
    file = checkpoint_file(config, name)
    file.parent.mkdir(parents=True, exist_ok=True)
    training = asdict(config.training)
    state = dict(version=1, weights=model.state_dict(), architecture=asdict(model.architecture), temporal=model.temporal,
                 legacy_math=model.legacy_math,
                 calibration=model.calibration, virtual_coils=config.virtual_coils, acceleration=config.acceleration,
                 seed=config.seed, epoch=epoch, training=training)
    with tempfile.NamedTemporaryFile(dir=file.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            torch.save(state, stream)
            stream.close()
            temporary.replace(file)
        finally:
            temporary.unlink(missing_ok=True)


def read_checkpoint(file: Path, *, calibration: tuple[int, int] = (12, 6), virtual_coils: int = 8,
                    trust_checkpoint: bool = False) -> dict:
    if tuple(map(int, torch.__version__.split(".")[:2])) < (2, 6):
        raise RuntimeError("Checkpoint loading requires PyTorch 2.6 or later.")
    try:
        result = torch.load(file, map_location="cpu", weights_only=True)
    except pickle.UnpicklingError as error:
        if not trust_checkpoint:
            raise ValueError("This checkpoint contains pickled training metadata. Use --trust-checkpoint only for a checkpoint you trust.") from error
        try:
            result = torch.load(file, map_location="cpu", weights_only=False)
        except ImportError as dependency:
            raise ValueError("The checkpoint needs its original metadata dependencies. Install the legacy extra first.") from dependency
    required = {"weights", "architecture", "temporal", "calibration", "virtual_coils"}
    if not isinstance(result, dict):
        raise ValueError("Expected a standalone checkpoint or an original 3D VarNet state_dict.")
    if result.get("version") == 1 and required.issubset(result):
        result["architecture"].setdefault("depth_pools", 2)
        return result
    return convert_legacy(result, calibration, virtual_coils)


def load_checkpoint(config: Config, name: str) -> dict:
    result = read_checkpoint(checkpoint_file(config, name))
    if result["virtual_coils"] != config.virtual_coils or tuple(result["calibration"]) != config.calibration:
        raise ValueError("Checkpoint calibration or virtual coil count does not match the run.")
    return result


@dataclass
class Slab:
    kspace: torch.Tensor
    target: torch.Tensor
    validation_mask: torch.Tensor
    readout: torch.Tensor | None = None


def _training_slabs(config: Config, scan: Scan, *, legacy_math: bool = False) -> list[Slab]:
    acquisition = read_acquisition(scan, require_target=True)
    slabs = []
    for index, (control_data, label_data, target_data) in enumerate(zip(acquisition.control, acquisition.label, acquisition.target)):
        control, label = tensor_kspace(control_data), tensor_kspace(label_data)
        readout = torch.from_numpy(acquisition.readout_mask[index]) if acquisition.readout_mask is not None else None
        if readout is not None:
            acquired = readout[:, None, None]
            control, label = torch.where(acquired, control, 0), torch.where(acquired, label, 0)
        basis = coil_basis(label if legacy_math else control, config.virtual_coils, legacy=legacy_math)
        kspace = compress(control - label, basis)
        target = torch.from_numpy(np.abs(target_data).astype(np.float32))
        seed = seed_for(config.seed, "validation-mask", scan.id, index)
        plane = poisson_mask(kspace.shape[-2:], config.acceleration, config.calibration, seed)
        mask = broadcast_mask(plane.expand(kspace.shape[0], -1, -1), readout)
        slabs.append(Slab(kspace, target, mask, readout))
    return slabs


def _mixed_precision(config: Config, device: torch.device):
    enabled = config.training.amp and device.type == "cuda" and torch.cuda.is_bf16_supported()
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=enabled)


def _train_step(model: VarNet, optimizer, config: Config, device: torch.device,
                kspace: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> None:
    optimizer.zero_grad(set_to_none=True)
    with _mixed_precision(config, device):
        output = model(kspace.to(device), mask.to(device))
    loss = training_loss(output, target.to(device))
    if not torch.isfinite(loss):
        raise RuntimeError("The training objective became non-finite.")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()


def _pretrain_epoch(model: VarNet, optimizer, config: Config, device: torch.device,
                    samples: list[Path], epoch: int) -> None:
    model.train()
    rng = np.random.default_rng(seed_for(config.seed, "pretraining", epoch))
    sequence = rng.permutation(len(samples))
    batch_size = config.training.pretrain_batch_size
    for start in range(0, len(sequence), batch_size):
        kspaces, targets, masks = [], [], []
        for index in sequence[start:start + batch_size]:
            with np.load(samples[index], allow_pickle=False) as sample:
                kspace = tensor_kspace(sample["kspace"])
                target = torch.from_numpy(sample["target"])
            mask = poisson_mask(kspace.shape[-2:], config.acceleration, config.calibration, int(rng.integers(2 ** 32)))
            kspaces.append(kspace)
            targets.append(target)
            masks.append(mask)
        _train_step(model, optimizer, config, device, torch.stack(kspaces), torch.stack(targets), broadcast_mask(torch.stack(masks)))


def _finetune_epoch(model: VarNet, optimizer, config: Config, device: torch.device,
                    slabs: list[Slab], epoch: int, track: str) -> None:
    model.train()
    rng = np.random.default_rng(seed_for(config.seed, "finetuning", track, epoch))
    for index in rng.permutation(len(slabs)):
        slab = slabs[index]
        kspace, target, readout = augment(slab.kspace, slab.target, int(rng.integers(2 ** 32)), slab.readout)
        plane = poisson_mask(kspace.shape[-2:], config.acceleration, config.calibration, int(rng.integers(2 ** 32)))
        mask = broadcast_mask(plane.expand(kspace.shape[0], -1, -1), readout)
        for window in (slice(0, 3), slice(1, 4)):
            _train_step(model, optimizer, config, device, kspace[window], target[window], mask[window])


@torch.inference_mode()
def _validation_objective(model: VarNet, config: Config, device: torch.device, slabs: list[Slab]) -> float:
    model.eval()
    losses = []
    for slab in slabs:
        windows = (slice(0, 3), slice(1, 4)) if model.temporal else tuple(slice(index, index + 1) for index in range(4))
        for window in windows:
            with _mixed_precision(config, device):
                output = model(slab.kspace[window].to(device), slab.validation_mask[window].to(device))
            losses.append(training_loss(output, slab.target[window].to(device)).item())
    objective = math.fsum(losses) / len(losses)
    if not math.isfinite(objective):
        raise RuntimeError("The validation objective became non-finite.")
    return objective


@dataclass
class EarlyStop:
    best: float = math.inf
    epoch: int = 0

    def update(self, loss: float, epoch: int) -> bool:
        if loss < self.best:
            self.best, self.epoch = loss, epoch
            return True
        return False

    def active(self, epoch: int, patience: int) -> bool:
        return epoch - self.epoch < patience


def pretrain(config: Config) -> None:
    device = device_for(config.device)
    set_seed(config.seed)
    validation_a, validation_b = (_training_slabs(config, scan) for scan in config.training_scans())
    samples = cached_slabs(config)
    model = VarNet(config.architecture, config.calibration).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.training.lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=40, gamma=0.1)
    tracks = {name: EarlyStop() for name in ("pretrain_a", "pretrain_b", "pretrain")}
    patience = config.training.pretrain_patience
    for epoch in range(1, config.training.pretrain_epochs + 1):
        _pretrain_epoch(model, optimizer, config, device, samples, epoch)
        scheduler.step()
        a = _validation_objective(model, config, device, validation_a)
        b = _validation_objective(model, config, device, validation_b)
        for (name, tracker), objective in zip(tracks.items(), (a, b, (a + b) / 2)):
            if tracker.active(epoch - 1, patience) and tracker.update(objective, epoch):
                save_checkpoint(model, config, name, epoch)
        print(f"Pretraining epoch {epoch}/{config.training.pretrain_epochs}", flush=True)
        if not any(tracker.active(epoch, patience) for tracker in tracks.values()):
            break


def _new_temporal(config: Config, name: str, device: torch.device, track: str, external: dict | None):
    set_seed(seed_for(config.seed, "temporal-init", track))
    state = load_checkpoint(config, name) if external is None else external
    if state["temporal"]:
        raise ValueError("Fine-tuning initialization requires a static 3D checkpoint.")
    if external is None and (state["seed"] != config.seed or state["acceleration"] != config.acceleration):
        raise ValueError("Fine-tuning requires the static checkpoint for this simulation seed and acceleration.")
    model = VarNet(Architecture(**state["architecture"]), config.calibration, temporal=True,
                   legacy_math=state.get("legacy_math", False))
    transfer_spatial_weights(model, state["weights"])
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.training.lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=240, gamma=0.1)
    return model, optimizer, scheduler


def _select_finetune_epoch(config: Config, device: torch.device, a: list[Slab], b: list[Slab], external: dict | None) -> int:
    folds = [(_new_temporal(config, "pretrain_a", device, "a", external), a, b, "a"),
             (_new_temporal(config, "pretrain_b", device, "b", external), b, a, "b")]
    best = EarlyStop()
    for epoch in range(1, config.training.finetune_epochs + 1):
        losses = []
        for (model, optimizer, scheduler), training, validation, track in folds:
            _finetune_epoch(model, optimizer, config, device, training, epoch, track)
            scheduler.step()
            losses.append(_validation_objective(model, config, device, validation))
        best.update(sum(losses) / 2, epoch)
        print(f"Fine-tuning validation epoch {epoch}/{config.training.finetune_epochs}", flush=True)
        if not best.active(epoch, config.training.finetune_patience):
            break
    return best.epoch


def finetune(config: Config, *, weights: Path | None = None, trust_checkpoint: bool = False) -> None:
    device = device_for(config.device)
    external = None
    if weights is not None:
        external = read_checkpoint(weights, calibration=config.calibration, virtual_coils=config.virtual_coils,
                                   trust_checkpoint=trust_checkpoint)
        if external["temporal"]:
            raise ValueError("Fine-tuning initialization requires a static 3D checkpoint.")
        config = replace(config, calibration=tuple(external["calibration"]), virtual_coils=external["virtual_coils"])
    legacy_math = external is not None and external.get("legacy_math", False)
    a, b = (_training_slabs(config, scan, legacy_math=legacy_math) for scan in config.training_scans())
    epochs = _select_finetune_epoch(config, device, a, b, external)
    model, optimizer, scheduler = _new_temporal(config, "pretrain", device, "final", external)
    for epoch in range(1, epochs + 1):
        _finetune_epoch(model, optimizer, config, device, a + b, epoch, "final")
        scheduler.step()
        print(f"Fine-tuning on both scans epoch {epoch}/{epochs}", flush=True)
    save_checkpoint(model, config, "finetune", epochs)
