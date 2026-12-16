from __future__ import annotations

import math
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Scan:
    id: str
    subject: str
    file: Path
    mode: str = "retrospective"
    acceleration: float | None = None
    mask_file: Path | None = None


@dataclass(frozen=True)
class Architecture:
    cascades: int = 12
    pools: int = 4
    channels: int = 18
    sensitivity_channels: int = 8
    depth_pools: int = 4


@dataclass(frozen=True)
class Training:
    pretrain_epochs: int = 50
    pretrain_batch_size: int = 3
    pretrain_patience: int = 10
    finetune_epochs: int = 300
    finetune_patience: int = 25
    lr: float = 3e-4
    amp: bool = True


@dataclass(frozen=True)
class Config:
    output: Path
    weights: Path | None = None
    ixi_dir: Path | None = None
    ixi_manifest: Path | None = None
    finetune: tuple[Scan, ...] = ()
    evaluation: tuple[Scan, ...] = ()
    seed: int = 2024
    device: str = "auto"
    ixi_count: int = 341
    acceleration: float = 8.0
    calibration: tuple[int, int] = (12, 6)
    virtual_coils: int = 8
    architecture: Architecture = field(default_factory=Architecture)
    training: Training = field(default_factory=Training)

    def training_scans(self) -> tuple[Scan, Scan]:
        if len(self.finetune) != 2 or len({scan.subject for scan in self.finetune}) != 2:
            raise ValueError("Provide two fine-tuning scans from two distinct subjects.")
        return self.finetune[0], self.finetune[1]


def load_config(file: Path) -> Config:
    with file.open("rb") as stream:
        options = tomllib.load(stream)
    root = file.resolve().parent
    inputs = options.pop("inputs", {})

    def scan_list(key: str) -> tuple[Scan, ...]:
        scans = []
        for entry in inputs.get(key, []):
            item = {**entry, "file": root / entry["file"]}
            if "mask_file" in item:
                item["mask_file"] = root / item["mask_file"]
            scans.append(Scan(**item))
        for scan in scans:
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", scan.id):
                raise ValueError("Scan IDs must be anonymous names using letters, digits, underscores, or hyphens.")
            if not scan.subject.strip():
                raise ValueError("Each acquired scan requires a pseudonymous subject key.")
            if scan.mode not in {"retrospective", "prospective"}:
                raise ValueError("Scan mode must be retrospective or prospective.")
            if scan.acceleration is not None and (not math.isfinite(scan.acceleration) or scan.acceleration < 1):
                raise ValueError("Acceleration must be finite and at least 1.")
            if scan.mask_file is not None and (key != "eval" or scan.mode != "retrospective" or scan.acceleration is not None):
                raise ValueError("mask_file is for retrospective evaluation and replaces the generated acceleration mask.")
        if len({scan.id for scan in scans}) != len(scans):
            raise ValueError("Scan IDs must be unique within each input group.")
        if len({scan.file.resolve() for scan in scans}) != len(scans):
            raise ValueError("Each scan bundle can occur only once within an input group.")
        return tuple(scans)

    finetune, evaluation = scan_list("finetune"), scan_list("eval")
    if any(scan.mode != "retrospective" or scan.acceleration is not None for scan in finetune):
        raise ValueError("Fine-tuning uses fully sampled inputs and the training acceleration.")
    if {scan.subject for scan in finetune} & {scan.subject for scan in evaluation}:
        raise ValueError("Fine-tuning and evaluation subjects must be disjoint.")
    if {scan.file.resolve() for scan in finetune} & {scan.file.resolve() for scan in evaluation}:
        raise ValueError("Fine-tuning and evaluation bundles must be disjoint.")
    if set(inputs) - {"ixi_dir", "ixi_manifest", "finetune", "eval"}:
        raise ValueError("Unrecognized input configuration key.")
    weights = options.pop("weights", None)
    config = Config(
        output=root / options.pop("output", "artifacts"),
        weights=root / weights if weights is not None else None,
        ixi_dir=root / inputs["ixi_dir"] if "ixi_dir" in inputs else None,
        ixi_manifest=root / inputs["ixi_manifest"] if "ixi_manifest" in inputs else None,
        finetune=finetune,
        evaluation=evaluation,
        architecture=Architecture(**options.pop("architecture", {})),
        training=Training(**options.pop("training", {})),
        calibration=tuple(options.pop("calibration", (12, 6))),
        **options,
    )
    if config.ixi_dir is not None and config.ixi_manifest is not None:
        raise ValueError("Supply either an IXI directory or an exact IXI manifest.")
    if (len(config.calibration) != 2 or min(config.calibration) < 1
            or not math.isfinite(config.acceleration) or config.acceleration < 1
            or config.virtual_coils < 1 or config.ixi_count < 1 or config.seed < 0):
        raise ValueError("Check calibration size, acceleration, coil count, IXI count, and seed.")
    architecture = config.architecture
    if (not 1 <= architecture.pools <= 4 or not 0 <= architecture.depth_pools <= 4
            or min(architecture.cascades, architecture.channels, architecture.sensitivity_channels) < 1):
        raise ValueError("Check the architecture dimensions and pooling levels.")
    training = config.training
    if min(training.pretrain_epochs, training.pretrain_batch_size, training.pretrain_patience,
           training.finetune_epochs, training.finetune_patience, training.lr) <= 0 or not math.isfinite(training.lr):
        raise ValueError("Training epochs, batch size, patience, and learning rate must be positive.")
    return config
