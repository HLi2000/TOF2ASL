from __future__ import annotations

import itertools
import math
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch

from .data import fft, ifft


def require_bart() -> str:
    executable = shutil.which("bart")
    if executable is None:
        raise ValueError("The optional CS and LLR baselines require the BART executable on PATH.")
    return executable


def _write_cfl(stem: Path, array: np.ndarray) -> None:
    dimensions = (*array.shape, *([1] * (16 - array.ndim)))
    stem.with_suffix(".hdr").write_text("# Dimensions\n" + " ".join(map(str, dimensions)) + "\n")
    np.asarray(array, dtype=np.complex64).ravel(order="F").tofile(stem.with_suffix(".cfl"))


def _read_cfl(stem: Path, shape: tuple[int, ...]) -> np.ndarray:
    array = np.fromfile(stem.with_suffix(".cfl"), dtype=np.complex64)
    if array.size != math.prod(shape):
        raise RuntimeError("BART returned an unexpected reconstruction shape.")
    return array.reshape(shape, order="F")


def _run(executable: str, directory: Path, *arguments: str) -> None:
    result = subprocess.run([executable, *arguments], cwd=directory, capture_output=True, text=True)
    if result.returncode:
        message = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(f"BART {arguments[0]} failed. {message}")


def _bart_time(kspace: torch.Tensor) -> np.ndarray:
    """Map [time, coil, x, y, z] to BART's coil and time axes, 3 and 10."""
    time, coils, nx, ny, nz = kspace.shape
    return kspace.permute(2, 3, 4, 1, 0).cpu().numpy().reshape(nx, ny, nz, coils, *([1] * 6), time)


def reconstruct_baselines(executable: str, calibration_data: torch.Tensor, difference: torch.Tensor,
                          mask: torch.Tensor, methods: tuple[str, ...], device: torch.device,
                          seed: int, *, legacy: bool = False) -> dict[str, torch.Tensor]:
    time, coils, nx, ny, nz = difference.shape
    outputs = {}
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        # Average measured samples across frames without diluting lines sampled
        # in only some frames. This is calibration for the two baselines.
        acquired = torch.where(mask, calibration_data, 0)
        average = acquired.mean(0) if legacy else acquired.sum(0) / mask.sum(0).clamp_min(1)
        _write_cfl(work / "calibration", average.permute(1, 2, 3, 0).cpu().numpy())
        _run(executable, work, "ecalib", "-m1", "-k3", "-r12", "-S", "calibration", "maps")
        if "cs" in methods:
            _write_cfl(work / "difference", _bart_time(difference))
            sampling = mask.expand(time, 1, nx, ny, nz)
            _write_cfl(work / "mask", _bart_time(sampling))
            _run(executable, work, "pics", "-i20", "-R", "T:7:0:0.05", "-R", "T:1024:0:0.0001",
                 "-S", "-p", "mask", "difference", "maps", "cs")
            result = _read_cfl(work / "cs", (nx, ny, nz, time))
            outputs["cs"] = torch.from_numpy(np.abs(result).transpose(3, 0, 1, 2).copy())
        if "llr" in methods:
            maps = _read_cfl(work / "maps", (nx, ny, nz, coils))
            sensitivities = torch.from_numpy(maps.transpose(3, 0, 1, 2).copy()).to(device)
            outputs["llr"] = pogm_llr(difference.to(device), sensitivities, mask.to(device), seed).abs().cpu()
    return outputs


def _patch_shrink(image: torch.Tensor, cut: float, patch: int, rng: torch.Generator) -> torch.Tensor:
    step, half = patch // 2, patch // 2
    offsets = [torch.randint(patch, (), generator=rng, device=image.device).item() for _ in image.shape[1:]]
    grid = [range(offset - half, size, step) for offset, size in zip(offsets, image.shape[1:])]
    total = torch.zeros_like(image)
    weights = torch.zeros_like(image[0].real)
    for centers in itertools.product(*grid):
        region = tuple(slice(max(0, center - half), min(center + half + 1, length))
                       for center, length in zip(centers, image.shape[1:]))
        block = image[(slice(None), *region)]
        matrix = block.flatten(1).T
        u, singular, vh = torch.linalg.svd(matrix, full_matrices=False)
        restored = (u * (singular - cut).clamp_min(0)) @ vh
        total[(slice(None), *region)] += restored.T.reshape_as(block)
        weights[region] += 1
    return torch.where(weights > 0, total / weights.clamp_min(1), image)


@torch.no_grad()
def pogm_llr(data: torch.Tensor, sensitivities: torch.Tensor, mask: torch.Tensor, seed: int,
             lam: float = 0.0000325, patch: int = 6, iterations: int = 20) -> torch.Tensor:
    rng = torch.Generator(device=data.device).manual_seed(seed)
    step_bound = sensitivities.abs().square().sum(0).amax().item()
    if step_bound <= 0 or not math.isfinite(step_bound):
        raise ValueError("LLR requires nonzero and finite coil sensitivity maps.")
    estimate = torch.zeros_like(data[:, 0])
    gradient_point = extrapolated = estimate
    theta, scale = 1.0, 1.0
    for iteration in range(iterations):
        predicted = fft(estimate[:, None] * sensitivities)
        residual = torch.where(mask, predicted - data, 0)
        gradient = (ifft(residual) * sensitivities.conj()).sum(1)
        updated = estimate - gradient / step_bound
        previous = theta
        factor = 8 if iteration == iterations - 1 else 4
        theta = (1 + math.sqrt(1 + factor * theta ** 2)) / 2
        extrapolated = (updated + (previous - 1) / theta * (updated - gradient_point)
                        + previous / theta * (updated - estimate)
                        + (previous - 1) / (step_bound * scale * theta) * (extrapolated - estimate))
        gradient_point = updated
        scale = (2 * previous + theta - 1) / (step_bound * theta)
        estimate = _patch_shrink(extrapolated, lam * scale, patch, rng)
    return estimate
