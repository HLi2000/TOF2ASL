from __future__ import annotations

import hashlib
import json
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from numba import njit

from .config import Scan

SPATIAL = (-3, -2, -1)


def seed_for(seed: int, *parts: int | str) -> int:
    payload = json.dumps([seed, *parts], separators=(",", ":")).encode()
    return int.from_bytes(hashlib.blake2s(payload, digest_size=4).digest(), "little")


def fft(x: torch.Tensor) -> torch.Tensor:
    return torch.fft.fftshift(torch.fft.fftn(torch.fft.ifftshift(x, dim=SPATIAL), dim=SPATIAL, norm="ortho"), dim=SPATIAL)


def ifft(x: torch.Tensor) -> torch.Tensor:
    return torch.fft.fftshift(torch.fft.ifftn(torch.fft.ifftshift(x, dim=SPATIAL), dim=SPATIAL, norm="ortho"), dim=SPATIAL)


def calibration_slices(shape: tuple[int, int], calibration: tuple[int, int]) -> tuple[slice, slice]:
    if any(width > size for size, width in zip(shape, calibration)):
        raise ValueError("The calibration region exceeds the phase-encoding grid.")
    starts = [size // 2 - width // 2 for size, width in zip(shape, calibration)]
    return slice(starts[0], starts[0] + calibration[0]), slice(starts[1], starts[1] + calibration[1])


@njit
def _poisson_disc(radius_x, radius_y, cy0, cy1, cz0, cz1, seed):
    """Variable-radius Bridson sampling with a fully sampled calibration block."""
    ny, nz = radius_x.shape
    mask = np.zeros((ny, nz), dtype=np.bool_)
    mask[cy0:cy1, cz0:cz1] = True
    np.random.seed(seed)
    active = np.empty((ny * nz + 1, 2), dtype=np.int64)
    count = 0
    for y in range(cy0, cy1):
        for z in range(cz0, cz1):
            active[count] = y, z
            count += 1
    while count:
        index = np.random.randint(count)
        y, z = active[index]
        ry, rz = radius_y[y, z], radius_x[y, z]
        accepted = False
        for _ in range(20):
            angle = np.random.uniform(0.0, 2 * np.pi)
            distance = np.sqrt(np.random.uniform(1.0, 4.0))
            yy = y + ry * distance * np.sin(angle)
            zz = z + rz * distance * np.cos(angle)
            if not (0 <= yy < ny and 0 <= zz < nz) or mask[int(yy), int(zz)]:
                continue
            accepted = True
            for iy in range(max(0, int(yy - ry)), min(ny, int(yy + ry) + 1)):
                for iz in range(max(0, int(zz - rz)), min(nz, int(zz + rz) + 1)):
                    if mask[iy, iz] and ((yy - iy) / radius_y[iy, iz]) ** 2 + ((zz - iz) / radius_x[iy, iz]) ** 2 < 1:
                        accepted = False
            if accepted:
                cell_y, cell_z = int(yy), int(zz)
                mask[cell_y, cell_z] = True
                active[count] = cell_y, cell_z
                count += 1
                break
        if not accepted:
            count -= 1
            active[index] = active[count]
    return mask


def poisson_mask(shape: tuple[int, int], acceleration: float, calibration: tuple[int, int], seed: int) -> torch.Tensor:
    cy, cz = calibration_slices(shape, calibration)
    ny, nz = shape
    if acceleration == 1:
        return torch.ones(shape, dtype=torch.bool)
    target = round(ny * nz / acceleration)
    if target < calibration[0] * calibration[1]:
        raise ValueError("The requested acceleration cannot fit the fully sampled calibration block.")
    y, z = np.ogrid[:ny, :nz]
    dy = np.maximum(np.abs(y - ny // 2) - calibration[0] / 2, 0.0)
    dz = np.maximum(np.abs(z - nz // 2) - calibration[1] / 2, 0.0)
    radius = np.hypot(dy / max(dy.max(), 1), dz / max(dz.max(), 1))
    density = 1.0 + 1000.0 * radius
    corner = radius < 1
    corner[cy, cz] = True
    if target > corner.sum():
        corner.fill(True)
    lo, hi = 0.0, 2.0
    best, error = None, float("inf")
    for _ in range(32):
        exponent = (lo + hi) / 2
        distance = density ** exponent
        candidate = _poisson_disc(
            np.maximum(distance * nz / max(shape), 1),
            np.maximum(distance * ny / max(shape), 1),
            cy.start, cy.stop, cz.start, cz.stop, seed,
        ) & corner
        count = int(candidate.sum())
        if abs(count - target) < error:
            best, error = candidate, abs(count - target)
        if error <= max(1, 0.003 * target):
            break
        if count > target:
            lo = exponent
        else:
            hi = exponent
    if best is None or error > max(2, 0.05 * target):
        raise ValueError("Could not construct a Poisson-disc mask near the requested acceleration for this grid.")
    return torch.from_numpy(best)


def write_npz(file: Path, **arrays: np.ndarray) -> None:
    file.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=file.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            np.savez(stream, **arrays)
            stream.close()
            temporary.replace(file)
        finally:
            temporary.unlink(missing_ok=True)


@dataclass
class Acquisition:
    control: np.ndarray
    label: np.ndarray
    target: np.ndarray | None
    mask: np.ndarray | None
    affine: np.ndarray
    slab_starts: tuple[int, ...]
    readout_mask: np.ndarray | None = None


def validate_affine(affine: np.ndarray, acquisition: str) -> None:
    if (affine.shape != (4, 4) or not np.isfinite(affine).all()
            or abs(np.linalg.det(affine)) < 1e-12 or not np.allclose(affine[3], [0, 0, 0, 1])):
        raise ValueError(f"{acquisition} requires a finite and invertible voxel affine.")


def validate_slab_starts(starts: np.ndarray, slabs: int, nz: int, acquisition: str) -> None:
    if starts.shape != (slabs,) or not np.issubdtype(starts.dtype, np.integer) or starts[0] != 0:
        raise ValueError(f"{acquisition} requires one integer slab start per slab, starting at zero.")
    if np.any(np.diff(starts) <= 0) or np.any(np.diff(starts) > nz):
        raise ValueError(f"{acquisition} slab starts must increase without gaps.")


def validate_mask(mask: np.ndarray, shape: tuple[int, ...], acquisition: str) -> np.ndarray:
    slabs, times, _, nx, ny, nz = shape
    if mask.shape not in {(slabs, times, ny, nz), (slabs, times, nx, ny, nz)} or not np.isin(mask, [0, 1]).all():
        raise ValueError(f"{acquisition} requires a binary mask shaped [S, 4, Y, Z] or [S, 4, X, Y, Z].")
    mask = mask.astype(bool, copy=False)
    if not mask.reshape(slabs, times, -1).any(axis=-1).all():
        raise ValueError(f"{acquisition} requires acquired samples in every slab and frame.")
    return mask


def read_acquisition(scan: Scan, require_target: bool = False) -> Acquisition:
    if scan.file.suffix.lower() != ".npz":
        raise ValueError(f"{scan.id} needs one .npz acquisition bundle containing control, label, and affine.")
    with np.load(scan.file, allow_pickle=False) as bundle:
        required = {"control", "label", "affine"}
        missing = required.difference(bundle.files)
        if missing:
            raise ValueError(f"{scan.id} is missing acquisition arrays: {', '.join(sorted(missing))}.")
        control, label = bundle["control"], bundle["label"]
        target = bundle["target"] if "target" in bundle else None
        mask = bundle["mask"] if "mask" in bundle else None
        readout = bundle["readout_mask"] if "readout_mask" in bundle else None
        affine = bundle["affine"]
        starts = bundle["slab_starts"] if "slab_starts" in bundle else np.array([0])
    if (control.ndim != 6 or control.shape != label.shape or control.shape[1] != 4
            or min(control.shape) < 1 or not np.iscomplexobj(control) or not np.iscomplexobj(label)):
        raise ValueError(f"{scan.id} requires complex control and label arrays with shape [S, 4, C, X, Y, Z].")
    slabs, times, _, nx, ny, nz = control.shape
    validate_affine(affine, scan.id)
    validate_slab_starts(starts, slabs, nz, scan.id)
    if target is None and require_target:
        raise ValueError(f"{scan.id} requires a supplied training target.")
    if target is not None and (target.shape != (slabs, times, nx, ny, nz) or not np.isfinite(target).all()):
        raise ValueError(f"{scan.id} target must be finite and match [S, 4, X, Y, Z].")
    if mask is not None:
        mask = validate_mask(mask, control.shape, scan.id)
    if scan.mode == "prospective" and mask is None:
        raise ValueError(f"{scan.id} requires its acquired sampling mask.")
    if scan.mode == "retrospective" and mask is not None and not mask.all():
        raise ValueError(f"{scan.id} must be fully sampled for retrospective undersampling.")
    if readout is not None:
        if readout.shape != (slabs, nx) or not np.isin(readout, [0, 1]).all() or not readout.any(axis=1).all():
            raise ValueError(f"{scan.id} requires a binary readout_mask shaped [S, X] with acquired samples in each slab.")
        readout = readout.astype(bool, copy=False)
    return Acquisition(control, label, target, mask, affine, tuple(map(int, starts)), readout)


def tensor_kspace(array: np.ndarray) -> torch.Tensor:
    tensor = torch.from_numpy(np.asarray(array, dtype=np.complex64, order="C"))
    if not torch.isfinite(tensor).all():
        raise ValueError("K-space values must be finite.")
    return tensor


def coil_basis(kspace: torch.Tensor, num_coils: int, *, legacy: bool = False) -> torch.Tensor | None:
    coils = kspace.shape[1]
    if coils < num_coils:
        raise ValueError(f"Requested {num_coils} virtual coils from {coils} input coils.")
    if coils == num_coils:
        return None
    if legacy:
        try:
            import dask.array as da
        except ImportError as error:
            raise ValueError("Original coil compression requires the standalone package's legacy extra.") from error
        # RawTOFDataSet fits a separate 3D compression on each acquired frame.
        frames = []
        for frame in kspace:
            samples = frame.reshape(coils, -1).numpy()
            vectors, _, _ = da.linalg.svd(da.asarray(samples).persist())
            frames.append(torch.from_numpy(np.asarray(vectors[:, :num_coils]).conj().T.copy()))
        return torch.stack(frames)
    # Left singular vectors from the coil covariance. Summing per frame avoids
    # materializing the transposed, flattened acquisition.
    covariance = torch.zeros((coils, coils), dtype=kspace.dtype, device=kspace.device)
    for frame in kspace:
        samples = frame.flatten(1)
        covariance += samples @ samples.mH
    _, vectors = torch.linalg.eigh(covariance)
    vectors = vectors[:, -num_coils:].flip(1)
    # Remove the arbitrary SVD phase for reproducible virtual coils.
    anchors = vectors.gather(0, vectors.abs().argmax(dim=0, keepdim=True))
    vectors = vectors * (anchors.conj() / anchors.abs().clamp_min(1e-12))
    return vectors.mH.contiguous()


def compress(kspace: torch.Tensor, basis: torch.Tensor | None) -> torch.Tensor:
    if basis is None:
        return kspace
    compressed = basis @ kspace.flatten(2)
    return compressed.unflatten(-1, kspace.shape[-3:])


def broadcast_mask(plane: torch.Tensor, readout: torch.Tensor | None = None) -> torch.Tensor:
    """Expand a frame-indexed phase plane or volume for broadcasting over coils."""
    expanded = plane[:, None, None] if plane.ndim == 3 else plane[:, None]
    return expanded if readout is None else expanded & readout[None, None, :, None, None]


def augment(kspace: torch.Tensor, target: torch.Tensor, seed: int, readout: torch.Tensor | None = None
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    rng = np.random.default_rng(seed)
    nx, ny, nz = target.shape[-3:]
    for axis, size in zip(SPATIAL, (nx, ny, nz)):
        if rng.random() < 0.5:
            indices = (2 * (size // 2) - torch.arange(size, device=kspace.device)) % size
            kspace = kspace.index_select(axis, indices)
            target = target.index_select(axis, indices)
            if axis == -3 and readout is not None:
                readout = readout.index_select(0, indices)
    dx = int(rng.integers(-(nx // 2), nx // 2 + 1))
    dy = int(rng.integers(-(ny // 2), ny // 2 + 1))
    fx = torch.fft.fftshift(torch.fft.fftfreq(nx, device=kspace.device))
    fy = torch.fft.fftshift(torch.fft.fftfreq(ny, device=kspace.device))
    phase = torch.exp(-2j * torch.pi * (dx * fx[:, None] + dy * fy[None, :]))
    return kspace * phase[..., None], target.roll((dx, dy), dims=(-3, -2)), readout
