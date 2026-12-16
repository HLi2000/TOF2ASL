from __future__ import annotations

import hashlib
import json
import re
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import binary_dilation, binary_erosion, binary_fill_holes, convolve1d
from skimage.filters import threshold_otsu
from skimage.segmentation import find_boundaries

from .config import Config
from .data import coil_basis, compress, fft, seed_for, write_npz


@dataclass(frozen=True)
class Simulation:
    slabs: int = 5
    slices: int = 24
    overlap: float = 0.2
    in_plane: tuple[int, int] = (256, 256)
    coils: int = 32


def _scale01(image: np.ndarray) -> np.ndarray:
    return (image - image.min()) / max(float(np.ptp(image)), np.finfo(np.float32).eps)


def _pseudo_asl(slabs: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    kernel = np.array([-1, 0.5, 1, 0.5, -1], dtype=np.float32)
    response = np.maximum.reduce([convolve1d(slabs, kernel, axis=axis) for axis in (1, 2, 3)])
    magnitude = _scale01(response) ** 1.5
    floor = min(0.9, float(magnitude.mean() + 1.5 * magnitude.std()))
    magnitude = _scale01(magnitude.clip(floor, 0.9))
    magnitude += rng.normal(rng.uniform(0, 0.1), rng.uniform(0.001, 0.025), size=magnitude.shape).astype(np.float32)
    vessel = magnitude > magnitude.mean() + 3 * magnitude.std()
    return np.abs(magnitude), vessel


def _fourier_noise(image: np.ndarray, bands: list[tuple[float, float]], rng: np.random.Generator) -> np.ndarray:
    kspace = np.fft.fftshift(np.fft.fftn(image))
    grid = np.ogrid[tuple(slice(-(n // 2), n - n // 2) for n in image.shape)]
    distance = sum((axis / (n / 2)) ** 2 for axis, n in zip(grid, image.shape))
    real_amplitude = np.abs(kspace.real).max()
    imag_amplitude = np.abs(kspace.imag).max()
    for ratio, width in bands:
        real = rng.normal(scale=real_amplitude * ratio, size=image.shape)
        imag = rng.normal(scale=imag_amplitude * ratio, size=image.shape)
        kspace += (real + 1j * imag) * np.exp(-0.5 * distance / width ** 2)
    return np.fft.ifftn(np.fft.ifftshift(kspace))


def _phase(magnitude: np.ndarray, vessel: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    vessel_signal = _fourier_noise(magnitude, [
        (rng.uniform(1.0, 3.0), rng.uniform(0.01, 0.05)),
        (rng.uniform(0.0001, 0.001), 2.0),
    ], rng)
    background = _fourier_noise(magnitude, [(rng.uniform(0.1, 0.25), 2.0)], rng)
    return np.angle(np.where(vessel, vessel_signal, background)).astype(np.float32)


def _coil_maps(tof: np.ndarray, coils: int, rng: np.random.Generator) -> np.ndarray:
    head = tof > threshold_otsu(tof)
    for axis in (2, 0, 1, 2):
        sections = np.moveaxis(head, axis, 0)
        for index, section in enumerate(sections):
            sections[index] = binary_fill_holes(section)
    head = binary_dilation(binary_erosion(head), iterations=4)
    centers = np.argwhere(find_boundaries(head, mode="outer"))
    if centers.size == 0:
        centers = np.argwhere(find_boundaries(tof > threshold_otsu(tof), mode="outer"))
    if centers.size == 0:
        centers = np.argwhere(find_boundaries(np.pad(np.ones(tuple(n - 2 for n in tof.shape), bool), 1)))
    x, y, z = np.ogrid[:tof.shape[0], :tof.shape[1], :tof.shape[2]]
    width = tof.shape[0] / 4
    maps = []
    for _ in range(coils):
        cx, cy, cz = centers[rng.integers(len(centers))]
        sx, sy, sz = np.maximum(rng.normal(width, width / np.array([5.1, 5.2, 5.3])), 0.1)
        angle = rng.uniform(0, 2 * np.pi)
        rx = (x - cx) * np.cos(angle) - (y - cy) * np.sin(angle)
        ry = (x - cx) * np.sin(angle) + (y - cy) * np.cos(angle)
        envelope = np.exp(-0.5 * ((rx / sx) ** 2 + (ry / sy) ** 2 + ((z - cz) / sz) ** 2))
        coil = envelope * np.sqrt(2) * np.exp(1j * rng.uniform(-np.pi, np.pi))
        coil = _fourier_noise(coil, [(rng.uniform(0, 0.25), 0.0075), (rng.uniform(0, 0.0001), 1.0)], rng)
        maps.append((coil * rng.uniform(0.1, 1.0)).astype(np.complex64))
    maps = np.stack(maps)
    return maps / np.sqrt(np.sum(np.abs(maps) ** 2, axis=0)).clip(1e-8)


def slab_starts(depth: int, settings: Simulation) -> tuple[int, ...]:
    if depth < settings.slices or settings.slices < 3 or settings.slabs < 1:
        raise ValueError("TOF volume must contain at least one full slab.")
    stride = settings.slices - int(settings.slices * settings.overlap)
    starts = tuple(min(index * stride, depth - settings.slices) for index in range(settings.slabs))
    if stride < 1 or len(set(starts)) != len(starts):
        raise ValueError("TOF volume is too short for the requested number of overlapping slabs.")
    return starts


def simulate_volume(volume: np.ndarray, seed: int, settings: Simulation, virtual_coils: int):
    """Yield cached training arrays for one TOF volume, one slab at a time."""
    from torchio import RandomBiasField

    if volume.ndim != 3 or not np.isfinite(volume).all():
        raise ValueError("IXI inputs must be finite 3D TOF magnitude volumes.")
    starts = slab_starts(volume.shape[-1], settings)
    slabs = np.stack([np.abs(volume[..., start:start + settings.slices]) for start in starts])
    tensor = torch.from_numpy(slabs.astype(np.float32)).unsqueeze(1)
    tensor = F.interpolate(tensor, size=(*settings.in_plane, settings.slices), mode="nearest").squeeze(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed_for(seed, "bias"))
        biased = RandomBiasField(coefficients=0.3, order=3)(tensor).numpy()
    biased = _scale01(biased)
    magnitude, vessel = _pseudo_asl(biased, np.random.default_rng(seed_for(seed, "magnitude")))
    for index, tof in enumerate(biased):
        rng = np.random.default_rng(seed_for(seed, "coil", index))
        maps = _coil_maps(tof, settings.coils, rng)
        phase = _phase(magnitude[index], vessel[index], np.random.default_rng(seed_for(seed, "phase", index)))
        image = magnitude[index] * np.exp(1j * phase)
        kspace = fft(torch.from_numpy((maps * image).astype(np.complex64))[None])
        kspace = compress(kspace, coil_basis(kspace, virtual_coils))
        yield kspace[0].numpy(), magnitude[index]


def _ixi_files(config: Config) -> list[Path]:
    if config.ixi_manifest is not None:
        manifest = config.ixi_manifest
        entries = [manifest.parent / line.strip() for line in manifest.read_text().splitlines()
                   if line.strip() and not line.lstrip().startswith("#")]
        if len(entries) != config.ixi_count:
            raise ValueError("The exact IXI manifest must contain ixi_count entries.")
    elif config.ixi_dir is not None:
        if not config.ixi_dir.is_dir():
            raise ValueError("ixi_dir must be a directory containing extracted IXI NIfTIs.")
        entries = sorted(file for file in config.ixi_dir.rglob("*")
                         if file.is_file() and file.name.lower().endswith((".nii", ".nii.gz")))
        mra = [file for file in entries if file.name.lower().endswith(("-mra.nii", "-mra.nii.gz"))]
        if mra:
            entries = mra
        elif any(re.match(r"ixi\d+-", file.name, re.IGNORECASE) for file in entries):
            raise ValueError("No IXI files ending in -MRA.nii or -MRA.nii.gz were found. Use ixi_manifest for renamed files.")
        if len(entries) < config.ixi_count:
            raise ValueError(f"Found {len(entries)} candidate IXI MRA volumes, fewer than ixi_count={config.ixi_count}.")
        rng = np.random.default_rng(seed_for(config.seed, "ixi-selection"))
        entries = [entries[index] for index in rng.permutation(len(entries))[:config.ixi_count]]
    else:
        raise ValueError("Supply ixi_dir or ixi_manifest to simulate IXI data.")
    if len({entry.resolve() for entry in entries}) != len(entries):
        raise ValueError("IXI inputs must be unique.")
    return entries


def _source_signature(files: list[Path]) -> str:
    entries = []
    for file in files:
        stat = file.stat()
        entries.append((str(file.resolve()), stat.st_size, stat.st_mtime_ns))
    return hashlib.sha256(json.dumps(entries).encode()).hexdigest()


def simulate(config: Config, settings: Simulation = Simulation()) -> list[Path]:
    root = config.output / "simulation"
    root.mkdir(exist_ok=True, parents=True)
    records = []
    files = _ixi_files(config)
    source_signature = _source_signature(files)
    for file in files:
        with file.open("rb") as stream:
            content = hashlib.file_digest(stream, "sha256").hexdigest()
        options = dict(settings=asdict(settings), seed=config.seed, coils=config.virtual_coils, version=1)
        identifier = hashlib.sha256(json.dumps([content, options], sort_keys=True).encode()).hexdigest()
        samples = [root / f"{identifier}-{index + 1}.npz" for index in range(settings.slabs)]
        if not all(sample.is_file() for sample in samples):
            volume = nib.load(file).get_fdata(dtype=np.float32).swapaxes(0, 1)
            seed = seed_for(config.seed, "simulation", content)
            for sample, (kspace, target) in zip(samples, simulate_volume(volume, seed, settings, config.virtual_coils)):
                if not sample.is_file():
                    write_npz(sample, kspace=kspace, target=target)
        records.extend(samples)
    if _source_signature(files) != source_signature:
        raise ValueError("IXI volumes changed while simulation was running. Run simulate again.")
    with tempfile.NamedTemporaryFile(mode="w", dir=root, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump({"settings": asdict(settings), "seed": config.seed, "virtual_coils": config.virtual_coils,
                       "source_signature": source_signature,
                       "samples": [file.name for file in records]}, stream, indent=2)
            stream.close()
            temporary.replace(root / "index.json")
        finally:
            temporary.unlink(missing_ok=True)
    print(f"Simulation ready: {len(records)} slabs")
    return records


def cached_slabs(config: Config) -> list[Path]:
    root = config.output / "simulation"
    with (root / "index.json").open() as stream:
        index = json.load(stream)
    if index["seed"] != config.seed or index["virtual_coils"] != config.virtual_coils:
        raise ValueError("Simulation cache settings changed. Run simulate again.")
    if config.ixi_dir is not None or config.ixi_manifest is not None:
        if index.get("source_signature") != _source_signature(_ixi_files(config)):
            raise ValueError("The selected IXI inputs differ from the simulation cache. Run simulate again.")
    records = [root / entry for entry in index["samples"]]
    if len(records) != config.ixi_count * index["settings"]["slabs"] or not all(file.is_file() for file in records):
        raise ValueError("Simulation cache is incomplete. Run simulate again.")
    return records
