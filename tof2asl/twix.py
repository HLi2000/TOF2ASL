from __future__ import annotations

import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np

from .data import validate_affine, validate_slab_starts


@dataclass(frozen=True)
class Readouts:
    indices: np.ndarray
    y: np.ndarray
    z: np.ndarray


@dataclass(frozen=True)
class TwixSlab:
    image: Any
    columns: int
    coils: int
    source_x: slice
    destination_x: slice
    phase_mask: np.ndarray
    # Indexed by control/label, then frame.
    readouts: tuple[tuple[Readouts, ...], ...]


def _read_measurement(file: Path, index: int | None) -> dict:
    try:
        import mapvbvd
    except ImportError as error:
        raise ValueError("Twix import requires pyMapVBVD. Install the standalone package's twix extra.") from error

    result = mapvbvd.mapVBVD(str(file), quiet=True)
    measurements = result if isinstance(result, list) else [result]
    if index is not None:
        if not 0 <= index < len(measurements):
            raise ValueError("Twix measurement index is out of range.")
        measurements = [measurements[index]]
    for measurement in reversed(measurements):
        image = measurement.get("image")
        if image is not None and image.NAcq:
            return measurement
    raise ValueError("The selected Twix measurement contains no imaging acquisitions.")


def _grid_offset(observed: int, output: int) -> int:
    return (output - observed) // 2 if output >= observed else -((observed - output) // 2)


def _readout_slices(observed: int, nominal: int, output: int, grid: str) -> tuple[slice, slice]:
    # Match pics.py's leading zero-fill for asymmetric readouts, including
    # its correction for an interpolated ImageColumns header.
    if observed * 2 < nominal:
        nominal //= 2
    if observed < 1 or observed > nominal:
        raise ValueError("Twix readout length is inconsistent with ImageColumns after removing oversampling.")
    offset = nominal - observed + (_grid_offset(nominal, output) if grid == "pics" else output // 2 - nominal // 2)
    start = max(0, offset)
    end = min(output, offset + observed)
    if start >= end:
        raise ValueError("No acquired readout samples overlap the requested output matrix.")
    return slice(start - offset, end - offset), slice(start, end)


def _center(counters: np.ndarray, axis: str) -> int:
    values = np.unique(counters)
    if values.size != 1:
        raise ValueError(f"Twix {axis} k-space center varies within a slab.")
    return int(values[0])


def _measurement_slabs(measurement: dict, matrix: tuple[int, int, int],
                       control_ave: int, label_ave: int, grid: str) -> list[TwixSlab]:
    image = measurement["image"]
    image.flagRemoveOS = True
    image.flagSkipToFirstLine = False
    image.flagDoAverage = False
    image.flagIgnoreSeg = False
    image.squeeze = False
    dimensions = list(image.dataDims)
    spatial = ["Col", "Cha", "Lin", "Par"]
    if dimensions[:4] != spatial or not {"Sli", "Ave", "Phs", "Seg"}.issubset(dimensions):
        raise ValueError("This Twix reader does not expose the expected Cartesian ASL dimensions.")
    counters = {axis: np.asarray(getattr(image, axis), dtype=np.int64) for axis in dimensions if axis not in {"Col", "Cha"}}
    selected = np.isin(counters["Ave"], (control_ave, label_ave))
    if not selected.any():
        raise ValueError("Neither requested control nor label Ave counter is present in the Twix measurement.")
    columns, coils = map(int, image.dataSize[:2])
    nx, ny, nz = matrix
    config = measurement.get("hdr", {}).get("Config", {})
    nominal = int(config.get("ImageColumns", max(nx, columns)))
    source_x, destination_x = _readout_slices(columns, nominal, nx, grid)
    extra_axes = set(dimensions) - {*spatial, "Sli", "Ave", "Phs", "Seg"}
    center_lin = np.asarray(image.centerLin)
    center_par = np.asarray(image.centerPar)
    slabs = []
    for slab in np.unique(counters["Sli"][selected]):
        in_slab = selected & (counters["Sli"] == slab)
        phases = np.unique(counters["Phs"][in_slab])
        if phases.size != 4:
            raise ValueError(f"Twix slab {slab} has {phases.size} Phs values. Expected four dynamic frames.")
        for axis in sorted(extra_axes):
            values = np.unique(counters[axis][in_slab])
            if values.size != 1:
                raise ValueError(f"Twix slab {slab} contains multiple {axis} values. Expected one {axis} per slab.")
        if grid == "pics":
            dy, dz = (_grid_offset(int(size), target) for size, target in zip(image.dataSize[2:4], (ny, nz)))
        else:
            dy = ny // 2 - _center(center_lin[in_slab], "line")
            dz = nz // 2 - _center(center_par[in_slab], "partition")
        lin, par = counters["Lin"], counters["Par"]
        y, z = lin + dy, par + dz
        inside = (0 <= y) & (y < ny) & (0 <= z) & (z < nz)
        masks = np.zeros((2, 4, ny, nz), dtype=bool)
        states = []
        for state, average in enumerate((control_ave, label_ave)):
            frames = []
            for time, phase in enumerate(phases):
                records = in_slab & inside & (counters["Ave"] == average) & (counters["Phs"] == phase)
                if not records.any():
                    raise ValueError(f"Twix slab {slab}, Phs {phase}, Ave {average} has no samples in the requested matrix.")
                indices = np.flatnonzero(records)
                positions = (counters["Seg"][indices] * ny + y[indices]) * nz + z[indices]
                # mapVBVD's sorted page table replaces an earlier ADC at the
                # same phase-encoding position within a segment with the last.
                _, from_end = np.unique(positions[::-1], return_index=True)
                indices = indices[np.sort(indices.size - 1 - from_end)]
                masks[state, time, y[indices], z[indices]] = True
                frames.append(Readouts(indices, y[indices], z[indices]))
            states.append(tuple(frames))
        if not np.array_equal(masks[0], masks[1]):
            raise ValueError(f"Twix slab {slab} has different acquired sampling patterns for control and label.")
        slabs.append(TwixSlab(image, columns, coils, source_x, destination_x, masks[0], tuple(states)))
    return slabs


def _load_nifti(file: Path) -> nib.Nifti1Image | nib.Nifti2Image:
    try:
        image = nib.load(file)
    except nib.filebasedimages.ImageFileError as error:
        raise ValueError("Twix geometry and target inputs must be NIfTI images.") from error
    if not isinstance(image, (nib.Nifti1Image, nib.Nifti2Image)):
        raise ValueError("Twix geometry and target inputs must be NIfTI images.")
    return image


def _volume_metadata(geometry: Path | None, target: Path | None, matrix: tuple[int, int, int],
                     starts: np.ndarray) -> dict[str, np.ndarray]:
    nx, ny, nz = matrix
    assembled = nx, ny, int(starts[-1]) + nz
    arrays = {}
    image = _load_nifti(geometry) if geometry is not None else None
    reference = _load_nifti(target) if target is not None else None
    source = image if image is not None else reference
    if source is None:
        print("Using an identity affine. The output geometry is in voxel coordinates.")
        affine = np.eye(4)
    else:
        if source.shape[:3] != assembled:
            raise ValueError(f"The geometry NIfTI must match the assembled grid {assembled}.")
        affine = source.affine
        validate_affine(affine, "The geometry NIfTI")
    if reference is not None:
        if reference.shape != (*assembled, 4) or not np.allclose(reference.affine, affine, rtol=0, atol=1e-4):
            raise ValueError("The target must be an aligned NIfTI with shape [X, Y, assembled Z, 4] and the output affine.")
        volume = np.abs(np.asanyarray(reference.dataobj)).astype(np.float32, copy=False)
        if not np.isfinite(volume).all():
            raise ValueError("The target NIfTI must contain finite voxel values.")
        arrays["target"] = np.stack([np.moveaxis(volume[:, :, start:start + nz], -1, 0) for start in starts])
    return {**arrays, "affine": affine, "slab_starts": starts}


def _write_kspace(slab: TwixSlab, state: int, destination: np.ndarray) -> None:
    # Decode only acquired ADCs. pyMapVBVD's sorted reader initializes its
    # missing-line lookup by casting NaN to int, which can map holes to the
    # first ADC on ARM. This uses the same decoder as its unsorted reader.
    image = slab.image
    selection = [np.arange(slab.columns), np.arange(slab.coils)]
    for time, frame in enumerate(slab.readouts[state]):
        destination[time].fill(0)
        shape = (slab.columns, slab.coils, frame.indices.size)
        data = image.readData(image.memPos[frame.indices], cIxToTarg=np.arange(frame.indices.size),
                              cIxToRaw=frame.indices, selRange=selection, selRangeSz=shape, outSize=shape)
        if getattr(image, "isBrokenFile", False) or not np.isfinite(data).all():
            raise ValueError("The selected Twix data contain an incomplete or invalid readout.")
        grid = destination[time].transpose(2, 3, 0, 1)[..., slab.destination_x]
        # Preserve the legacy sum when distinct segments contain the same line.
        np.add.at(grid, (frame.y, frame.z), data[slab.source_x].transpose(2, 1, 0))


def import_twix(files: list[Path], output: Path, matrix: tuple[int, int, int], *, mode: str,
                control_ave: int, label_ave: int, measurement_index: int | None = None,
                slab_starts: list[int] | None = None, geometry: Path | None = None, target: Path | None = None,
                grid: str = "mdh") -> None:
    if not files or any(file.suffix.lower() != ".dat" for file in files):
        raise ValueError("Provide one or more Siemens Twix .dat files.")
    if len({file.resolve() for file in files}) != len(files):
        raise ValueError("Each Twix file must occur only once in the ordered input list.")
    if output.suffix.lower() != ".npz" or len(matrix) != 3 or min(matrix) < 1:
        raise ValueError("Provide an .npz output and a positive X Y Z slab matrix.")
    if control_ave == label_ave or min(control_ave, label_ave) < 0:
        raise ValueError("Control and label must use distinct, nonnegative Twix Ave counters.")
    if mode not in {"prospective", "retrospective"}:
        raise ValueError("Twix import mode must be prospective or retrospective.")
    if grid not in {"mdh", "pics"}:
        raise ValueError("Twix grid must be mdh or pics.")

    slabs = []
    for file in files:
        measurement = _read_measurement(file, measurement_index)
        imported = _measurement_slabs(measurement, matrix, control_ave, label_ave, grid)
        if len(files) > 1 and len(imported) != 1:
            raise ValueError("An ordered list of Twix files requires one slab per file.")
        slabs.extend(imported)
    nx, _, nz = matrix
    coils = slabs[0].coils
    if any(slab.coils != coils for slab in slabs):
        raise ValueError("All Twix slabs must contain the same coil count.")
    starts = np.asarray([0] if slab_starts is None else slab_starts)
    validate_slab_starts(starts, len(slabs), nz, "The Twix import")
    masks = np.stack([slab.phase_mask for slab in slabs])
    if mode == "retrospective" and not masks.all():
        raise ValueError("Retrospective Twix import requires fully sampled phase encoding in all four frames.")
    metadata = _volume_metadata(geometry, target, matrix, starts)
    if any(slab.destination_x != slice(0, nx) for slab in slabs):
        readout = np.zeros((len(slabs), nx), dtype=bool)
        for index, slab in enumerate(slabs):
            readout[index, slab.destination_x] = True
        if mode == "prospective":
            masks = masks[:, :, None] & readout[:, None, :, None, None]
        else:
            metadata["readout_mask"] = readout

    output.parent.mkdir(parents=True, exist_ok=True)
    # Stage one acquisition state at a time so the full raw arrays are only
    # duplicated in temporary storage one state at a time.
    shape = (len(slabs), 4, coils, *matrix)
    with tempfile.TemporaryDirectory(dir=output.parent) as folder:
        temporary = Path(folder) / "bundle.npz"
        with zipfile.ZipFile(temporary, "w") as bundle:
            for state, name in enumerate(("control", "label")):
                scratch = Path(folder) / f"{name}.npy"
                array = np.lib.format.open_memmap(scratch, mode="w+", dtype=np.complex64, shape=shape)
                for index, slab in enumerate(slabs):
                    _write_kspace(slab, state, array[index])
                array.flush()
                del array
                bundle.write(scratch, arcname=scratch.name)
                scratch.unlink()
            for name, values in {**metadata, "mask": masks}.items():
                with bundle.open(f"{name}.npy", "w", force_zip64=True) as stream:
                    np.lib.format.write_array(stream, values, allow_pickle=False)
        temporary.replace(output)
    print(f"Imported {len(slabs)} slab(s) with four ASL frames each.")
