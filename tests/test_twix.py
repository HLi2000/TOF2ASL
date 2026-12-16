import importlib.util
import struct
import tempfile
import unittest
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from tof2asl.config import Architecture, Config, Scan
from tof2asl.data import read_acquisition
from tof2asl.evaluate import evaluate, sampling_mask
from tof2asl.model import VarNet
from tof2asl.train import save_checkpoint
from tof2asl.twix import import_twix


MATRIX = (16, 16, 8)
AFFINE = np.array([[0, 0.8, 0, 10], [0.8, 0, 0, 20], [0, 0, -0.8, 30], [0, 0, 0, 1]])


def make_twix(file, *, slabs=1, full=False, mismatch=False, columns=32, duplicate=False):
    """Write a small Siemens VD fixture with real MDHs and two coil payloads."""
    _, ny, nz = MATRIX
    offset = 10240
    lines = [(4, 2, 0), (4, 2, 1), (5, 2, 0), (6, 3, 0)]
    if full:
        lines = [(line, partition, 0) for line in range(ny) for partition in range(nz)]
    if duplicate:
        lines.append((4, 2, 0))
    center_lin, center_par = (ny // 2, nz // 2) if full else (6, 3)
    coils = 2
    dma_length = 192 + coils * (32 + 8 * columns)
    measurement = bytearray(struct.pack("<II", 8, 0))  # No protocol text buffers.
    for slab in range(slabs):
        for frame in (3, 1, 0, 2):  # Exercise sorting by Phs instead of file order.
            for ave in (1, 0):
                for index, (line, partition, segment) in enumerate(lines):
                    if mismatch and ave == 0 and line == 5:
                        continue
                    header = bytearray(192)
                    struct.pack_into("<I", header, 0, dma_length)
                    struct.pack_into("<HH", header, 48, columns, coils)
                    struct.pack_into("<14H", header, 52, line, ave, slab, partition, 0, frame, 0, 0, segment, 0, 0, 0, 0, 0)
                    struct.pack_into("<H", header, 84, columns // 2)
                    struct.pack_into("<HH", header, 96, center_lin, center_par)
                    measurement += header
                    for coil in range(coils):
                        value = 1 + ave + frame + 10 * slab + coil + 3 * segment
                        if duplicate and index == len(lines) - 1:
                            value += 12
                        if (line, partition) == (6, 3):
                            value = 0  # An ADC readout whose values all happen to be zero.
                        measurement += bytes(32)
                        measurement += np.full(columns, value * (1 + 1j), dtype="<c8").tobytes()
    end = bytearray(192)
    end[40] = 1  # MDH_ACQEND
    measurement += end
    raid = bytearray(offset)
    struct.pack_into("<IIIIQQ", raid, 0, 0, 1, 0, 0, offset, len(measurement))
    with file.open("wb") as stream:
        stream.write(raid)
        stream.write(measurement)


@unittest.skipUnless(importlib.util.find_spec("mapvbvd"), "requires the twix extra")
class TwixImportTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def convert(self, files, *, name="scan", mode="prospective", **options):
        bundle = self.root / f"{name}.npz"
        import_twix(files, bundle, MATRIX, mode=mode, control_ave=1, label_ave=0, **options)
        return Scan(name, name, bundle, mode)

    def test_mask_order_and_geometry_through_evaluation(self):
        raw = self.root / "scan.dat"
        make_twix(raw)
        geometry = self.root / "geometry.nii.gz"
        nib.save(nib.Nifti1Image(np.zeros(MATRIX, dtype=np.float32), AFFINE), geometry)
        aligned = self.convert([raw], name="aligned", geometry=geometry)
        identity = self.convert([raw], name="identity")
        scan = read_acquisition(aligned)
        self.assertIsNone(scan.target)
        self.assertEqual(scan.control.shape, (1, 4, 2, *MATRIX))
        np.testing.assert_allclose(scan.affine, AFFINE)
        self.assertTrue(scan.mask[0, :, 8, 4].all())
        self.assertFalse(scan.mask[0, :, 9, 4].any())
        np.testing.assert_array_equal(scan.control[0, :, :, :, 8, 4], 0)
        # Coincident ADC locations in distinct segments are summed as in pics.py.
        np.testing.assert_allclose(scan.control[0, :, 0, :, 6, 3],
                                   np.broadcast_to((7 + 2 * np.arange(4))[:, None] * (1 + 1j), (4, 16)))
        np.testing.assert_allclose(scan.label[0, :, 0, 0, 6, 3], (5 + 2 * np.arange(4)) * (1 + 1j))

        architecture = Architecture(cascades=1, pools=2, channels=2, sensitivity_channels=2)
        config = Config(output=self.root / "eval", device="cpu", virtual_coils=2, calibration=(4, 4),
                        evaluation=(aligned, identity), architecture=architecture)
        save_checkpoint(VarNet(architecture, config.calibration, temporal=True), config, "finetune", 1)
        evaluate(config, legacy_export=True)
        for source, affine in ((aligned, AFFINE), (identity, np.eye(4))):
            directory = config.output / "volumes" / "finetune" / source.id
            for name in ("recon", "rss"):
                output = nib.load(directory / f"{name}.nii.gz")
                np.testing.assert_allclose(output.affine, affine)
                self.assertEqual(output.shape, (*MATRIX, 4))
                voxels = output.get_fdata()
                self.assertTrue(np.isfinite(voxels).all())
                stack = nib.load(directory / f"{name}_stack.nii.gz")
                np.testing.assert_array_equal(stack.affine, np.eye(4))
                expected = voxels.transpose(1, 0, 3, 2).reshape(MATRIX[1], MATRIX[0], 4 * MATRIX[2])
                np.testing.assert_array_equal(stack.get_fdata(), expected)
                projection = nib.load(directory / f"{name}_mip5.nii.gz")
                np.testing.assert_array_equal(projection.affine, np.eye(4))
                frames = voxels.max(axis=2).swapaxes(0, 1)
                expected = np.concatenate((frames.max(axis=-1, keepdims=True), frames), axis=-1)
                np.testing.assert_array_equal(projection.get_fdata(), expected)

    def test_multislab_and_existing_target(self):
        raw = self.root / "multi.dat"
        make_twix(raw, slabs=2)
        target = self.root / "target.nii.gz"
        volume = np.arange(16 * 16 * 12 * 4, dtype=np.float32).reshape(16, 16, 12, 4)
        nib.save(nib.Nifti1Image(volume, AFFINE), target)
        scan = read_acquisition(self.convert([raw], slab_starts=[0, 4], target=target), require_target=True)
        self.assertEqual(scan.slab_starts, (0, 4))
        self.assertEqual(scan.control.shape, (2, 4, 2, *MATRIX))
        np.testing.assert_allclose(scan.affine, AFFINE)
        np.testing.assert_array_equal(scan.target[1], np.moveaxis(volume[:, :, 4:12], -1, 0))
        np.testing.assert_allclose(scan.control[1, :, 0, 0, 6, 3], (27 + 2 * np.arange(4)) * (1 + 1j))
        second = self.root / "second.dat"
        first = self.root / "first.dat"
        make_twix(first)
        make_twix(second)
        split = read_acquisition(self.convert([first, second], name="split", slab_starts=[0, 4]))
        self.assertEqual(split.slab_starts, (0, 4))
        np.testing.assert_array_equal(split.control[0], split.control[1])

    def test_retrospective_checks_and_partial_readout(self):
        mismatch = self.root / "mismatch.dat"
        make_twix(mismatch, mismatch=True)
        with self.assertRaisesRegex(ValueError, "different acquired sampling patterns"):
            self.convert([mismatch])
        partial = self.root / "partial.dat"
        make_twix(partial, columns=24)
        with self.assertRaisesRegex(ValueError, "requires fully sampled phase encoding"):
            self.convert([partial], mode="retrospective")
        scan = read_acquisition(self.convert([partial]))
        self.assertEqual(scan.mask.shape, (1, 4, *MATRIX))
        self.assertFalse(scan.mask[0, :, :4, 6, 3].any())
        self.assertTrue(scan.mask[0, :, 4:, 6, 3].all())
        np.testing.assert_array_equal(scan.control[0, :, :, :4], 0)

        full = self.root / "full.dat"
        make_twix(full, full=True)
        complete = read_acquisition(self.convert([full], mode="retrospective"))
        self.assertTrue(complete.mask.all())

        partial_full = self.root / "partial-full.dat"
        make_twix(partial_full, full=True, columns=24)
        retro = self.convert([partial_full], mode="retrospective")
        acquisition = read_acquisition(retro)
        replay = np.ones((1, 4, 16, 8), dtype=bool)
        replay[:, :, 0] = False
        mask = sampling_mask(Config(output=self.root), retro, acquisition, 0, replay)
        self.assertFalse(mask[:, :, :4].any())
        self.assertFalse(mask[..., 0, :].any())
        self.assertTrue(mask[:, :, 4:, 1:, :].all())

    def test_raid_measurement_selection(self):
        first, last, raid_file = (self.root / name for name in ("first.dat", "last.dat", "raid.dat"))
        make_twix(first)
        make_twix(last, columns=24)
        size = 10240
        payloads = [file.read_bytes()[size:] for file in (first, last)]
        raid = bytearray(size)
        struct.pack_into("<II", raid, 0, 0, len(payloads))
        offset = size
        for index, raw in enumerate(payloads):
            struct.pack_into("<QQ", raid, 16 + 152 * index, offset, len(raw))
            offset += len(raw)
        raid_file.write_bytes(raid + b"".join(payloads))
        default = read_acquisition(self.convert([raid_file], name="last-measurement"))
        explicit = read_acquisition(self.convert([raid_file], name="first-measurement", measurement_index=0))
        self.assertEqual(default.mask.ndim, 5)
        self.assertEqual(explicit.mask.ndim, 4)

    def test_pics_grid_reproduces_array_centering(self):
        raw = self.root / "asymmetric.dat"
        make_twix(raw)
        scan = read_acquisition(self.convert([raw], grid="pics"))
        # pics.py centers a 7×4 encoded array in the 16×8 requested grid.
        self.assertTrue(scan.mask[0, :, 8, 4].all())
        self.assertFalse(scan.mask[0, :, 6, 3].any())
        np.testing.assert_allclose(scan.control[0, :, 0, 0, 8, 4], (7 + 2 * np.arange(4)) * (1 + 1j))

    def test_repeated_readout_uses_last_within_segment(self):
        raw = self.root / "repeat.dat"
        make_twix(raw, duplicate=True)
        scan = read_acquisition(self.convert([raw]))
        np.testing.assert_allclose(scan.control[0, :, 0, 0, 6, 3], (19 + 2 * np.arange(4)) * (1 + 1j))
        np.testing.assert_allclose(scan.label[0, :, 0, 0, 6, 3], (17 + 2 * np.arange(4)) * (1 + 1j))
