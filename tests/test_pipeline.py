import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import nibabel as nib
import numpy as np
import torch

from tof2asl.__main__ import main
from tof2asl.config import Scan, load_config
from tof2asl.data import read_acquisition
from tof2asl.simulate import Simulation, simulate
from tof2asl.train import read_checkpoint


MATRIX = (12, 8, 8)
AFFINE = np.diag([0.8, 1.0, -1.2, 1.0])


def phantom(offset=0):
    x, y, z = np.ogrid[:MATRIX[0], :MATRIX[1], :MATRIX[2]]
    vessel = np.exp(-((x - 3 - offset - z / 5) ** 2 + (y - 2) ** 2) / 2)
    return (vessel * (1 + z / 6)).astype(np.float32)


def phantom_acquisition(offset=0):
    target = np.array([0.3, 0.8, 1.2, 0.6], dtype=np.float32)[:, None, None, None] * phantom(offset)
    coils = np.array([0.8, 0.6j], dtype=np.complex64)[None, :, None, None, None]
    axes = (-3, -2, -1)

    def kspace(image):
        return np.fft.fftshift(
            np.fft.fftn(np.fft.ifftshift(coils * image[:, None], axes=axes), axes=axes, norm="ortho"),
            axes=axes,
        ).astype(np.complex64)

    return {
        "control": kspace(target + 0.1)[None],
        "label": kspace(np.full_like(target, 0.1))[None],
        "target": target[None],
        "affine": AFFINE,
    }


class SyntheticPipelineTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(torch.random.fork_rng(devices=[]))
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)

    def run_cli(self, *arguments):
        with patch.object(sys, "argv", ["tof2asl", *map(str, arguments)]):
            main()

    def test_pretrain_finetune_and_eval_from_generated_data(self):
        ixi = self.root / "ixi" / "nested"
        ixi.mkdir(parents=True)
        nib.save(nib.Nifti1Image(phantom(), AFFINE), ixi / "IXI001-demo-MRA.nii.gz")
        nib.save(nib.Nifti1Image(np.zeros((2, 2, 2, 2)), AFFINE), ixi / "IXI001-demo-T1.nii.gz")
        np.savez(self.root / "train-a.npz", **phantom_acquisition())
        np.savez(self.root / "train-b.npz", **phantom_acquisition(offset=1))

        held_out = phantom_acquisition(offset=2)
        mask = np.zeros((1, 4, *MATRIX[1:]), dtype=bool)
        mask[:, :, 3:5, 3:5] = True
        mask[0, np.arange(4), np.arange(4), 1] = True
        readout = np.ones((1, MATRIX[0]), dtype=bool)
        readout[:, :2] = False
        np.savez(self.root / "held-out.npz", **held_out, readout_mask=readout)
        np.save(self.root / "replay.npy", mask)
        settings = self.root / "run.toml"
        settings.write_text(
            '''
output = "outputs"
device = "cpu"
seed = 17
ixi_count = 1
virtual_coils = 2
calibration = [2, 2]
acceleration = 2

[architecture]
cascades = 1
pools = 1
channels = 2
sensitivity_channels = 2

[training]
pretrain_epochs = 1
pretrain_batch_size = 1
finetune_epochs = 1
amp = false

[inputs]
ixi_dir = "ixi"

[[inputs.finetune]]
id = "train-a"
subject = "a"
file = "train-a.npz"

[[inputs.finetune]]
id = "train-b"
subject = "b"
file = "train-b.npz"

[[inputs.eval]]
id = "held-out"
subject = "c"
file = "held-out.npz"
mode = "retrospective"
mask_file = "replay.npy"
''',
            encoding="utf-8",
        )
        config = load_config(settings)
        simulation = simulate(config, Simulation(slabs=1, slices=MATRIX[-1], in_plane=MATRIX[:2], coils=3))
        self.assertEqual(len(simulation), 1)
        with np.load(simulation[0], allow_pickle=False) as bundle:
            self.assertEqual(bundle["kspace"].shape, (2, *MATRIX))
            self.assertTrue(np.isfinite(bundle["kspace"]).all())
            self.assertGreater(np.abs(bundle["kspace"]).max(), 0)

        self.run_cli("pretrain", "--config", settings)
        checkpoints = config.output / "checkpoints"
        pretrained = read_checkpoint(checkpoints / "pretrain.pt")
        self.assertFalse(pretrained["temporal"])
        self.assertEqual(pretrained["epoch"], 1)
        for fold in ("pretrain_a.pt", "pretrain_b.pt"):
            self.assertTrue((checkpoints / fold).is_file())

        self.run_cli("finetune", "--config", settings)
        weights = checkpoints / "finetune.pt"
        finetuned = read_checkpoint(weights)
        self.assertTrue(finetuned["temporal"])
        self.assertEqual(finetuned["epoch"], 1)
        self.assertIn("cascades.0.regularizer.bottleneck_fusion.mix.weight", finetuned["weights"])
        shared = "cascades.0.regularizer.encoder.0.0.weight"
        self.assertFalse(torch.equal(pretrained["weights"][shared], finetuned["weights"][shared]))

        self.run_cli("eval", "--config", settings, "--weights", weights, "--legacy-export")
        outputs = config.output / "volumes" / "external" / "held-out"
        reconstruction = nib.load(outputs / "recon.nii.gz")
        self.assertEqual(reconstruction.shape, (*MATRIX, 4))
        np.testing.assert_allclose(reconstruction.affine, AFFINE)
        self.assertGreater(reconstruction.get_fdata().max(), 0)

        measured = (held_out["control"] - held_out["label"]) * mask[:, :, None, None]
        measured *= readout[:, None, None, :, None, None]
        axes = (-3, -2, -1)
        images = np.fft.fftshift(
            np.fft.ifftn(np.fft.ifftshift(measured, axes=axes), axes=axes, norm="ortho"),
            axes=axes,
        )
        expected = np.sqrt(np.sum(np.abs(images[0]) ** 2, axis=1)).transpose(1, 2, 3, 0)
        np.testing.assert_allclose(nib.load(outputs / "rss.nii.gz").get_fdata(), expected, atol=1e-7)
        np.testing.assert_array_equal(nib.load(outputs / "target.nii.gz").get_fdata(),
                                      held_out["target"][0].transpose(1, 2, 3, 0))

        stack = nib.load(outputs / "rss_stack.nii.gz")
        self.assertEqual(stack.shape, (MATRIX[1], MATRIX[0], 4 * MATRIX[2]))
        np.testing.assert_array_equal(stack.affine, np.eye(4))
        np.testing.assert_allclose(stack.get_fdata(), np.concatenate(
            [expected[..., frame].swapaxes(0, 1) for frame in range(4)], axis=-1,
        ), atol=1e-7)
        projection = nib.load(outputs / "rss_mip5.nii.gz")
        self.assertEqual(projection.shape, (MATRIX[1], MATRIX[0], 5))
        np.testing.assert_array_equal(projection.affine, np.eye(4))
        per_frame = expected.max(axis=2).swapaxes(0, 1)
        np.testing.assert_allclose(projection.get_fdata(),
                                   np.concatenate((per_frame.max(axis=-1, keepdims=True), per_frame), axis=-1),
                                   atol=1e-7)

    def test_prospective_bundle_requires_a_sampled_mask_for_every_frame(self):
        bundle = self.root / "acquisition.npz"
        scan = Scan("phantom", "test", bundle, "prospective")
        arrays = phantom_acquisition()
        np.savez(bundle, **arrays)
        with self.assertRaisesRegex(ValueError, "requires its acquired sampling mask"):
            read_acquisition(scan)

        mask = np.ones((1, 4, *MATRIX[1:]), dtype=bool)
        mask[0, 2] = False
        np.savez(bundle, **arrays, mask=mask)
        with self.assertRaisesRegex(ValueError, "acquired samples in every slab and frame"):
            read_acquisition(scan)
