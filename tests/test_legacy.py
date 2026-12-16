import importlib.util
import tempfile
import unittest
from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F

from tof2asl.config import Architecture, load_config
from tof2asl.data import coil_basis, compress
from tof2asl.model import VarNet
from tof2asl.legacy import convert_legacy
from tof2asl.train import read_checkpoint, training_loss


def _add_legacy_unet(state, prefix, pools=1):
    def block(name, inputs, outputs):
        state[f"{prefix}.{name}.layers.0.weight"] = torch.randn(outputs, inputs, 3, 3, 3)
        state[f"{prefix}.{name}.layers.4.weight"] = torch.randn(outputs, outputs, 3, 3, 3)

    width = 2
    for level in range(pools):
        block(f"down_sample_layers.{level}", 2 if level == 0 else width // 2, width)
        width *= 2
    block("conv", width // 2, width)
    for level in range(pools):
        decoder = f"up_conv.{level}" if level < pools - 1 else f"up_conv.{level}.0"
        block(decoder, width, width // 2)
        state[f"{prefix}.up_transpose_conv.{level}.layers.0.weight"] = torch.randn(width, width // 2, 2, 2, 2)
        width //= 2
    state[f"{prefix}.up_conv.{pools - 1}.1.weight"] = torch.randn(2, 2, 1, 1, 1)
    state[f"{prefix}.up_conv.{pools - 1}.1.bias"] = torch.randn(2)


class OriginalCheckpointTests(unittest.TestCase):
    def test_missing_pooling_setting_keeps_older_standalone_layout(self):
        architecture = {"cascades": 1, "pools": 4, "channels": 2, "sensitivity_channels": 2}
        model = VarNet(Architecture(**architecture, depth_pools=2), (4, 4))
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "old.pt"
            torch.save(dict(version=1, weights=model.state_dict(), architecture=architecture, temporal=False,
                            calibration=(4, 4), virtual_coils=2), file)
            state = read_checkpoint(file)
        self.assertEqual(state["architecture"]["depth_pools"], 2)

    def test_zero_and_weak_signals_in_new_models(self):
        torch.manual_seed(29)
        model = VarNet(Architecture(1, 1, 2, 2), (4, 4)).eval()
        kspace = torch.randn(1, 2, 8, 8, 8, dtype=torch.complex64)
        mask = torch.ones(1, 1, 1, 8, 8, dtype=torch.bool)
        with torch.inference_mode():
            zero = model(torch.zeros_like(kspace), mask)
            full = model(kspace, mask)
            weak = model(kspace * 1e-9, mask)
        torch.testing.assert_close(zero, torch.zeros_like(zero), rtol=0, atol=0)
        torch.testing.assert_close(weak * 1e9, full, atol=2e-6, rtol=2e-5)
        target = torch.rand(1, 8, 8, 8)
        pred = (target + torch.rand_like(target) / 4) * 1e-9
        loss = training_loss(pred, target * 1e-9)
        self.assertGreater(loss.item(), 0.05)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(training_loss(zero, zero).item(), 0)

    @unittest.skipUnless(importlib.util.find_spec("dask"), "requires the legacy extra")
    def test_original_coil_compression_fits_each_frame(self):
        kspace = torch.zeros(4, 4, 2, 2, 2, dtype=torch.complex64)
        frames = torch.arange(4)
        kspace[frames, frames, 0, 0, 0] = torch.tensor([1, 2, 3, 4], dtype=kspace.dtype)
        basis = coil_basis(kspace, 1, legacy=True)
        self.assertEqual(basis.shape, (4, 1, 4))
        torch.testing.assert_close(basis.abs().squeeze(1), torch.eye(4))
        torch.testing.assert_close(compress(kspace, basis).abs(), kspace.abs().sum(dim=1, keepdim=True))

    def test_original_weights_preserve_weak_signal_scaling(self):
        torch.manual_seed(19)
        model = VarNet(Architecture(1, 1, 2, 2), (4, 4), legacy_math=True).eval()
        data = torch.randn(1, 2, 12, 12, 8, dtype=torch.complex64)
        mask = torch.ones(1, 1, 1, 12, 8, dtype=torch.bool)
        with torch.inference_mode():
            original = model(data, mask)
            weak = model(data * 1e-9, mask)
        torch.testing.assert_close(weak * 1e9, original, atol=2e-6, rtol=2e-5)

    def test_pooling_schedule_comes_from_the_checkpoint_kernels(self):
        weights = {"cascades.0.dc_weight": torch.ones(1)}
        _add_legacy_unet(weights, "sens_net.norm_unet.unet", pools=4)
        _add_legacy_unet(weights, "cascades.0.model.unet", pools=4)
        state = convert_legacy({"state_dict": weights, "hyper_parameters": {"is_axial": False}}, (12, 6), 8)
        architecture = Architecture(**state["architecture"])
        self.assertEqual(architecture.depth_pools, 4)
        model = VarNet(architecture, state["calibration"], legacy_math=True)
        model.load_state_dict(state["weights"])
        self.assertEqual(model.cascades[0].regularizer.strides, [(2, 2, 2)] * 4)

    def test_lightning_path_and_temporal_channel_order(self):
        weights = {"net.cascades.0.dc_weight": torch.ones(1)}
        _add_legacy_unet(weights, "net.sens_net.norm_unet.unet")
        _add_legacy_unet(weights, "net.cascades.0.model.unet")
        for layer, width in (("temporal_bottleneck", 4), ("temporal_decoders.0", 2)):
            for frame in range(3):
                prefix = f"net.cascades.0.model.unet.{layer}.convs.{frame}"
                weights[f"{prefix}.weight"] = torch.randn(width, width, 3)
                weights[f"{prefix}.bias"] = torch.randn(width)

        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            checkpoint = directory / "legacy.ckpt"
            config_file = directory / "inference.toml"
            config_file.write_text('weights = "legacy.ckpt"\n')
            torch.save({"state_dict": weights, "hyper_parameters": {"calib": [12, 6], "optimizer": partial(torch.optim.Adam)}}, checkpoint)
            config = load_config(config_file)
            self.assertEqual(config.weights, checkpoint.resolve())
            with self.assertRaisesRegex(ValueError, "--trust-checkpoint"):
                read_checkpoint(config.weights)
            state = read_checkpoint(config.weights, trust_checkpoint=True)

        model = VarNet(Architecture(**state["architecture"]), state["calibration"], temporal=True, legacy_math=True)
        model.load_state_dict(state["weights"])
        features = torch.randn(3, 2, 2, 3, 4)
        signal = features.permute(2, 3, 4, 1, 0).reshape(-1, 2, 3)
        actual = model.cascades[0].regularizer.decoder_fusion[0](features)
        expected = []
        for frame in range(3):
            prefix = f"net.cascades.0.model.unet.temporal_decoders.0.convs.{frame}"
            filtered = F.conv1d(signal, weights[f"{prefix}.weight"], weights[f"{prefix}.bias"])
            expected.append(filtered.reshape(2, 3, 4, 2).permute(3, 0, 1, 2))
        torch.testing.assert_close(actual, torch.stack(expected))
