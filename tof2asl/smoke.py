from __future__ import annotations

import tempfile
from dataclasses import replace
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from .baselines import pogm_llr
from .config import Architecture, Config, Scan, Training
from .data import augment, broadcast_mask, fft, ifft, poisson_mask, write_npz
from .evaluate import blend_slabs, evaluate
from .model import VarNet, transfer_spatial_weights
from .simulate import Simulation, cached_slabs, simulate, simulate_volume
from .train import checkpoint_file, finetune, load_checkpoint, pretrain, set_seed


def _phantom() -> np.ndarray:
    x, y, z = np.ogrid[:16, :16, :8]
    background = 0.2 * np.exp(-((x - 8) ** 2 + (y - 8) ** 2 + (z - 4) ** 2) / 35)
    vessel = np.exp(-((x - 5 - z / 3) ** 2 + (y - 7) ** 2) / 2) * (1 + z / 6)
    return (background + vessel).astype(np.float32)


def _case(file: Path, image: np.ndarray, scale: float, starts: tuple[int, ...],
          mask: torch.Tensor | None = None, include_target: bool = True):
    target = torch.from_numpy(image)[None, None] * torch.tensor([0.3, 0.8, 1.2, 0.7])[None, :, None, None, None]
    target = torch.cat([target * scale * (1 + 0.2 * index) for index in range(len(starts))])
    x = torch.linspace(-1, 1, 16)[:, None, None]
    maps = torch.stack((torch.ones_like(x) * (0.6 + 0.8j), (0.8 + 0.6j) * (1 + x / 3))) / 1.5
    maps = maps.expand(2, 16, 16, 8).contiguous()
    signal = fft(target[:, :, None] * maps)
    control = fft((target[:, :, None] + 0.5) * maps)
    label = control - signal
    arrays = dict(control=control.numpy(), label=label.numpy(), slab_starts=np.asarray(starts),
                  affine=np.diag([0.8, 0.8, -0.8, 1]))
    if include_target:
        arrays["target"] = target.numpy()
    if mask is not None:
        if mask.shape != (4, 16, 8):
            raise ValueError("Unexpected phantom mask shape.")
        arrays["mask"] = mask.expand(len(starts), -1, -1, -1).numpy()
        measured = mask[:, None, None]
        # Intentionally leave values outside the acquired mask to check they
        # cannot affect the exported reconstruction.
        arrays["control"] = torch.where(measured, control, 100 + 100j).numpy()
        arrays["label"] = torch.where(measured, label, 100 - 100j).numpy()
        signal = torch.where(measured, signal, 0)
    write_npz(file, **arrays)
    return target, signal, maps


def smoke(baselines: tuple[str, ...] = ()) -> None:
    torch.set_num_threads(min(torch.get_num_threads(), 2))
    set_seed(2024)
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        image = _phantom()
        ixi = root / "ixi"
        (ixi / "mra").mkdir(parents=True)
        nib.save(nib.Nifti1Image(image, np.eye(4)), ixi / "mra" / "IXI001-test-MRA.nii.gz")
        nib.save(nib.Nifti1Image(np.zeros((4, 4, 4, 2)), np.eye(4)), ixi / "IXI001-test-T1.nii.gz")
        settings = Simulation(slabs=1, slices=8, in_plane=(16, 16), coils=3)
        a = next(simulate_volume(image, 27, settings, virtual_coils=2))
        b = next(simulate_volume(image, 27, settings, virtual_coils=2))
        assert all(np.array_equal(left, right) for left, right in zip(a, b))

        masks = torch.stack([poisson_mask((16, 8), 4, (4, 4), seed) for seed in range(4)])
        assert masks[:, 6:10, 2:6].all() and torch.equal(masks[0], poisson_mask((16, 8), 4, (4, 4), 0))
        assert not torch.equal(masks[0], masks[1])

        _case(root / "fine_a.npz", image, 0.9, (0,))
        _case(root / "fine_b.npz", image, 1.1, (0,))
        expected_target, _, _ = _case(root / "retro.npz", image, 1.0, (0,))
        _, expected_kspace, maps = _case(root / "pro.npz", image, 1.1, (0, 4), masks, include_target=False)
        config = Config(
            output=root / "output", ixi_dir=ixi, ixi_count=1, device="cpu",
            acceleration=4, virtual_coils=2, calibration=(4, 4),
            finetune=(Scan("fine-a", "a", root / "fine_a.npz"), Scan("fine-b", "b", root / "fine_b.npz")),
            evaluation=(Scan("retro", "c", root / "retro.npz"), Scan("pro", "d", root / "pro.npz", "prospective")),
            architecture=Architecture(cascades=1, pools=2, channels=2, sensitivity_channels=2),
            training=Training(pretrain_epochs=1, pretrain_batch_size=1, finetune_epochs=1, amp=False),
        )
        outputs = simulate(config, settings)
        stamp = outputs[0].stat().st_mtime_ns
        assert simulate(config, settings) == outputs and outputs[0].stat().st_mtime_ns == stamp
        assert cached_slabs(config) == outputs
        other_ixi = root / "other-ixi"
        other_ixi.mkdir()
        nib.save(nib.Nifti1Image(image * 2, np.eye(4)), other_ixi / "other.nii.gz")
        try:
            cached_slabs(replace(config, ixi_dir=other_ixi))
        except ValueError as error:
            assert "selected IXI" in str(error)
        else:
            raise AssertionError("A different IXI cohort reused the previous simulation cache.")
        pretrain(config)
        state = load_checkpoint(config, "pretrain")
        temporal = VarNet(config.architecture, config.calibration, temporal=True)
        initial_fusion = {key: value.clone() for key, value in temporal.state_dict().items() if "_fusion." in key}
        transfer_spatial_weights(temporal, state["weights"])
        assert all(torch.equal(value, temporal.state_dict()[key]) for key, value in state["weights"].items())
        assert all(torch.equal(value, temporal.state_dict()[key]) for key, value in initial_fusion.items())
        finetune(config)
        evaluate(config, baselines)

        def read(case: str, kind: str):
            return nib.load(config.output / "volumes" / "finetune" / case / f"{kind}.nii.gz")

        output = read("retro", "target").get_fdata(dtype=np.float32)
        np.testing.assert_array_equal(output, expected_target[0].movedim(0, -1).numpy())
        for case, depth in (("retro", 8), ("pro", 12)):
            for method in ("recon", "rss", *baselines):
                volume = read(case, method)
                assert volume.shape == (16, 16, depth, 4)
                values = volume.get_fdata()
                assert np.isfinite(values).all() and np.any(values > 0)
                np.testing.assert_allclose(volume.affine, np.diag([0.8, 0.8, -0.8, 1]))
        assert not (config.output / "volumes" / "finetune" / "pro" / "target.nii.gz").exists()
        expected_rss = blend_slabs([torch.linalg.vector_norm(ifft(slab), dim=1) for slab in expected_kspace], (0, 4))
        np.testing.assert_allclose(read("pro", "rss").get_fdata(), expected_rss.movedim(0, -1).numpy(), atol=2e-6)

        full_target = expected_target[0]
        full_k = fft(full_target[:, None].to(torch.complex64))
        aug_k, aug_target, _ = augment(full_k, full_target, 19)
        torch.testing.assert_close(ifft(aug_k)[:, 0].real, aug_target, atol=2e-6, rtol=1e-6)
        llr = pogm_llr(expected_kspace[0], maps, broadcast_mask(masks), torch.initial_seed(), iterations=2)
        assert llr.shape == (4, 16, 16, 8) and torch.isfinite(llr).all()
        evaluate(replace(config, evaluation=config.evaluation[:1]), checkpoint="pretrain")
        assert (config.output / "volumes" / "pretrain" / "retro" / "recon.nii.gz").is_file()
        inference = Config(output=root / "inference", device="cpu", evaluation=config.evaluation[1:])
        evaluate(inference, weights=checkpoint_file(config, "finetune"))
        external = nib.load(inference.output / "volumes" / "external" / "pro" / "recon.nii.gz")
        np.testing.assert_array_equal(external.get_fdata(), read("pro", "recon").get_fdata())
    print("Smoke passed: simulation, pretraining, fine-tuning, retrospective and prospective volume export.")
