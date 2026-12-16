from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from .config import Architecture
from .data import calibration_slices, fft, ifft


def conv_block(inputs: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv3d(inputs, outputs, 3, padding=1, bias=False),
        nn.InstanceNorm3d(outputs), nn.LeakyReLU(0.2, inplace=True),
        nn.Conv3d(outputs, outputs, 3, padding=1, bias=False),
        nn.InstanceNorm3d(outputs), nn.LeakyReLU(0.2, inplace=True),
    )


class TemporalFusion(nn.Module):
    """One length-three temporal convolution per output frame, shared across voxels."""

    def __init__(self, channels: int):
        super().__init__()
        # Packing time into channels makes the spatial 1×1×1 convolution
        # equivalent to three Conv1d(C, C, kernel_size=3) layers.
        self.mix = nn.Conv3d(3 * channels, 3 * channels, kernel_size=1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.shape[0] != 3:
            raise ValueError("Temporal fusion requires a three-frame window.")
        return self.mix(features.flatten(0, 1).unsqueeze(0)).reshape_as(features)


class UNet(nn.Module):
    def __init__(self, channels: int, pools: int, temporal: bool, legacy_math: bool, depth_pools: int):
        super().__init__()
        widths = [min(channels * 2 ** level, 512) for level in range(pools + 1)]
        self.strides = [(2, 2, 2) if level < depth_pools else (2, 2, 1) for level in range(pools)]
        self.encoder = nn.ModuleList(conv_block(inputs, outputs) for inputs, outputs in zip([2, *widths], widths[:-1]))
        self.bottleneck = conv_block(widths[-2], widths[-1])
        self.bottleneck_fusion = TemporalFusion(widths[-1]) if temporal else nn.Identity()
        self.upsample = nn.ModuleList()
        self.decoder = nn.ModuleList()
        self.decoder_fusion = nn.ModuleList()
        for inputs, outputs, stride in zip(widths[:0:-1], widths[-2::-1], reversed(self.strides)):
            self.upsample.append(nn.Sequential(
                nn.ConvTranspose3d(inputs, outputs, stride, stride=stride, bias=False),
                nn.InstanceNorm3d(outputs), nn.LeakyReLU(0.2, inplace=True),
            ))
            self.decoder.append(conv_block(2 * outputs, outputs))
            self.decoder_fusion.append(TemporalFusion(outputs) if temporal else nn.Identity())
        self.output = nn.Conv3d(channels, 2, 1)
        self.multiple = 16 if legacy_math else 2 ** pools
        self.std_correction = int(legacy_math)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        # image is complex [B, X, Y, Z]. Normalize real and imaginary channels independently.
        values = torch.view_as_real(image).movedim(-1, 1)
        mean = values.mean(dim=(-3, -2, -1), keepdim=True)
        scale = values.std(dim=(-3, -2, -1), keepdim=True, correction=self.std_correction)
        # Use the measured scale even for weak ASL signal. A constant channel
        # has no deviation to restore after undoing the normalization.
        values = (values - mean) / torch.where(scale > 0, scale, 1)
        shape = values.shape[-3:]
        extra = [(-size) % self.multiple for size in shape]
        left = [padding // 2 for padding in extra]
        pads = [part for total, start in zip(reversed(extra), reversed(left)) for part in (start, total - start)]
        features = F.pad(values, pads)
        skips = []
        for encoder, stride in zip(self.encoder, self.strides):
            features = encoder(features)
            skips.append(features)
            features = F.avg_pool3d(features, stride)
        features = self.bottleneck_fusion(self.bottleneck(features))
        for upsample, decoder, fusion, skip in zip(self.upsample, self.decoder, self.decoder_fusion, reversed(skips)):
            features = fusion(decoder(torch.cat((upsample(features), skip), dim=1)))
        x, y, z = (slice(start, start + size) for start, size in zip(left, shape))
        output = self.output(features).float()[..., x, y, z] * scale + mean
        return torch.view_as_complex(output.movedim(1, -1).contiguous())


class Cascade(nn.Module):
    def __init__(self, architecture: Architecture, temporal: bool, legacy_math: bool):
        super().__init__()
        self.regularizer = UNet(architecture.channels, architecture.pools, temporal, legacy_math, architecture.depth_pools)
        self.dc_weight = nn.Parameter(torch.ones(()))

    def forward(self, estimate: torch.Tensor, measured: torch.Tensor, mask: torch.Tensor, maps: torch.Tensor) -> torch.Tensor:
        coil_images = ifft(estimate)
        image = (coil_images * maps.conj()).sum(dim=1)
        correction = fft(self.regularizer(image)[:, None] * maps)
        residual = torch.where(mask, estimate - measured, 0)
        return estimate - self.dc_weight * residual - correction


class VarNet(nn.Module):
    def __init__(self, architecture: Architecture, calibration: tuple[int, int], temporal: bool = False,
                 legacy_math: bool = False):
        super().__init__()
        self.architecture = architecture
        self.calibration = calibration
        self.temporal = temporal
        self.legacy_math = legacy_math
        self.sensitivity = UNet(architecture.sensitivity_channels, architecture.pools, False, legacy_math,
                                architecture.depth_pools)
        self.cascades = nn.ModuleList(Cascade(architecture, temporal, legacy_math) for _ in range(architecture.cascades))

    def sensitivity_maps(self, measured: torch.Tensor) -> torch.Tensor:
        sy, sz = calibration_slices(measured.shape[-2:], self.calibration)
        if self.legacy_math:
            y, z = ((size - width) // 2 for size, width in zip(measured.shape[-2:], self.calibration))
            sy, sz = slice(y, y + self.calibration[0]), slice(z, z + self.calibration[1])
        center = torch.zeros_like(measured)
        center[..., sy, sz] = measured[..., sy, sz]
        coil_images = ifft(center)
        maps = self.sensitivity(coil_images.flatten(0, 1)).reshape_as(coil_images)
        norm = torch.linalg.vector_norm(maps, dim=1, keepdim=True)
        return maps / torch.where(norm > 0, norm, 1)

    def forward(self, measured: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        measured = torch.where(mask, measured, 0)
        if self.training and measured.is_cuda:
            maps = checkpoint(self.sensitivity_maps, measured, use_reentrant=False)
        else:
            maps = self.sensitivity_maps(measured)
        estimate = measured
        readout_support = mask.any(dim=(-2, -1), keepdim=True) if mask.shape[-3] > 1 else None
        for cascade in self.cascades:
            if self.training and measured.is_cuda:
                estimate = checkpoint(cascade, estimate, measured, mask, maps, use_reentrant=False)
            else:
                estimate = cascade(estimate, measured, mask, maps)
            if readout_support is not None:
                estimate = torch.where(readout_support, estimate, 0)
        return torch.linalg.vector_norm(ifft(estimate), dim=1)

    def reconstruct(self, measured: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if not self.temporal:
            return torch.cat([self(frame[None], pattern[None]) for frame, pattern in zip(measured, mask)])
        if measured.shape[0] != 4:
            raise ValueError("A dynamic ASL slab must have four ordered frames.")
        first = self(measured[:3], mask[:3])
        second = self(measured[1:], mask[1:])
        return torch.cat((first[:1], (first[1:] + second[:2]) / 2, second[-1:]))


def transfer_spatial_weights(model: VarNet, weights: dict[str, torch.Tensor]) -> None:
    expected_missing = {key for key in model.state_dict() if "_fusion." in key}
    actual_missing = set(model.state_dict()) - set(weights)
    if not model.temporal or actual_missing != expected_missing or weights.keys() - model.state_dict().keys():
        raise ValueError("Pretraining weights must match every spatial and sensitivity parameter.")
    model.load_state_dict(weights, strict=False)
