from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import asdict

import torch

from .config import Architecture


def _unet(source: dict, prefix: str, target: str, pools: int, weights: dict) -> None:
    for level in range(pools):
        old_decoder = f"up_conv.{level}." + ("0.layers" if level == pools - 1 else "layers")
        for new, old in ((f"encoder.{level}", f"down_sample_layers.{level}.layers"),
                         (f"decoder.{level}", old_decoder)):
            for new_layer, old_layer in ((0, 0), (3, 4)):
                weights[f"{target}.{new}.{new_layer}.weight"] = source.pop(f"{prefix}.{old}.{old_layer}.weight")
        weights[f"{target}.upsample.{level}.0.weight"] = source.pop(f"{prefix}.up_transpose_conv.{level}.layers.0.weight")
    for new_layer, old_layer in ((0, 0), (3, 4)):
        weights[f"{target}.bottleneck.{new_layer}.weight"] = source.pop(f"{prefix}.conv.layers.{old_layer}.weight")
    for parameter in ("weight", "bias"):
        weights[f"{target}.output.{parameter}"] = source.pop(f"{prefix}.up_conv.{pools - 1}.1.{parameter}")


def _fusion(source: dict, prefix: str, target: str, weights: dict) -> None:
    kernels = [source.pop(f"{prefix}.convs.{frame}.weight") for frame in range(3)]
    biases = [source.pop(f"{prefix}.convs.{frame}.bias") for frame in range(3)]
    if any(kernel.ndim != 3 or kernel.shape[0] != kernel.shape[1] or kernel.shape[-1] != 3 for kernel in kernels):
        raise ValueError("Legacy temporal fusion must use dense, three-frame kernels.")
    # Legacy Conv1d uses [out, channel, time]. The standalone Conv3d
    # packs both input and output channels in time-major order.
    packed = torch.cat([kernel.transpose(1, 2).flatten(1) for kernel in kernels])
    weights[f"{target}.mix.weight"] = packed[..., None, None, None]
    weights[f"{target}.mix.bias"] = torch.cat(biases)


def _depth_pools(source: dict, prefix: str, pools: int) -> int:
    kernels = [tuple(source[f"{prefix}.up_transpose_conv.{level}.layers.0.weight"].shape[-3:])
               for level in range(pools)]
    full_depth = kernels.count((2, 2, 2))
    if kernels != [(2, 2, 1)] * (pools - full_depth) + [(2, 2, 2)] * full_depth:
        raise ValueError("Legacy checkpoint has an unsupported 3D pooling schedule.")
    return full_depth


def convert_legacy(payload: dict, calibration: tuple[int, int], virtual_coils: int) -> dict:
    parameters = payload.get("hyper_parameters") or {}
    data_parameters = payload.get("datamodule_hyper_parameters") or {}
    if not isinstance(parameters, Mapping) or not isinstance(data_parameters, Mapping):
        raise ValueError("Invalid legacy checkpoint metadata.")
    if parameters.get("is_axial") or parameters.get("frame2ch") or parameters.get("estimated_maps"):
        raise ValueError("Legacy weights must use the non-axial 3D VarNet with learned sensitivity maps.")
    state = payload.get("state_dict", payload)
    if not isinstance(state, Mapping):
        raise ValueError("Expected a standalone checkpoint or an original 3D VarNet state_dict.")
    wrapped = any(key.startswith("net.") for key in state)
    source = ({key.removeprefix("net."): value for key, value in state.items() if key.startswith("net.")}
              if wrapped else dict(state))
    sens = "sens_net.norm_unet.unet"
    first = "cascades.0.model.unet"
    first_weight = ".down_sample_layers.0.layers.0.weight"
    try:
        spatial = source[first + first_weight]
        sensitivity = source[sens + first_weight]
        if any(weight.ndim != 5 or weight.shape[1] != 2 for weight in (spatial, sensitivity)):
            raise ValueError("Legacy weights must use two real/imaginary channels in a 3D VarNet.")
        pools = sum(key.startswith(first + ".down_sample_layers.") and key.endswith(".layers.0.weight") for key in source)
        cascades = len({int(match[1]) for key in source if (match := re.fullmatch(r"cascades\.(\d+)\.dc_weight", key))})
        temporal = any(".temporal_bottleneck." in key for key in source)
        depth_pools = _depth_pools(source, first, pools)
        if _depth_pools(source, sens, pools) != depth_pools:
            raise ValueError("Legacy sensitivity and reconstruction pooling schedules differ.")
        architecture = Architecture(cascades, pools, spatial.shape[0], sensitivity.shape[0], depth_pools)
        weights = {}
        _unet(source, sens, "sensitivity", pools, weights)
        for cascade in range(cascades):
            new = f"cascades.{cascade}"
            old = f"{new}.model.unet"
            if _depth_pools(source, old, pools) != depth_pools:
                raise ValueError("Legacy cascades use different pooling schedules.")
            weights[f"{new}.dc_weight"] = source.pop(f"{new}.dc_weight").reshape(())
            _unet(source, old, f"{new}.regularizer", pools, weights)
            if temporal:
                _fusion(source, f"{old}.temporal_bottleneck", f"{new}.regularizer.bottleneck_fusion", weights)
                for level in range(pools):
                    _fusion(source, f"{old}.temporal_decoders.{level}", f"{new}.regularizer.decoder_fusion.{level}", weights)
    except (AttributeError, IndexError, KeyError, RuntimeError, TypeError) as error:
        raise ValueError("Checkpoint weights do not match the original static or temporal 3D VarNet layout.") from error
    if source or cascades < 1 or not 1 <= pools <= 4:
        raise ValueError("Checkpoint contains unsupported layers outside the original 3D VarNet layout.")
    return dict(version=1, weights=weights, architecture=asdict(architecture), temporal=temporal, legacy_math=True,
                calibration=tuple(parameters.get("calib", calibration)),
                virtual_coils=int(data_parameters.get("num_compressed_coils") or virtual_coils))
