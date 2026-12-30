"""Spaceborne & ground-segment SAR segmentation backbones (ResNet34-UNet & MobileNetV3-UNet).

Designed in pure ``torch.nn`` with zero external weight downloads and 100% operator
compatibility across PyTorch eager, TorchScript, ONNX Runtime (FP32 / FP16 / INT8),
and OpenCV ``cv2.dnn`` edge runtimes.

Default 3-channel dual-pol Sentinel-1 C-band (λ ≈ 5.55 cm) input stack:
    ``[VV_dB_norm, VH_dB_norm, (VH_dB - VV_dB)_norm]`` derived from calibrated σ⁰
    backscatter (optionally incidence-angle θ normalized and speckle-filtered).
"""

from __future__ import annotations

import io
import pickle
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SUPPORTED_ARCHS: tuple[str, ...] = ("resnet34_unet", "mobilenetv3_unet")


def _upsample_like(x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Upsample ``x`` by 2x (trace-clean for ONNX/TorchScript/cv2.dnn) or to ``target`` HxW."""
    if (
        torch.onnx.is_in_onnx_export()
        or torch.jit.is_tracing()
        or (x.shape[-2] * 2 == target.shape[-2] and x.shape[-1] * 2 == target.shape[-1])
    ):
        return F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
    return F.interpolate(x, size=target.shape[-2:], mode="bilinear", align_corners=False)


def _make_divisible(value: float, divisor: int = 8, min_value: int | None = None) -> int:
    """Round channel count to a multiple of ``divisor`` for hardware SIMD alignment."""
    if min_value is None:
        min_value = divisor
    new_v = max(min_value, int(value + divisor / 2) // divisor * divisor)
    if new_v < 0.9 * value:
        new_v += divisor
    return int(new_v)


class ExportableHardsigmoid(nn.Module):
    """Clamp-based Hardsigmoid ``clamp(x + 3, 0, 6) / 6`` compatible with ONNX INT8 & cv2.dnn."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp(x + 3.0, 0.0, 6.0) / 6.0


class ExportableHardswish(nn.Module):
    """Clamp-based Hardswish ``x * clamp(x + 3, 0, 6) / 6`` compatible with ONNX INT8 & cv2.dnn."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * (torch.clamp(x + 3.0, 0.0, 6.0) / 6.0)


# ---------------------------------------------------------------------------
# Standard Ground-Segment Baseline: ResNet-34 Encoder + UNet Decoder
# ---------------------------------------------------------------------------


class BasicBlock(nn.Module):
    """Standard ResNet-34 two-layer 3x3 residual BasicBlock."""

    expansion: int = 1

    def __init__(self, in_planes: int, planes: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(
            planes, planes, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(planes)

        if stride != 1 or in_planes != planes:
            self.downsample: nn.Module | None = nn.Sequential(
                nn.Conv2d(in_planes, planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes),
            )
        else:
            self.downsample = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        out = self.relu(out + identity)
        return out


class UNetDoubleConv(nn.Module):
    """Two consecutive (Conv3x3 -> BatchNorm -> ReLU) blocks for UNet decoding."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ResNet34UNet(nn.Module):
    """True ResNet-34 encoder ([3, 4, 6, 3] BasicBlocks) + 4-stage skip-connected UNet decoder.

    Parameters
    ----------
    in_channels : int
        Input feature channels (default 3: ``[VV_norm, VH_norm, (VH-VV)_norm]``).
    num_classes : int
        Number of output segmentation classes (default 2: 0 = non-water, 1 = water).
    base_channels : int
        Base stem/stage-1 width (default 64 -> encoder stages ``[64, 128, 256, 512]``
        and decoder stages ``[256, 128, 64, 32]``, ~24.4M parameters).
    """

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 2,
        base_channels: int = 64,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.num_classes = int(num_classes)
        self.base_channels = int(base_channels)
        self.model_kwargs: dict[str, Any] = {"base_channels": self.base_channels}

        c1 = self.base_channels
        c2 = c1 * 2
        c3 = c1 * 4
        c4 = c1 * 8

        # Encoder: stem (H/2) + maxpool (H/4) + 4 ResNet-34 stages [3, 4, 6, 3]
        self.stem = nn.Sequential(
            nn.Conv2d(self.in_channels, c1, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True),
        )
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(c1, c1, blocks=3, stride=1)  # H/4
        self.layer2 = self._make_layer(c1, c2, blocks=4, stride=2)  # H/8
        self.layer3 = self._make_layer(c2, c3, blocks=6, stride=2)  # H/16
        self.layer4 = self._make_layer(c3, c4, blocks=3, stride=2)  # H/32

        # 4-stage UNet skip-connection decoder: [256, 128, 64, 32] for base_channels=64
        d4 = c3
        d3 = c2
        d2 = c1
        d1 = max(c1 // 2, 16)

        self.dec4 = UNetDoubleConv(c4 + c3, d4)
        self.dec3 = UNetDoubleConv(d4 + c2, d3)
        self.dec2 = UNetDoubleConv(d3 + c1, d2)
        self.dec1 = UNetDoubleConv(d2 + c1, d1)

        self.final_refine = nn.Sequential(
            nn.Conv2d(d1, d1, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(d1),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Conv2d(d1, self.num_classes, kernel_size=1)

        self._init_weights()

    @staticmethod
    def _make_layer(in_planes: int, planes: int, blocks: int, stride: int) -> nn.Sequential:
        layers: list[nn.Module] = [BasicBlock(in_planes, planes, stride=stride)]
        for _ in range(1, blocks):
            layers.append(BasicBlock(planes, planes, stride=1))
        return nn.Sequential(*layers)

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        for m in self.modules():
            if isinstance(m, BasicBlock):
                nn.init.constant_(m.bn2.weight, 0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s0 = self.stem(x)              # (B, 64, H/2, W/2)
        s1 = self.layer1(self.maxpool(s0))  # (B, 64, H/4, W/4)
        s2 = self.layer2(s1)           # (B, 128, H/8, W/8)
        s3 = self.layer3(s2)           # (B, 256, H/16, W/16)
        s4 = self.layer4(s3)           # (B, 512, H/32, W/32)

        u4 = self.dec4(torch.cat([_upsample_like(s4, s3), s3], dim=1))
        u3 = self.dec3(torch.cat([_upsample_like(u4, s2), s2], dim=1))
        u2 = self.dec2(torch.cat([_upsample_like(u3, s1), s1], dim=1))
        u1 = self.dec1(torch.cat([_upsample_like(u2, s0), s0], dim=1))

        u0 = self.final_refine(_upsample_like(u1, x))
        return self.head(u0)


# ---------------------------------------------------------------------------
# Spaceborne Lightweight Edge Backbone: MobileNetV3-UNet
# ---------------------------------------------------------------------------


class SqueezeExcitation(nn.Module):
    """Lightweight Squeeze-and-Excitation channel attention with clamp-based Hardsigmoid."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        squeeze_ch = _make_divisible(channels / reduction, 8)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(channels, squeeze_ch, kernel_size=1)
        self.act1 = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(squeeze_ch, channels, kernel_size=1)
        self.gate = ExportableHardsigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.pool(x)
        scale = self.act1(self.fc1(scale))
        scale = self.gate(self.fc2(scale))
        return x * scale


class InvertedResidual(nn.Module):
    """MobileNetV3 inverted residual block with depthwise conv, SE, and clamp Hardswish/ReLU."""

    def __init__(
        self,
        in_ch: int,
        exp_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        stride: int = 1,
        use_se: bool = False,
        use_hs: bool = False,
    ) -> None:
        super().__init__()
        self.use_res_connect = stride == 1 and in_ch == out_ch
        act_cls: type[nn.Module] = ExportableHardswish if use_hs else nn.ReLU

        layers: list[nn.Module] = []
        if exp_ch != in_ch:
            layers.extend(
                [
                    nn.Conv2d(in_ch, exp_ch, kernel_size=1, bias=False),
                    nn.BatchNorm2d(exp_ch),
                    ExportableHardswish() if use_hs else nn.ReLU(inplace=True),
                ]
            )

        padding = kernel_size // 2
        layers.extend(
            [
                nn.Conv2d(
                    exp_ch,
                    exp_ch,
                    kernel_size=kernel_size,
                    stride=stride,
                    padding=padding,
                    groups=exp_ch,
                    bias=False,
                ),
                nn.BatchNorm2d(exp_ch),
                act_cls() if use_hs else nn.ReLU(inplace=True),
            ]
        )

        if use_se:
            layers.append(SqueezeExcitation(exp_ch))

        layers.extend(
            [
                nn.Conv2d(exp_ch, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_ch),
            ]
        )
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block(x)
        if self.use_res_connect:
            return x + out
        return out


class DepthwiseSeparableConv(nn.Module):
    """Depthwise 3x3 + pointwise 1x1 separable convolution with BatchNorm and Hardswish."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.dw = nn.Conv2d(
            in_ch, in_ch, kernel_size=3, padding=1, groups=in_ch, bias=False
        )
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.act1 = ExportableHardswish()
        self.pw = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.act2 = ExportableHardswish()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act1(self.bn1(self.dw(x)))
        return self.act2(self.bn2(self.pw(x)))


class LightweightDecoderStage(nn.Module):
    """Two-step depthwise-separable UNet skip fusion block with residual refinement & SE."""

    def __init__(self, in_ch: int, out_ch: int, use_se: bool = True) -> None:
        super().__init__()
        self.fuse = DepthwiseSeparableConv(in_ch, out_ch)
        self.refine = DepthwiseSeparableConv(out_ch, out_ch)
        self.se: nn.Module | None = SqueezeExcitation(out_ch) if use_se else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fuse(x)
        r = self.refine(h)
        if self.se is not None:
            r = self.se(r)
        return h + r


class MobileNetV3UNet(nn.Module):
    """Spaceborne edge-AI MobileNetV3-UNet (~1.7M parameters at ``width_mult=1.0``).

    Achieves >13x parameter reduction versus ``ResNet34UNet`` while using strictly
    export-safe operators (clamp-based Hardswish/Hardsigmoid, ``AdaptiveAvgPool2d(1)``,
    depthwise separable convolutions, and 2x bilinear interpolation).
    """

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 2,
        width_mult: float = 1.0,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.num_classes = int(num_classes)
        self.width_mult = float(width_mult)
        self.model_kwargs: dict[str, Any] = {"width_mult": self.width_mult}

        def ch(v: int) -> int:
            return _make_divisible(v * self.width_mult, 8)

        c0 = ch(16)
        c1 = ch(24)
        c2 = ch(40)
        c3 = ch(112)
        c4 = ch(160)
        c_bot = ch(224)

        # Stage 0: H/2
        self.stage0 = nn.Sequential(
            nn.Conv2d(self.in_channels, c0, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c0),
            ExportableHardswish(),
            InvertedResidual(c0, c0, c0, kernel_size=3, stride=1, use_se=False, use_hs=False),
        )

        # Stage 1: H/4
        self.stage1 = nn.Sequential(
            InvertedResidual(c0, ch(64), c1, kernel_size=3, stride=2, use_se=False, use_hs=False),
            InvertedResidual(c1, ch(72), c1, kernel_size=3, stride=1, use_se=False, use_hs=False),
        )

        # Stage 2: H/8
        self.stage2 = nn.Sequential(
            InvertedResidual(c1, ch(72), c2, kernel_size=5, stride=2, use_se=True, use_hs=False),
            InvertedResidual(c2, ch(120), c2, kernel_size=5, stride=1, use_se=True, use_hs=False),
            InvertedResidual(c2, ch(120), c2, kernel_size=5, stride=1, use_se=True, use_hs=False),
        )

        # Stage 3: H/16
        c3_mid = ch(80)
        self.stage3 = nn.Sequential(
            InvertedResidual(c2, ch(240), c3_mid, kernel_size=3, stride=2, use_se=False, use_hs=True),
            InvertedResidual(c3_mid, ch(200), c3_mid, kernel_size=3, stride=1, use_se=False, use_hs=True),
            InvertedResidual(c3_mid, ch(184), c3_mid, kernel_size=3, stride=1, use_se=False, use_hs=True),
            InvertedResidual(c3_mid, ch(480), c3, kernel_size=3, stride=1, use_se=True, use_hs=True),
            InvertedResidual(c3, ch(672), c3, kernel_size=3, stride=1, use_se=True, use_hs=True),
        )

        # Stage 4: H/32 bottleneck
        self.stage4 = nn.Sequential(
            InvertedResidual(c3, ch(672), c4, kernel_size=5, stride=2, use_se=True, use_hs=True),
            InvertedResidual(c4, ch(672), c4, kernel_size=5, stride=1, use_se=True, use_hs=True),
            nn.Conv2d(c4, c_bot, kernel_size=1, bias=False),
            nn.BatchNorm2d(c_bot),
            ExportableHardswish(),
        )

        # Lightweight depthwise-separable UNet decoder
        d4 = ch(128)
        d3 = ch(96)
        d2 = ch(64)
        d1 = ch(32)

        self.dec4 = LightweightDecoderStage(c_bot + c3, d4, use_se=True)
        self.dec3 = LightweightDecoderStage(d4 + c2, d3, use_se=True)
        self.dec2 = LightweightDecoderStage(d3 + c1, d2, use_se=True)
        self.dec1 = LightweightDecoderStage(d2 + c0, d1, use_se=False)

        self.final_refine = DepthwiseSeparableConv(d1, d1)
        self.head = nn.Conv2d(d1, self.num_classes, kernel_size=1)

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        for m in self.modules():
            if isinstance(m, BasicBlock):
                nn.init.constant_(m.bn2.weight, 0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s0 = self.stage0(x)   # H/2
        s1 = self.stage1(s0)  # H/4
        s2 = self.stage2(s1)  # H/8
        s3 = self.stage3(s2)  # H/16
        s4 = self.stage4(s3)  # H/32

        u4 = self.dec4(torch.cat([_upsample_like(s4, s3), s3], dim=1))
        u3 = self.dec3(torch.cat([_upsample_like(u4, s2), s2], dim=1))
        u2 = self.dec2(torch.cat([_upsample_like(u3, s1), s1], dim=1))
        u1 = self.dec1(torch.cat([_upsample_like(u2, s0), s0], dim=1))

        u0 = self.final_refine(_upsample_like(u1, x))
        return self.head(u0)


# ---------------------------------------------------------------------------
# Factory, Parameter Counting & In-Memory / File Checkpoint Serialization
# ---------------------------------------------------------------------------


def _normalize_arch_name(arch: str) -> str:
    norm = arch.strip().lower().replace("-", "_")
    if norm not in SUPPORTED_ARCHS:
        raise ValueError(
            f"Unsupported architecture {arch!r}. Expected one of {SUPPORTED_ARCHS}."
        )
    return norm


def build_model(
    arch: str,
    in_channels: int = 3,
    num_classes: int = 2,
    **kwargs: Any,
) -> nn.Module:
    """Build a SAR segmentation model by architecture name."""
    norm = _normalize_arch_name(arch)
    if norm == "resnet34_unet":
        return ResNet34UNet(in_channels=in_channels, num_classes=num_classes, **kwargs)
    return MobileNetV3UNet(in_channels=in_channels, num_classes=num_classes, **kwargs)


def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    """Return exact parameter count of ``model``."""
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


def _sanitize_metadata(obj: Any) -> Any:
    """Convert numpy scalars/arrays into standard Python types for safe ``weights_only`` loading."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_metadata(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_metadata(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def save_checkpoint(
    path_or_buf: str | Path | io.BytesIO | BinaryIO,
    model: nn.Module,
    arch: str,
    extra: dict[str, Any] | None = None,
) -> None:
    """Serialize model weights and architecture metadata to a path or ``io.BytesIO`` buffer."""
    norm_arch = _normalize_arch_name(arch)
    payload: dict[str, Any] = {
        "arch": norm_arch,
        "in_channels": int(getattr(model, "in_channels", 3)),
        "num_classes": int(getattr(model, "num_classes", 2)),
        "model_kwargs": _sanitize_metadata(dict(getattr(model, "model_kwargs", {}))),
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "extra": _sanitize_metadata(dict(extra)) if extra is not None else {},
    }
    if isinstance(path_or_buf, (str, Path)):
        out_path = Path(path_or_buf)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, out_path)
    else:
        torch.save(payload, path_or_buf)


def load_checkpoint(
    path_or_buf: str | Path | io.BytesIO | BinaryIO,
    map_location: str | torch.device = "cpu",
) -> tuple[nn.Module, dict[str, Any]]:
    """Load a checkpoint created by :func:`save_checkpoint` from disk or ``io.BytesIO``."""
    src: str | Path | io.BytesIO | BinaryIO
    if isinstance(path_or_buf, (str, Path)):
        src = Path(path_or_buf)
    else:
        if hasattr(path_or_buf, "seek"):
            path_or_buf.seek(0)
        src = path_or_buf

    try:
        ckpt = torch.load(src, map_location=map_location, weights_only=True)
    except (pickle.UnpicklingError, RuntimeError, TypeError):
        if not isinstance(src, (str, Path)) and hasattr(src, "seek"):
            src.seek(0)
        ckpt = torch.load(src, map_location=map_location, weights_only=False)

    if not isinstance(ckpt, dict) or "state_dict" not in ckpt:
        raise ValueError("Invalid SAR checkpoint format: expected dict containing 'state_dict'.")

    arch = _normalize_arch_name(str(ckpt.get("arch", "mobilenetv3_unet")))
    in_channels = int(ckpt.get("in_channels", 3))
    num_classes = int(ckpt.get("num_classes", 2))
    model_kwargs = dict(ckpt.get("model_kwargs", {}))

    model = build_model(
        arch=arch,
        in_channels=in_channels,
        num_classes=num_classes,
        **model_kwargs,
    )
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.to(map_location)
    model.eval()

    extra = dict(ckpt.get("extra", {}))
    metadata: dict[str, Any] = {
        "arch": arch,
        "in_channels": in_channels,
        "num_classes": num_classes,
        "model_kwargs": model_kwargs,
        "extra": extra,
    }
    for k, v in extra.items():
        metadata.setdefault(k, v)
    return model, metadata
