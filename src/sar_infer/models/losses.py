"""Hybrid SAR water/flood segmentation loss and ignore-aware confusion metrics.

Tailored for dual-pol Sentinel-1 C-band (σ⁰, λ ≈ 5.55 cm) flood mapping datasets
such as Sen1Floods11 ``LabelHand`` where ``-1`` marks masked/invalid pixels,
``0`` marks land/non-water, and ``1`` marks surface water.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class SARWaterLoss(nn.Module):
    """Weighted Cross-Entropy + Masked Foreground Soft-Dice loss for SAR water segmentation.

    Parameters
    ----------
    ce_weight : float
        Weight applied to class-weighted Cross-Entropy loss (default 0.5).
    dice_weight : float
        Weight applied to foreground (class 1 = water) Soft-Dice loss (default 0.5).
    water_pos_weight : float
        Relative positive class weight on water pixels in Cross-Entropy (default 2.0).
    ignore_index : int
        Label value ignored in both Cross-Entropy and Soft-Dice (default -1).
    smooth : float
        Additive smoothing constant in Soft-Dice numerator/denominator (default 1.0).
    """

    def __init__(
        self,
        ce_weight: float = 0.5,
        dice_weight: float = 0.5,
        water_pos_weight: float = 2.0,
        ignore_index: int = -1,
        smooth: float = 1.0,
    ) -> None:
        super().__init__()
        self.ce_weight = float(ce_weight)
        self.dice_weight = float(dice_weight)
        self.water_pos_weight = float(water_pos_weight)
        self.ignore_index = int(ignore_index)
        self.smooth = float(smooth)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if logits.ndim != 4 or logits.shape[1] < 2:
            raise ValueError(
                f"Expected logits of shape (B, C>=2, H, W), got {tuple(logits.shape)}."
            )
        if targets.ndim == 4 and targets.shape[1] == 1:
            targets = targets[:, 0]
        if targets.ndim != 3:
            raise ValueError(
                f"Expected targets of shape (B, H, W), got {tuple(targets.shape)}."
            )

        logits_fp32 = logits.float()
        targets_long = targets.long()
        valid_mask = targets_long != self.ignore_index

        if not bool(valid_mask.any()):
            return (logits_fp32 * 0.0).sum()

        num_classes = logits_fp32.shape[1]
        weights = [1.0] + [self.water_pos_weight] * (num_classes - 1)
        class_weights = logits_fp32.new_tensor(weights)

        ce_loss = F.cross_entropy(
            logits_fp32,
            targets_long,
            weight=class_weights,
            ignore_index=self.ignore_index,
        )

        water_probs = torch.softmax(logits_fp32, dim=1)[:, 1, :, :]
        valid_f = valid_mask.to(dtype=logits_fp32.dtype)
        water_target = ((targets_long == 1) & valid_mask).to(dtype=logits_fp32.dtype)
        water_probs_masked = water_probs * valid_f

        intersection = (water_probs_masked * water_target).sum()
        denom = water_probs_masked.sum() + water_target.sum()
        dice_score = (2.0 * intersection + self.smooth) / (denom + self.smooth)
        dice_loss = 1.0 - dice_score

        return self.ce_weight * ce_loss + self.dice_weight * dice_loss


class ConfusionAccumulator:
    """Streaming binary confusion matrix accumulator ignoring ``target == ignore_index``.

    Accepts ``preds`` in any standard format:
      - ``(B, 2, H, W)`` or ``(2, H, W)`` raw logits / class scores
      - ``(B, 1, H, W)``, ``(B, H, W)``, or ``(H, W)`` water probabilities in ``[0, 1]``
      - ``(B, H, W)`` or ``(H, W)`` binary class predictions ``{0, 1}``
    """

    def __init__(self, ignore_index: int = -1, threshold: float = 0.5) -> None:
        self.ignore_index = int(ignore_index)
        self.threshold = float(threshold)
        self.tp: int = 0
        self.fp: int = 0
        self.fn: int = 0
        self.tn: int = 0

    def reset(self) -> None:
        """Reset accumulated confusion counts to zero."""
        self.tp = 0
        self.fp = 0
        self.fn = 0
        self.tn = 0

    def update(
        self,
        preds: torch.Tensor | np.ndarray,
        targets: torch.Tensor | np.ndarray,
    ) -> None:
        """Accumulate pixel-level ``(tp, fp, fn, tn)`` ignoring ``targets == ignore_index``."""
        if isinstance(preds, torch.Tensor):
            p_t = preds.detach()
            t_t = (
                targets.detach().to(device=p_t.device)
                if isinstance(targets, torch.Tensor)
                else torch.as_tensor(targets, device=p_t.device)
            )
        else:
            p_t = torch.as_tensor(preds)
            t_t = (
                targets.detach().cpu()
                if isinstance(targets, torch.Tensor)
                else torch.as_tensor(targets)
            )

        if t_t.ndim == 4 and t_t.shape[1] == 1:
            t_t = t_t[:, 0]

        if p_t.ndim == t_t.ndim + 1:
            ch_dim = 1 if t_t.ndim == 3 else 0
            num_ch = p_t.shape[ch_dim]
            if num_ch >= 2:
                if self.threshold == 0.5:
                    pred_water = p_t.argmax(dim=ch_dim) == 1
                else:
                    probs = torch.softmax(p_t.float(), dim=ch_dim)
                    water_p = probs[:, 1] if ch_dim == 1 else probs[1]
                    pred_water = water_p >= self.threshold
            elif num_ch == 1:
                p_squeezed = p_t[:, 0] if ch_dim == 1 else p_t[0]
                if p_squeezed.is_floating_point():
                    pred_water = p_squeezed >= self.threshold
                else:
                    pred_water = p_squeezed == 1
            else:
                raise ValueError(f"Unsupported prediction shape {tuple(p_t.shape)}.")
        elif p_t.ndim == t_t.ndim:
            if p_t.dtype == torch.bool:
                pred_water = p_t
            elif p_t.is_floating_point():
                pred_water = p_t >= self.threshold
            else:
                pred_water = p_t == 1
        else:
            raise ValueError(
                f"Incompatible shapes for preds {tuple(p_t.shape)} and targets {tuple(t_t.shape)}."
            )

        if t_t.is_floating_point():
            valid = torch.isfinite(t_t) & (t_t.long() != self.ignore_index)
            target_water = t_t.long() == 1
        else:
            t_long = t_t.long()
            valid = t_long != self.ignore_index
            target_water = t_long == 1

        self.tp += int((pred_water & target_water & valid).sum().item())
        self.fp += int((pred_water & (~target_water) & valid).sum().item())
        self.fn += int(((~pred_water) & target_water & valid).sum().item())
        self.tn += int(((~pred_water) & (~target_water) & valid).sum().item())

    def compute(self) -> dict[str, float]:
        """Compute segmentation metrics (IoU, F1, Precision, Recall, Land IoU, mIoU, OA)."""
        tp = float(self.tp)
        fp = float(self.fp)
        fn = float(self.fn)
        tn = float(self.tn)

        water_union = tp + fp + fn
        water_iou = tp / water_union if water_union > 0.0 else 0.0
        water_precision = tp / (tp + fp) if (tp + fp) > 0.0 else 0.0
        water_recall = tp / (tp + fn) if (tp + fn) > 0.0 else 0.0
        f1_denom = 2.0 * tp + fp + fn
        water_f1 = (2.0 * tp) / f1_denom if f1_denom > 0.0 else 0.0

        land_union = tn + fp + fn
        land_iou = tn / land_union if land_union > 0.0 else 0.0

        if water_union > 0.0 and land_union > 0.0:
            miou = 0.5 * (water_iou + land_iou)
        elif water_union > 0.0:
            miou = water_iou
        elif land_union > 0.0:
            miou = land_iou
        else:
            miou = 0.0

        total = tp + tn + fp + fn
        oa = (tp + tn) / total if total > 0.0 else 0.0

        return {
            "water_iou": float(water_iou),
            "water_f1": float(water_f1),
            "water_precision": float(water_precision),
            "water_recall": float(water_recall),
            "land_iou": float(land_iou),
            "miou": float(miou),
            "oa": float(oa),
        }
