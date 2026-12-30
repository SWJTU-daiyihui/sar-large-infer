"""Quantitative SAR speckle suppression and shoreline edge-preservation metrics.

Evaluates radiometric smoothing quality in homogeneous clutter via Equivalent Number of
Looks (ENL) on linear backscatter coefficient σ⁰ intensity (Sentinel-1 C-band λ ≈ 0.0555 m,
incidence angle θ), alongside structural sharpness preservation via the Edge Preservation
Index (EPI).
"""

from __future__ import annotations

import numpy as np


def equivalent_number_of_looks(
    intensity: np.ndarray,
    mask: np.ndarray | None = None,
    eps: float = 1e-12,
) -> float:
    """Compute Equivalent Number of Looks ``ENL = (mean(I))² / max(var(I), eps)`` on linear σ⁰.

    For an L-look homogeneous distributed scatterer following ``I = σ⁰ · Gamma(L, 1/L)``,
    theoretical ``ENL`` equals ``L``. Effective speckle filtering increases ``ENL`` over
    homogeneous water or land regions while preserving radiometric mean ``E[I] = σ⁰``.

    Args:
        intensity: Linear backscatter intensity σ⁰ array.
        mask: Optional boolean ROI mask selecting a homogeneous target region.
        eps: Numerical floor preventing division by zero on constant arrays.

    Returns:
        Scalar ``ENL`` value as ``float``.
    """
    if eps <= 0.0:
        raise ValueError(f"eps must be > 0, got {eps!r}.")

    arr = np.asarray(intensity, dtype=np.float64)
    valid = np.isfinite(arr)
    if mask is not None:
        mask_bool = np.asarray(mask, dtype=bool)
        if mask_bool.shape != arr.shape:
            raise ValueError(
                f"mask shape {mask_bool.shape} does not match intensity shape {arr.shape}."
            )
        valid = valid & mask_bool

    if not bool(np.any(valid)):
        raise ValueError("No valid finite pixels available to compute ENL.")

    vals = arr[valid]
    mean_val = float(np.mean(vals))
    var_val = float(np.var(vals))
    return float((mean_val * mean_val) / max(var_val, float(eps)))


def edge_preservation_index(
    original: np.ndarray,
    filtered: np.ndarray,
    mask: np.ndarray | None = None,
    eps: float = 1e-12,
) -> float:
    """Compute Edge Preservation Index (EPI) over horizontal and vertical 1-pixel gradients.

    Defined as:

        EPI = sum(|Δ_h I_f| + |Δ_v I_f|) / max(sum(|Δ_h I_0| + |Δ_v I_0|), eps)

    where ``Δ_h`` and ``Δ_v`` denote 1-pixel horizontal and vertical finite differences
    of the reference image ``I_0`` and filtered image ``I_f``. Higher ``EPI`` along step
    boundaries (e.g., water/land shorelines) indicates superior edge sharpness retention
    without cross-boundary halo blurring.

    Args:
        original: 2D reference array ``I_0`` of shape ``(H, W)``.
        filtered: 2D filtered array ``I_f`` of shape ``(H, W)``.
        mask: Optional 2D boolean mask restricting gradient summation to an edge/shoreline ROI.
        eps: Numerical floor preventing division by zero.

    Returns:
        Scalar ``EPI`` value as ``float``.
    """
    if eps <= 0.0:
        raise ValueError(f"eps must be > 0, got {eps!r}.")

    orig = np.asarray(original, dtype=np.float64)
    filt = np.asarray(filtered, dtype=np.float64)
    if orig.ndim != 2 or filt.ndim != 2:
        raise ValueError(
            f"original and filtered must be 2D arrays, got {orig.shape} and {filt.shape}."
        )
    if orig.shape != filt.shape:
        raise ValueError(
            f"Shape mismatch between original {orig.shape} and filtered {filt.shape}."
        )
    height, width = orig.shape
    if height < 2 and width < 2:
        raise ValueError(f"Arrays must have at least 2 pixels along one axis, got {orig.shape}.")

    finite = np.isfinite(orig) & np.isfinite(filt)
    dh_orig = np.abs(orig[:, 1:] - orig[:, :-1])
    dh_filt = np.abs(filt[:, 1:] - filt[:, :-1])
    dv_orig = np.abs(orig[1:, :] - orig[:-1, :])
    dv_filt = np.abs(filt[1:, :] - filt[:-1, :])

    finite_h = finite[:, 1:] & finite[:, :-1]
    finite_v = finite[1:, :] & finite[:-1, :]

    if mask is not None:
        m_bool = np.asarray(mask, dtype=bool)
        if m_bool.shape != orig.shape:
            raise ValueError(f"mask shape {m_bool.shape} does not match image shape {orig.shape}.")
        mh = finite_h & (m_bool[:, 1:] & m_bool[:, :-1])
        mv = finite_v & (m_bool[1:, :] & m_bool[:-1, :])
        # Support 1-pixel-thin shoreline contour skeletons where adjacent-& has zero pairs
        if not bool(np.any(mh)) and not bool(np.any(mv)):
            mh = finite_h & (m_bool[:, 1:] | m_bool[:, :-1])
            mv = finite_v & (m_bool[1:, :] | m_bool[:-1, :])
    else:
        mh = finite_h
        mv = finite_v

    num = float(np.sum(dh_filt[mh])) + float(np.sum(dv_filt[mv]))
    den = float(np.sum(dh_orig[mh])) + float(np.sum(dv_orig[mv]))
    return float(num / max(den, float(eps)))


__all__ = [
    "equivalent_number_of_looks",
    "edge_preservation_index",
]
