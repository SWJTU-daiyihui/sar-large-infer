"""From-scratch SAR speckle suppression filters operating on 2D linear σ⁰ intensity.

Sentinel-1 C-band (wavelength λ ≈ 0.0555 m, local incidence angle θ) coherent imaging
exhibits fully developed multiplicative speckle modeled in L-look linear backscatter
intensity as I(x, y) = σ⁰(x, y) · u(x, y), where u ~ Gamma(L, 1/L) has E[u] = 1 and
Var(u) = C_u² = 1 / L. All filters here operate strictly in linear σ⁰ intensity using
only NumPy and SciPy ndimage primitives.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_edt, uniform_filter

_EPS: float = 1e-12


def _validate_window_size(window_size: int) -> int:
    """Validate that the spatial kernel size is an odd integer >= 3."""
    ws = int(window_size)
    if ws < 3 or ws % 2 == 0:
        raise ValueError(f"window_size must be an odd integer >= 3, got {window_size!r}.")
    return ws


def _prepare_intensity(
    intensity: np.ndarray,
    window_size: int,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Sanitize a 2D linear σ⁰ intensity array and nearest-fill invalid pixels if present.

    Returns:
        (clean_float64_img, valid_mask, has_any_valid)
    """
    _validate_window_size(window_size)
    arr = np.asarray(intensity, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D linear σ⁰ intensity array (H, W), got shape {arr.shape}.")
    if arr.size == 0:
        raise ValueError("Input intensity array must be non-empty.")

    valid = np.isfinite(arr) & (arr >= 0.0)
    if bool(np.all(valid)):
        return arr, valid, True
    if not bool(np.any(valid)):
        return np.zeros_like(arr, dtype=np.float64), valid, False

    indices = distance_transform_edt(~valid, return_distances=False, return_indices=True)
    filled = arr[tuple(indices)]
    return filled, valid, True


def lee_filter(
    intensity: np.ndarray,
    window_size: int = 7,
    enl_looks: float | None = None,
) -> np.ndarray:
    """Apply J.-S. Lee (1980) local MMSE speckle filter on linear σ⁰ intensity.

    Computes local mean μ and variance Var(I) = max(E[I²] - μ², 0) over a
    ``(window_size × window_size)`` neighborhood. With speckle noise variance factor
    ``C_u² = 1 / enl_looks`` (estimated robustly from the median local ``C_I² = Var(I) / μ²``
    when ``enl_looks`` is None), the adaptive weight is:

        W = clip(1 - C_u² / max(C_I², C_u²), 0, 1)
        σ⁰_hat = μ + W · (I - μ)

    Args:
        intensity: 2D linear backscatter coefficient σ⁰ array of shape ``(H, W)``.
        window_size: Odd spatial kernel width ``>= 3`` (default ``7``).
        enl_looks: Equivalent number of looks ``L > 0``. If ``None``, estimated from
            median local ``C_I²``.

    Returns:
        Filtered 2D linear σ⁰ array as ``np.float32`` of shape ``(H, W)``.
    """
    if enl_looks is not None and float(enl_looks) <= 0.0:
        raise ValueError(f"enl_looks must be > 0, got {enl_looks!r}.")

    img, valid, has_valid = _prepare_intensity(intensity, window_size)
    if not has_valid:
        return np.zeros(img.shape, dtype=np.float32)

    ws = int(window_size)
    mu = uniform_filter(img, size=ws, mode="reflect")
    mean_sq = uniform_filter(img * img, size=ws, mode="reflect")
    var_i = np.maximum(mean_sq - mu * mu, 0.0)
    c_i_sq = var_i / np.maximum(mu * mu, _EPS)

    if enl_looks is None:
        pos_mask = valid & (mu > _EPS)
        if bool(np.any(pos_mask)):
            c_u_sq = max(float(np.median(c_i_sq[pos_mask])), _EPS)
        else:
            c_u_sq = max(float(np.median(c_i_sq)), _EPS)
    else:
        c_u_sq = 1.0 / float(enl_looks)

    weight = np.clip(1.0 - c_u_sq / np.maximum(c_i_sq, c_u_sq), 0.0, 1.0)
    filtered = mu + weight * (img - mu)
    filtered = np.maximum(filtered, 0.0)
    if not bool(np.all(valid)):
        filtered = np.where(valid, filtered, 0.0)
    return filtered.astype(np.float32)


def frost_filter(
    intensity: np.ndarray,
    window_size: int = 7,
    damping: float = 1.0,
    enl_looks: float = 4.4,
) -> np.ndarray:
    """Apply Frost et al. (1982) exponentially damped adaptive convolution on linear σ⁰.

    Evaluates the per-pixel radially symmetric exponential impulse response:

        m(Δx, Δy) = exp(-K · C_I²(x, y) · sqrt(Δx² + Δy²))

    where ``C_I²(x, y) = Var(I) / max(μ², eps)`` is the local squared coefficient of
    variation and ``K = (3.5 · damping · enl_looks) / window_size`` scales the damping
    relative to the theoretical L-look speckle level ``C_u² = 1 / enl_looks`` and window
    radius. Symmetric ``(+Δy, +Δx)`` / ``(-Δy, -Δx)`` offset pairing vectorizes the
    kernel evaluation in float32 so ``512 × 512`` scenes execute in <0.10 s.

    Args:
        intensity: 2D linear backscatter coefficient σ⁰ array of shape ``(H, W)``.
        window_size: Odd spatial kernel width ``>= 3`` (default ``7``).
        damping: Exponential damping factor ``>= 0`` (default ``1.0``).
        enl_looks: Equivalent number of looks ``L > 0`` (default ``4.4`` for Sentinel-1 IW GRD).

    Returns:
        Filtered 2D linear σ⁰ array as ``np.float32`` of shape ``(H, W)``.
    """
    if float(damping) < 0.0:
        raise ValueError(f"damping must be >= 0, got {damping!r}.")
    if float(enl_looks) <= 0.0:
        raise ValueError(f"enl_looks must be > 0, got {enl_looks!r}.")

    img, valid, has_valid = _prepare_intensity(intensity, window_size)
    if not has_valid:
        return np.zeros(img.shape, dtype=np.float32)

    ws = int(window_size)
    radius = ws // 2
    height, width = img.shape

    mu = uniform_filter(img, size=ws, mode="reflect")
    mean_sq = uniform_filter(img * img, size=ws, mode="reflect")
    var_i = np.maximum(mean_sq - mu * mu, 0.0)
    c_i_sq = var_i / np.maximum(mu * mu, _EPS)

    k_scale = (3.5 * float(damping) * float(enl_looks)) / float(ws)
    alpha = (k_scale * c_i_sq).astype(np.float32)

    img_f32 = img.astype(np.float32)
    # mode="symmetric" in np.pad matches scipy.ndimage mode="reflect" (half-sample symmetry)
    padded = np.pad(img_f32, pad_width=radius, mode="symmetric")
    accum = padded[radius : radius + height, radius : radius + width].copy()
    weight_sum = np.ones((height, width), dtype=np.float32)
    two = np.float32(2.0)

    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if (dy > 0) or (dy == 0 and dx > 0):
                dist = np.float32(np.hypot(dy, dx))
                wt = np.exp(-alpha * dist)
                p_pos = padded[
                    radius + dy : radius + dy + height,
                    radius + dx : radius + dx + width,
                ]
                p_neg = padded[
                    radius - dy : radius - dy + height,
                    radius - dx : radius - dx + width,
                ]
                accum += wt * (p_pos + p_neg)
                weight_sum += two * wt

    filtered = np.maximum(accum / np.maximum(weight_sum, np.float32(_EPS)), np.float32(0.0))
    if not bool(np.all(valid)):
        filtered = np.where(valid, filtered, np.float32(0.0))
    return filtered.astype(np.float32)


def refined_lee_filter(
    intensity: np.ndarray,
    window_size: int = 7,
    enl_looks: float = 4.4,
) -> np.ndarray:
    """Apply J.-S. Lee (1981) edge-aligned directional sub-window speckle filter on linear σ⁰.

    Detects local edge structure by evaluating a ``3 × 3`` macro-grid of ``3 × 3`` local
    sub-means across 4 orientations (``0°, 45°, 90°, 135°``). In heterogeneous edge zones,
    selects the homogeneous directional half-window aligned with the center pixel's side
    of the boundary and computes local MMSE Lee statistics ``(μ_sub, Var_sub, W_sub)``
    strictly inside that sub-window, preserving sharp water/land step transitions in σ⁰
    without cross-edge halo blurring.

    Args:
        intensity: 2D linear backscatter coefficient σ⁰ array of shape ``(H, W)``.
        window_size: Odd spatial kernel width ``>= 3`` (default ``7``).
        enl_looks: Equivalent number of looks ``L > 0`` (default ``4.4``).

    Returns:
        Filtered 2D linear σ⁰ array as ``np.float32`` of shape ``(H, W)``.
    """
    if float(enl_looks) <= 0.0:
        raise ValueError(f"enl_looks must be > 0, got {enl_looks!r}.")

    img, valid, has_valid = _prepare_intensity(intensity, window_size)
    if not has_valid:
        return np.zeros(img.shape, dtype=np.float32)

    ws = int(window_size)
    radius = ws // 2
    height, width = img.shape
    c_u_sq = 1.0 / float(enl_looks)

    img_sq = img * img
    mu_full = uniform_filter(img, size=ws, mode="reflect")
    msq_full = uniform_filter(img_sq, size=ws, mode="reflect")
    var_full = np.maximum(msq_full - mu_full * mu_full, 0.0)
    ci2_full = var_full / np.maximum(mu_full * mu_full, _EPS)
    w_full = np.clip(1.0 - c_u_sq / np.maximum(ci2_full, c_u_sq), 0.0, 1.0)
    out = mu_full + w_full * (img - mu_full)

    # Pixels where local heterogeneity exceeds baseline homogeneous speckle trigger directional half-windows
    edge_candidates = ci2_full > (1.15 * c_u_sq)
    if not bool(np.any(edge_candidates)):
        out = np.maximum(out, 0.0)
        if not bool(np.all(valid)):
            out = np.where(valid, out, 0.0)
        return out.astype(np.float32)

    # 3x3 macro-grid of 3x3 local sub-means spanning the full window
    sub_mu = uniform_filter(img, size=3, mode="reflect")
    step = max(1, radius - 1)
    pad_sub = np.pad(sub_mu, pad_width=step, mode="symmetric")
    macro: dict[tuple[int, int], np.ndarray] = {}
    for r_idx in (-1, 0, 1):
        for c_idx in (-1, 0, 1):
            y0 = step + r_idx * step
            x0 = step + c_idx * step
            macro[(r_idx, c_idx)] = pad_sub[y0 : y0 + height, x0 : x0 + width]

    # Opposing macro-side averages across 4 edge orientations (0°, 45°, 90°, 135°)
    side0_a = (macro[(-1, -1)] + macro[(-1, 0)] + macro[(-1, 1)]) / 3.0
    side0_b = (macro[(1, -1)] + macro[(1, 0)] + macro[(1, 1)]) / 3.0

    side45_a = (macro[(-1, -1)] + macro[(-1, 0)] + macro[(0, -1)]) / 3.0
    side45_b = (macro[(1, 1)] + macro[(1, 0)] + macro[(0, 1)]) / 3.0

    side90_a = (macro[(-1, -1)] + macro[(0, -1)] + macro[(1, -1)]) / 3.0
    side90_b = (macro[(-1, 1)] + macro[(0, 1)] + macro[(1, 1)]) / 3.0

    side135_a = (macro[(-1, 1)] + macro[(-1, 0)] + macro[(0, 1)]) / 3.0
    side135_b = (macro[(1, -1)] + macro[(1, 0)] + macro[(0, -1)]) / 3.0

    gradients = np.stack(
        [
            np.abs(side0_a - side0_b),
            np.abs(side45_a - side45_b),
            np.abs(side90_a - side90_b),
            np.abs(side135_a - side135_b),
        ],
        axis=0,
    )
    orientation = np.argmax(gradients, axis=0)

    # Edge-parallel 3-pixel center strips keep side assignment immune to cross-edge contamination
    pad1 = np.pad(img, pad_width=1, mode="symmetric")
    c00 = pad1[1 : 1 + height, 1 : 1 + width]
    strip0 = (pad1[1 : 1 + height, 0:width] + c00 + pad1[1 : 1 + height, 2 : 2 + width]) / 3.0
    strip45 = (pad1[0:height, 2 : 2 + width] + c00 + pad1[2 : 2 + height, 0:width]) / 3.0
    strip90 = (pad1[0:height, 1 : 1 + width] + c00 + pad1[2 : 2 + height, 1 : 1 + width]) / 3.0
    strip135 = (pad1[0:height, 0:width] + c00 + pad1[2 : 2 + height, 2 : 2 + width]) / 3.0

    choose_b = np.choose(
        orientation,
        [
            (np.abs(strip0 - side0_a) > np.abs(strip0 - side0_b)).astype(np.int32),
            (np.abs(strip45 - side45_a) > np.abs(strip45 - side45_b)).astype(np.int32),
            (np.abs(strip90 - side90_a) > np.abs(strip90 - side90_b)).astype(np.int32),
            (np.abs(strip135 - side135_a) > np.abs(strip135 - side135_b)).astype(np.int32),
        ],
    )
    subwin_id = orientation * 2 + choose_b

    yy, xx = np.mgrid[-radius : radius + 1, -radius : radius + 1]
    half_masks = (
        yy <= 0,
        yy >= 0,
        (yy + xx) <= 0,
        (yy + xx) >= 0,
        xx <= 0,
        xx >= 0,
        (yy - xx) <= 0,
        (yy - xx) >= 0,
    )

    pad_img = np.pad(img, pad_width=radius, mode="symmetric")
    pad_sq = np.pad(img_sq, pad_width=radius, mode="symmetric")
    cand_y, cand_x = np.nonzero(edge_candidates)
    cand_subwin = subwin_id[cand_y, cand_x]

    for k_id, mask_k in enumerate(half_masks):
        sel = np.nonzero(cand_subwin == k_id)[0]
        if sel.size == 0:
            continue
        ys = cand_y[sel]
        xs = cand_x[sel]
        off_y, off_x = np.nonzero(mask_k)
        inv_count = 1.0 / float(off_y.size)

        sum1 = np.zeros(sel.size, dtype=np.float64)
        sum2 = np.zeros(sel.size, dtype=np.float64)
        for oy, ox in zip(off_y, off_x):
            sum1 += pad_img[ys + oy, xs + ox]
            sum2 += pad_sq[ys + oy, xs + ox]

        mu_sub = sum1 * inv_count
        var_sub = np.maximum(sum2 * inv_count - mu_sub * mu_sub, 0.0)
        ci2_sub = var_sub / np.maximum(mu_sub * mu_sub, _EPS)
        w_sub = np.clip(1.0 - c_u_sq / np.maximum(ci2_sub, c_u_sq), 0.0, 1.0)
        out[ys, xs] = mu_sub + w_sub * (img[ys, xs] - mu_sub)

    out = np.maximum(out, 0.0)
    if not bool(np.all(valid)):
        out = np.where(valid, out, 0.0)
    return out.astype(np.float32)


__all__ = [
    "lee_filter",
    "frost_filter",
    "refined_lee_filter",
]
