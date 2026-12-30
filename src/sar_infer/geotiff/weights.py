"""2D spatial blending weights and tile-grid generation for seamless SAR swath stitching.

Eliminates tile-boundary seam artifacts during large-swath Sentinel-1 (σ⁰, λ ≈ 5.55 cm, θ)
sliding-window segmentation via strictly positive 2D Gaussian or raised-Hanning weights
that satisfy exact partition-of-unity normalization ``accum_prob / accum_weight``.
"""

from __future__ import annotations

import numpy as np

SUPPORTED_WINDOW_TYPES: tuple[str, ...] = ("gaussian", "hanning", "uniform")


def _build_1d_window(
    length: int,
    window_type: str = "gaussian",
    sigma_ratio: float = 0.25,
) -> np.ndarray:
    """Construct a symmetric 1D blending profile of length ``length`` in float64."""
    if length < 1:
        raise ValueError(f"Window length must be >= 1, got {length}.")
    wtype = window_type.strip().lower()
    if wtype not in SUPPORTED_WINDOW_TYPES:
        raise ValueError(
            f"Unsupported window_type={window_type!r}; expected one of {SUPPORTED_WINDOW_TYPES}."
        )
    if sigma_ratio <= 0.0:
        raise ValueError(f"sigma_ratio must be > 0, got {sigma_ratio}.")

    if length == 1 or wtype == "uniform":
        return np.ones(length, dtype=np.float64)

    if wtype == "gaussian":
        center = 0.5 * float(length - 1)
        u = np.arange(length, dtype=np.float64) - center
        sigma = float(sigma_ratio) * float(length)
        return np.exp(-0.5 * (u / sigma) ** 2)

    # Raised Hanning: 0.5 * (1 - cos(2 * pi * i / (N - 1)))
    idx = np.arange(length, dtype=np.float64)
    return 0.5 * (1.0 - np.cos(2.0 * np.pi * idx / float(length - 1)))


def build_2d_window_for_shape(
    win_h: int,
    win_w: int,
    window_type: str = "gaussian",
    sigma_ratio: float = 0.25,
    min_weight: float = 1e-3,
) -> np.ndarray:
    """Build a strictly positive 2D separable blending window of shape ``(win_h, win_w)``.

    Parameters
    ----------
    win_h, win_w:
        Height and width of the tile window in pixels (both ``>= 1``).
    window_type:
        One of ``{"gaussian", "hanning", "uniform"}``.
    sigma_ratio:
        Standard deviation ratio ``sigma / N`` for the Gaussian window.
    min_weight:
        Strict positive floor (default ``1e-3``) ensuring outer image borders and
        corners where Hanning tapers to zero remain well-conditioned under
        ``accum_prob / accum_weight`` normalization.

    Returns
    -------
    np.ndarray
        ``(win_h, win_w)`` float32 weight matrix with all entries ``>= min_weight > 0``.
    """
    if min_weight <= 0.0:
        raise ValueError(f"min_weight must be strictly positive (> 0), got {min_weight}.")
    wy = _build_1d_window(win_h, window_type=window_type, sigma_ratio=sigma_ratio)
    wx = _build_1d_window(win_w, window_type=window_type, sigma_ratio=sigma_ratio)
    w2d = np.outer(wy, wx)
    return np.maximum(w2d, float(min_weight)).astype(np.float32)


def build_2d_window(
    tile_size: int,
    window_type: str = "gaussian",
    sigma_ratio: float = 0.25,
    min_weight: float = 1e-3,
) -> np.ndarray:
    """Build a square ``(tile_size, tile_size)`` 2D blending window in float32.

    Supports ``"gaussian"``, ``"hanning"``, and ``"uniform"`` profiles floored at
    ``min_weight`` so every pixel in a Sentinel-1 σ⁰ swath receives strictly positive
    support during partition-of-unity tile accumulation.
    """
    if tile_size < 1:
        raise ValueError(f"tile_size must be >= 1, got {tile_size}.")
    return build_2d_window_for_shape(
        win_h=tile_size,
        win_w=tile_size,
        window_type=window_type,
        sigma_ratio=sigma_ratio,
        min_weight=min_weight,
    )


def _compute_axis_offsets(length: int, tile_size: int, stride: int) -> tuple[list[int], int]:
    """Compute non-duplicate tile start offsets and window size along one spatial axis."""
    if length <= tile_size:
        return [0], length
    last_start = length - tile_size
    offsets = list(range(0, last_start + 1, stride))
    if offsets[-1] != last_start:
        offsets.append(last_start)
    return offsets, tile_size


def compute_tile_grid(
    height: int,
    width: int,
    tile_size: int = 256,
    overlap: int = 64,
) -> list[tuple[int, int, int, int]]:
    """Generate ``(row_off, col_off, win_h, win_w)`` sliding-window tiles covering ``(height, width)``.

    Parameters
    ----------
    height, width:
        Full GeoTIFF raster dimensions in pixels (both ``>= 1``).
    tile_size:
        Target square tile size in pixels (``>= 1``).
    overlap:
        Overlap between adjacent tiles in pixels (``0 <= overlap < tile_size``).

    Returns
    -------
    list[tuple[int, int, int, int]]
        Row-major list of ``(row_off, col_off, win_h, win_w)`` windows. When ``height > tile_size``
        is not divisible by ``stride = tile_size - overlap``, the final row offset snaps cleanly
        to ``height - tile_size`` (and analogously ``width - tile_size``) so all tiles keep full
        size; when ``height < tile_size`` or ``width < tile_size``, emits clamped dimensions
        ``(0, 0, min(height, tile_size), min(width, tile_size))``.
    """
    if height < 1 or width < 1:
        raise ValueError(f"Raster dimensions must be >= 1, got height={height}, width={width}.")
    if tile_size < 1:
        raise ValueError(f"tile_size must be >= 1, got {tile_size}.")
    if overlap < 0 or overlap >= tile_size:
        raise ValueError(
            f"overlap must satisfy 0 <= overlap < tile_size ({tile_size}), got {overlap}."
        )

    stride = tile_size - overlap
    row_offsets, win_h = _compute_axis_offsets(height, tile_size, stride)
    col_offsets, win_w = _compute_axis_offsets(width, tile_size, stride)

    return [
        (r_off, c_off, win_h, win_w)
        for r_off in row_offsets
        for c_off in col_offsets
    ]
