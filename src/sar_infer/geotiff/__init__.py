"""CRS-preserving GeoTIFF sliding-window SAR inference and GeoJSON water vectorization.

Implements 2D partition-of-unity blending weights (Gaussian and raised Hanning),
windowed Rasterio streaming inference with speckle-halo padding for Sentinel-1 C-band
(λ ≈ 5.55 cm, incidence angle θ) dual-polarization backscatter (σ⁰), and geodesic/projected
water-body GeoJSON polygon extraction.
"""

from __future__ import annotations

from .sliding_window import (
    SlidingWindowConfig,
    StreamingPredictionResult,
    predict_geotiff_streaming,
)
from .vectorize import vectorize_water_mask
from .weights import build_2d_window, build_2d_window_for_shape, compute_tile_grid

__all__ = [
    "build_2d_window",
    "build_2d_window_for_shape",
    "compute_tile_grid",
    "SlidingWindowConfig",
    "StreamingPredictionResult",
    "predict_geotiff_streaming",
    "vectorize_water_mask",
]
