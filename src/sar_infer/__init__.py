"""Sentinel-1 SAR physical preprocessing, seamless GeoTIFF sliding-window inference, and edge ONNX deployment."""

from __future__ import annotations

__version__ = "0.1.0"

# Sentinel-1 C-band physical constants (f_c = 5.405 GHz)
SENTINEL1_CENTER_FREQ_HZ: float = 5.405e9
SENTINEL1_WAVELENGTH_M: float = 299_792_458.0 / SENTINEL1_CENTER_FREQ_HZ  # λ ≈ 0.05546576 m
SENTINEL1_DEFAULT_INCIDENCE_DEG: float = 36.5  # Typical IW swath mid-range incidence angle θ

__all__ = [
    "__version__",
    "SENTINEL1_CENTER_FREQ_HZ",
    "SENTINEL1_WAVELENGTH_M",
    "SENTINEL1_DEFAULT_INCIDENCE_DEG",
]
