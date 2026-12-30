"""Sentinel-1 SAR physical radiometric calibration (σ⁰), speckle suppression, and quality metrics."""

from __future__ import annotations

from sar_infer.physics.metrics import (
    edge_preservation_index,
    equivalent_number_of_looks,
)
from sar_infer.physics.radiometry import (
    RATIO_DB_RANGE,
    VH_DB_RANGE,
    VV_DB_RANGE,
    DualPolFeatures,
    build_dual_pol_features,
    db_to_linear,
    detect_sar_domain,
    incidence_angle_correction,
    linear_to_db,
    normalize_dynamic_range,
)
from sar_infer.physics.speckle import (
    frost_filter,
    lee_filter,
    refined_lee_filter,
)

__all__ = [
    "VV_DB_RANGE",
    "VH_DB_RANGE",
    "RATIO_DB_RANGE",
    "DualPolFeatures",
    "linear_to_db",
    "db_to_linear",
    "incidence_angle_correction",
    "normalize_dynamic_range",
    "detect_sar_domain",
    "build_dual_pol_features",
    "lee_filter",
    "frost_filter",
    "refined_lee_filter",
    "equivalent_number_of_looks",
    "edge_preservation_index",
]
