"""Sentinel-1 C-band SAR radiometric calibration (σ⁰), incidence angle θ normalization, and dual-pol feature synthesis.

Models dual-polarization (VV, VH) Sentinel-1 backscatter coefficient σ⁰ at C-band radar
wavelength λ ≈ 0.0555 m (f_c = 5.405 GHz, reference mid-swath incidence angle θ_ref = 36.5°),
providing numerically safe linear <-> dB conversions, cosine incidence-angle normalization,
and physical linear-domain speckle suppression prior to normalized 3-channel feature stacking.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from sar_infer import SENTINEL1_DEFAULT_INCIDENCE_DEG, SENTINEL1_WAVELENGTH_M
from sar_infer.physics.speckle import frost_filter, lee_filter, refined_lee_filter

# Standard Sentinel-1 IW dual-pol backscatter σ⁰ dynamic ranges in dB (λ ≈ 0.0555 m)
VV_DB_RANGE: tuple[float, float] = (-25.0, 0.0)
VH_DB_RANGE: tuple[float, float] = (-32.5, -5.0)
RATIO_DB_RANGE: tuple[float, float] = (-15.0, 0.0)  # VH_dB - VV_dB = 10 log10(σ⁰_VH / σ⁰_VV)

_DEFAULT_THETA_REF_RAD: float = float(np.deg2rad(SENTINEL1_DEFAULT_INCIDENCE_DEG))
_VALID_DOMAINS: frozenset[str] = frozenset({"linear", "db", "auto"})
_VALID_FILTERS: frozenset[str] = frozenset({"none", "lee", "frost", "refined_lee"})


@dataclass
class DualPolFeatures:
    """Calibrated dual-polarization Sentinel-1 SAR feature bundle for segmentation & display.

    Attributes:
        vv_db: Co-polarized VV backscatter σ⁰ in dB, shape ``(H, W)``, ``float32``.
        vh_db: Cross-polarized VH backscatter σ⁰ in dB, shape ``(H, W)``, ``float32``.
        cross_pol_ratio_db: Depolarization ratio ``vh_db - vv_db`` (``10 log10(σ⁰_VH / σ⁰_VV)``)
            in dB, shape ``(H, W)``, ``float32``.
        stacked_features: Model input tensor ``[vv_norm, vh_norm, ratio_norm]`` in ``[0.0, 1.0]``,
            shape ``(3, H, W)``, ``float32``.
        rgb_composite: False-color SAR composite ``(R=vv_norm, G=vh_norm, B=ratio_norm)`` in
            ``[0.0, 1.0]`` with invalid pixels zeroed, shape ``(H, W, 3)``, ``float32``.
        valid_mask: Boolean finite/valid data mask of shape ``(H, W)``.
    """

    vv_db: np.ndarray
    vh_db: np.ndarray
    cross_pol_ratio_db: np.ndarray
    stacked_features: np.ndarray
    rgb_composite: np.ndarray
    valid_mask: np.ndarray


def linear_to_db(
    sigma0_linear: np.ndarray,
    eps: float = 1e-10,
    min_db: float = -45.0,
    max_db: float = 10.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Safely convert linear SAR backscatter coefficient σ⁰ to decibels (dB).

    Marks ``valid_mask = np.isfinite(sigma0_linear) & (sigma0_linear > 0.0)``, evaluates
    ``10 * log10(clip(where(valid_mask, sigma0_linear, eps), eps, None))`` without runtime
    warnings on zeros/negatives/NaNs/Infs, clamps to ``[min_db, max_db]``, and assigns
    ``min_db`` to invalid pixels.

    Args:
        sigma0_linear: Linear σ⁰ array of arbitrary shape.
        eps: Positive numerical floor before ``log10`` (default ``1e-10``).
        min_db: Minimum clamped dB value and fill value for invalid pixels (default ``-45.0``).
        max_db: Maximum clamped dB value (default ``10.0``).

    Returns:
        Tuple ``(sigma0_db, valid_mask)`` where ``sigma0_db`` is ``np.float32`` and
        ``valid_mask`` is ``bool`` of matching shape.
    """
    if eps <= 0.0:
        raise ValueError(f"eps must be > 0, got {eps!r}.")
    if min_db >= max_db:
        raise ValueError(f"min_db ({min_db}) must be < max_db ({max_db}).")

    arr = np.asarray(sigma0_linear, dtype=np.float64)
    valid_mask = np.isfinite(arr) & (arr > 0.0)
    safe_linear = np.clip(np.where(valid_mask, arr, float(eps)), float(eps), None)
    sigma0_db = 10.0 * np.log10(safe_linear)
    sigma0_db = np.clip(sigma0_db, float(min_db), float(max_db))
    sigma0_db = np.where(valid_mask, sigma0_db, float(min_db))
    return sigma0_db.astype(np.float32), valid_mask.astype(bool)


def db_to_linear(
    sigma0_db: np.ndarray,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Safely invert decibel backscatter σ⁰_dB to linear σ⁰ intensity ``10 ** (σ⁰_dB / 10)``.

    Non-finite values (``NaN``, ``±Inf``) and pixels masked out by ``valid_mask`` are set
    strictly to ``0.0`` without overflow warnings.

    Args:
        sigma0_db: Backscatter coefficient σ⁰ in dB.
        valid_mask: Optional boolean mask; ``False`` pixels are mapped to ``0.0``.

    Returns:
        Linear σ⁰ array as ``np.float32``.
    """
    arr = np.asarray(sigma0_db, dtype=np.float64)
    mask = np.isfinite(arr)
    if valid_mask is not None:
        vm = np.asarray(valid_mask, dtype=bool)
        if vm.shape != arr.shape:
            raise ValueError(
                f"valid_mask shape {vm.shape} does not match sigma0_db shape {arr.shape}."
            )
        mask = mask & vm

    # Clamp exponent argument within float32 finite dynamic range (~[-380, 380] dB)
    safe_db = np.where(mask, np.clip(arr, -380.0, 380.0), 0.0)
    sigma0_linear = np.where(mask, np.power(10.0, safe_db / 10.0), 0.0)
    return sigma0_linear.astype(np.float32)


def incidence_angle_correction(
    sigma0_linear: np.ndarray,
    theta_rad: float | np.ndarray,
    theta_ref_rad: float = _DEFAULT_THETA_REF_RAD,
    power: float = 1.0,
) -> np.ndarray:
    """Normalize range-dependent SAR backscatter σ⁰ to a reference local incidence angle θ_ref.

    Applies cosine scattering law normalization for C-band (λ ≈ 0.0555 m) swath geometry:

        σ⁰_corr = σ⁰ · (cos(θ_ref) / clip(cos(θ), 1e-3, None)) ** power

    Args:
        sigma0_linear: Linear backscatter coefficient σ⁰ array.
        theta_rad: Local incidence angle θ in radians (scalar or broadcastable array).
        theta_ref_rad: Reference mid-swath incidence angle θ_ref in radians
            (default ``deg2rad(36.5)``).
        power: Cosine law exponent ``p`` (``1.0`` for standard cosine, ``1.5–2.0`` for rough surfaces).

    Returns:
        Incidence-normalized linear σ⁰ array as ``np.float32``.
    """
    arr = np.asarray(sigma0_linear, dtype=np.float64)
    theta = np.asarray(theta_rad, dtype=np.float64)
    cos_ref = float(np.cos(theta_ref_rad))
    if cos_ref <= 0.0:
        raise ValueError(f"cos(theta_ref_rad) must be > 0, got theta_ref_rad={theta_ref_rad!r}.")
    cos_theta = np.clip(np.cos(theta), 1e-3, None)
    scale = np.power(cos_ref / cos_theta, float(power))
    corrected = arr * scale
    return corrected.astype(np.float32)


def normalize_dynamic_range(
    arr_db: np.ndarray,
    min_db: float,
    max_db: float,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Affinely scale a dB backscatter array from ``[min_db, max_db]`` into ``[0.0, 1.0]``.

    Non-finite entries (``NaN``, ``±Inf``) or pixels where ``valid_mask`` is ``False``
    are set strictly to ``0.0``.

    Args:
        arr_db: Input backscatter or cross-pol ratio array in dB.
        min_db: Lower bound mapped to ``0.0``.
        max_db: Upper bound mapped to ``1.0`` (must satisfy ``max_db > min_db``).
        valid_mask: Optional boolean validity mask.

    Returns:
        Normalized ``np.float32`` array bounded in ``[0.0, 1.0]``.
    """
    if max_db <= min_db:
        raise ValueError(f"max_db ({max_db}) must be > min_db ({min_db}).")

    arr = np.asarray(arr_db, dtype=np.float64)
    mask = np.isfinite(arr)
    if valid_mask is not None:
        vm = np.asarray(valid_mask, dtype=bool)
        if vm.shape != arr.shape:
            raise ValueError(
                f"valid_mask shape {vm.shape} does not match arr_db shape {arr.shape}."
            )
        mask = mask & vm

    safe = np.where(mask, arr, float(min_db))
    norm = (safe - float(min_db)) / float(max_db - min_db)
    norm = np.clip(norm, 0.0, 1.0)
    norm = np.where(mask, norm, 0.0)
    return norm.astype(np.float32)


def detect_sar_domain(vv: np.ndarray, vh: np.ndarray | None = None) -> str:
    """Detect whether dual-pol Sentinel-1 arrays are in ``'db'`` or ``'linear'`` σ⁰ domain.

    Returns ``'db'`` whenever the finite median is ``< -0.5`` or any finite pixel is ``< 0.0``
    (matching calibrated dB GeoTIFFs such as Sen1Floods11 ``S1Hand`` chips with ``NaN`` nodata),
    and ``'linear'`` otherwise.
    """
    vv_arr = np.asarray(vv)
    vv_fin = vv_arr[np.isfinite(vv_arr)]
    if vh is not None:
        vh_arr = np.asarray(vh)
        vh_fin = vh_arr[np.isfinite(vh_arr)]
        finite_vals = np.concatenate([vv_fin.ravel(), vh_fin.ravel()])
    else:
        finite_vals = vv_fin.ravel()

    if finite_vals.size == 0:
        return "linear"
    if bool(np.any(finite_vals < 0.0)) or float(np.median(finite_vals)) < -0.5:
        return "db"
    return "linear"


def _apply_speckle_filter(
    sigma0_lin: np.ndarray,
    valid_mask: np.ndarray,
    speckle_filter: str,
    window_size: int,
    enl_looks: float,
    frost_damping: float,
) -> np.ndarray:
    """Run the selected speckle filter strictly in linear σ⁰ domain with NaN-masked borders."""
    masked_lin = np.where(valid_mask, sigma0_lin, np.nan)
    if speckle_filter == "lee":
        return lee_filter(masked_lin, window_size=window_size, enl_looks=enl_looks)
    if speckle_filter == "frost":
        return frost_filter(
            masked_lin,
            window_size=window_size,
            damping=frost_damping,
            enl_looks=enl_looks,
        )
    if speckle_filter == "refined_lee":
        return refined_lee_filter(masked_lin, window_size=window_size, enl_looks=enl_looks)
    raise ValueError(f"Unsupported speckle_filter {speckle_filter!r}.")


def build_dual_pol_features(
    vv: np.ndarray,
    vh: np.ndarray,
    input_domain: str = "auto",
    speckle_filter: str = "none",
    window_size: int = 7,
    enl_looks: float = 4.4,
    frost_damping: float = 1.0,
    vv_db_range: tuple[float, float] = VV_DB_RANGE,
    vh_db_range: tuple[float, float] = VH_DB_RANGE,
    ratio_db_range: tuple[float, float] = RATIO_DB_RANGE,
) -> DualPolFeatures:
    """Synthesize calibrated dual-pol Sentinel-1 (λ ≈ 0.0555 m) features and RGB composite.

    Handles both linear ``σ⁰`` intensity rasters and pre-calibrated ``dB`` rasters (such as
    Sen1Floods11 ``S1Hand`` chips containing ``NaN`` nodata). When ``speckle_filter != 'none'``
    on ``'db'`` inputs, values are inverted via :func:`db_to_linear` so speckle suppression
    executes physically in linear ``σ⁰`` intensity before reconverting via :func:`linear_to_db`.

    Args:
        vv: 2D VV co-polarized array of shape ``(H, W)``.
        vh: 2D VH cross-polarized array of shape ``(H, W)``.
        input_domain: One of ``{'linear', 'db', 'auto'}``.
        speckle_filter: One of ``{'none', 'lee', 'frost', 'refined_lee'}``.
        window_size: Odd spatial kernel width for speckle filtering (default ``7``).
        enl_looks: Equivalent number of looks ``L`` for speckle filtering (default ``4.4``).
        frost_damping: Damping constant for ``frost_filter`` (default ``1.0``).
        vv_db_range: ``(min_db, max_db)`` normalization window for ``VV_dB``.
        vh_db_range: ``(min_db, max_db)`` normalization window for ``VH_dB``.
        ratio_db_range: ``(min_db, max_db)`` normalization window for ``VH_dB - VV_dB``.

    Returns:
        :class:`DualPolFeatures` containing ``vv_db``, ``vh_db``, ``cross_pol_ratio_db``,
        ``stacked_features`` ``(3, H, W)``, ``rgb_composite`` ``(H, W, 3)``, and ``valid_mask``.
    """
    _ = SENTINEL1_WAVELENGTH_M  # Referenced C-band physical constant λ ≈ 0.0555 m
    vv_arr = np.asarray(vv)
    vh_arr = np.asarray(vh)
    if vv_arr.ndim != 2 or vh_arr.ndim != 2:
        raise ValueError(
            f"vv and vh must be 2D arrays (H, W), got shapes {vv_arr.shape} and {vh_arr.shape}."
        )
    if vv_arr.shape != vh_arr.shape:
        raise ValueError(f"vv shape {vv_arr.shape} does not match vh shape {vh_arr.shape}.")

    domain_key = str(input_domain).strip().lower()
    if domain_key not in _VALID_DOMAINS:
        raise ValueError(
            f"input_domain must be one of {sorted(_VALID_DOMAINS)}, got {input_domain!r}."
        )

    filter_key = "none" if speckle_filter is None else str(speckle_filter).strip().lower()
    if filter_key not in _VALID_FILTERS:
        raise ValueError(
            f"speckle_filter must be one of {sorted(_VALID_FILTERS)}, got {speckle_filter!r}."
        )

    resolved_domain = detect_sar_domain(vv_arr, vh_arr) if domain_key == "auto" else domain_key

    if resolved_domain == "linear":
        initial_valid = (
            np.isfinite(vv_arr)
            & (vv_arr > 0.0)
            & np.isfinite(vh_arr)
            & (vh_arr > 0.0)
        )
        if filter_key == "none":
            vv_db, vv_ok = linear_to_db(vv_arr)
            vh_db, vh_ok = linear_to_db(vh_arr)
            valid_mask = initial_valid & vv_ok & vh_ok
        else:
            vv_filt = _apply_speckle_filter(
                vv_arr, initial_valid, filter_key, window_size, enl_looks, frost_damping
            )
            vh_filt = _apply_speckle_filter(
                vh_arr, initial_valid, filter_key, window_size, enl_looks, frost_damping
            )
            vv_db, vv_ok = linear_to_db(vv_filt)
            vh_db, vh_ok = linear_to_db(vh_filt)
            valid_mask = initial_valid & vv_ok & vh_ok
        vv_db = np.where(valid_mask, vv_db, np.float32(-45.0)).astype(np.float32)
        vh_db = np.where(valid_mask, vh_db, np.float32(-45.0)).astype(np.float32)
    else:
        initial_valid = np.isfinite(vv_arr) & np.isfinite(vh_arr)
        if filter_key == "none":
            valid_mask = initial_valid.astype(bool)
            vv_db = np.where(valid_mask, vv_arr, -45.0).astype(np.float32)
            vh_db = np.where(valid_mask, vh_arr, -45.0).astype(np.float32)
        else:
            vv_lin = db_to_linear(vv_arr, valid_mask=initial_valid)
            vh_lin = db_to_linear(vh_arr, valid_mask=initial_valid)
            vv_filt = _apply_speckle_filter(
                vv_lin, initial_valid, filter_key, window_size, enl_looks, frost_damping
            )
            vh_filt = _apply_speckle_filter(
                vh_lin, initial_valid, filter_key, window_size, enl_looks, frost_damping
            )
            vv_db, vv_ok = linear_to_db(vv_filt)
            vh_db, vh_ok = linear_to_db(vh_filt)
            valid_mask = (initial_valid & vv_ok & vh_ok).astype(bool)
            vv_db = np.where(valid_mask, vv_db, np.float32(-45.0)).astype(np.float32)
            vh_db = np.where(valid_mask, vh_db, np.float32(-45.0)).astype(np.float32)

    cross_pol_ratio_db = np.where(valid_mask, vh_db - vv_db, 0.0).astype(np.float32)

    vv_norm = normalize_dynamic_range(
        vv_db, vv_db_range[0], vv_db_range[1], valid_mask=valid_mask
    )
    vh_norm = normalize_dynamic_range(
        vh_db, vh_db_range[0], vh_db_range[1], valid_mask=valid_mask
    )
    ratio_norm = normalize_dynamic_range(
        cross_pol_ratio_db, ratio_db_range[0], ratio_db_range[1], valid_mask=valid_mask
    )

    stacked_features = np.stack([vv_norm, vh_norm, ratio_norm], axis=0).astype(np.float32)
    rgb_composite = np.stack([vv_norm, vh_norm, ratio_norm], axis=-1).astype(np.float32)

    return DualPolFeatures(
        vv_db=vv_db,
        vh_db=vh_db,
        cross_pol_ratio_db=cross_pol_ratio_db,
        stacked_features=stacked_features,
        rgb_composite=rgb_composite,
        valid_mask=valid_mask,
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
]
