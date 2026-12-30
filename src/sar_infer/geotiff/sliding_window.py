"""CRS-preserving windowed GeoTIFF streaming inference for large-swath Sentinel-1 SAR.

Streams dual-polarization (VV, VH) C-band (λ ≈ 5.55 cm, incidence angle θ) backscatter (σ⁰)
tiles via ``rasterio.windows.Window``, applies halo-padded physical calibration and speckle
filtering to eliminate filter boundary jumps, blends overlapping probability tiles with 2D
Gaussian or Hanning weights, and writes CRS- and Affine-invariant GeoTIFF outputs.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import inspect
from pathlib import Path
from typing import Any, Callable, Iterator

import numpy as np
import rasterio
from affine import Affine
from rasterio.io import DatasetReader, DatasetWriter, MemoryFile
from rasterio.windows import Window
from scipy import ndimage

from .weights import build_2d_window, build_2d_window_for_shape, compute_tile_grid

GeoTIFFSource = str | Path | DatasetReader | DatasetWriter | MemoryFile
GeoTIFFSink = str | Path | DatasetWriter | MemoryFile


@dataclass
class SlidingWindowConfig:
    """Configuration for seamless GeoTIFF sliding-window SAR water segmentation."""

    tile_size: int = 256
    overlap: int = 64
    window_type: str = "gaussian"  # "gaussian", "hanning", or "uniform"
    threshold: float = 0.5
    batch_size: int = 4
    vv_band: int = 1
    vh_band: int = 2
    input_domain: str = "auto"
    speckle_filter: str = "none"
    speckle_window: int = 7
    sigma_ratio: float = 0.25
    min_weight: float = 1e-3


@dataclass
class StreamingPredictionResult:
    """In-memory and georeferenced outputs of ``predict_geotiff_streaming``."""

    water_mask: np.ndarray  # (H, W) uint8 binary {0, 1}, invalid pixels = 0
    probability_map: np.ndarray  # (H, W) float32 in [0, 1], invalid pixels = 0.0
    valid_mask: np.ndarray  # (H, W) bool
    crs: Any
    transform: Affine
    tile_count: int


@contextmanager
def _open_source_dataset(src: GeoTIFFSource) -> Iterator[DatasetReader | DatasetWriter]:
    """Open a GeoTIFF path, ``MemoryFile``, or active Rasterio dataset without leaking handles."""
    if isinstance(src, MemoryFile):
        with src.open() as ds:
            yield ds
    elif isinstance(src, (str, Path)):
        with rasterio.open(str(src), "r") as ds:
            yield ds
    elif hasattr(src, "read") and hasattr(src, "transform") and hasattr(src, "width"):
        yield src  # Already-open DatasetReader / DatasetWriter: caller owns lifecycle
    else:
        raise TypeError(
            f"Unsupported GeoTIFF source type {type(src).__name__}; expected str, Path, "
            "rasterio.DatasetReader, or rasterio.io.MemoryFile."
        )


@contextmanager
def _open_sink_dataset(
    dst: GeoTIFFSink,
    profile: dict[str, Any],
) -> Iterator[DatasetWriter]:
    """Open an output GeoTIFF path, ``MemoryFile``, or active ``DatasetWriter``."""
    if isinstance(dst, MemoryFile):
        with dst.open(**profile) as writer:
            yield writer
    elif isinstance(dst, (str, Path)):
        dst_str = str(dst)
        if not dst_str.startswith("/vsimem/"):
            Path(dst_str).parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(dst_str, "w", **profile) as writer:
            yield writer
    elif hasattr(dst, "write") and hasattr(dst, "transform"):
        yield dst
    else:
        raise TypeError(
            f"Unsupported GeoTIFF destination type {type(dst).__name__}; expected str, Path, "
            "rasterio.DatasetWriter, or rasterio.io.MemoryFile."
        )


def _mask_band_nodata(arr: np.ndarray, nodata_val: float | int | None) -> np.ndarray:
    """Convert dataset nodata sentinel values to NaN in float32."""
    out = arr.astype(np.float32, copy=True)
    if nodata_val is not None and np.isfinite(nodata_val):
        out[np.isclose(out, float(nodata_val), rtol=0.0, atol=1e-6)] = np.nan
    return out


def _fallback_dual_pol_features(
    vv: np.ndarray,
    vh: np.ndarray,
    input_domain: str = "auto",
    speckle_filter: str = "none",
    window_size: int = 7,
) -> tuple[np.ndarray, np.ndarray]:
    """Fallback dual-pol σ⁰ calibration if ``sar_infer.physics`` is unavailable."""
    domain = input_domain.strip().lower()
    if domain == "auto":
        finite_vals = vv[np.isfinite(vv)]
        if finite_vals.size > 0 and (
            float(np.median(finite_vals)) < -0.5 or bool(np.any(finite_vals < 0.0))
        ):
            domain = "db"
        else:
            domain = "linear"

    if domain == "db":
        valid_mask = np.isfinite(vv) & np.isfinite(vh)
        vv_db = np.where(valid_mask, np.clip(vv, -45.0, 10.0), -45.0).astype(np.float32)
        vh_db = np.where(valid_mask, np.clip(vh, -45.0, 10.0), -45.0).astype(np.float32)
        if speckle_filter.lower() != "none":
            vv_lin = np.where(valid_mask, 10.0 ** (vv_db / 10.0), 0.0).astype(np.float32)
            vh_lin = np.where(valid_mask, 10.0 ** (vh_db / 10.0), 0.0).astype(np.float32)
            vv_lin = ndimage.uniform_filter(vv_lin, size=max(1, int(window_size)), mode="nearest")
            vh_lin = ndimage.uniform_filter(vh_lin, size=max(1, int(window_size)), mode="nearest")
            vv_db = np.clip(10.0 * np.log10(np.maximum(vv_lin, 1e-10)), -45.0, 10.0).astype(np.float32)
            vh_db = np.clip(10.0 * np.log10(np.maximum(vh_lin, 1e-10)), -45.0, 10.0).astype(np.float32)
    elif domain == "linear":
        valid_mask = np.isfinite(vv) & (vv > 0.0) & np.isfinite(vh) & (vh > 0.0)
        vv_lin = np.where(valid_mask, vv, 1e-10).astype(np.float32)
        vh_lin = np.where(valid_mask, vh, 1e-10).astype(np.float32)
        if speckle_filter.lower() != "none":
            vv_lin = ndimage.uniform_filter(vv_lin, size=max(1, int(window_size)), mode="nearest")
            vh_lin = ndimage.uniform_filter(vh_lin, size=max(1, int(window_size)), mode="nearest")
        vv_db = np.where(
            valid_mask,
            np.clip(10.0 * np.log10(np.maximum(vv_lin, 1e-10)), -45.0, 10.0),
            -45.0,
        ).astype(np.float32)
        vh_db = np.where(
            valid_mask,
            np.clip(10.0 * np.log10(np.maximum(vh_lin, 1e-10)), -45.0, 10.0),
            -45.0,
        ).astype(np.float32)
    else:
        raise ValueError(f"Unsupported input_domain={input_domain!r}.")

    ratio_db = vh_db - vv_db
    vv_norm = np.where(valid_mask, np.clip((vv_db - (-25.0)) / 25.0, 0.0, 1.0), 0.0)
    vh_norm = np.where(valid_mask, np.clip((vh_db - (-32.5)) / 27.5, 0.0, 1.0), 0.0)
    ratio_norm = np.where(valid_mask, np.clip((ratio_db - (-15.0)) / 15.0, 0.0, 1.0), 0.0)
    stacked = np.stack([vv_norm, vh_norm, ratio_norm], axis=0).astype(np.float32)
    return stacked, valid_mask.astype(bool)


def _default_preprocess(
    vv: np.ndarray,
    vh: np.ndarray,
    cfg: SlidingWindowConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Run ``sar_infer.physics.build_dual_pol_features`` with graceful fallback."""
    try:
        from sar_infer.physics import build_dual_pol_features
    except ImportError:
        return _fallback_dual_pol_features(
            vv,
            vh,
            input_domain=cfg.input_domain,
            speckle_filter=cfg.speckle_filter,
            window_size=cfg.speckle_window,
        )

    feats = build_dual_pol_features(
        vv=vv,
        vh=vh,
        input_domain=cfg.input_domain,
        speckle_filter=cfg.speckle_filter,
        window_size=cfg.speckle_window,
    )
    return np.asarray(feats.stacked_features, dtype=np.float32), np.asarray(
        feats.valid_mask, dtype=bool
    )


def _resolve_custom_preprocess_arity(preprocess_fn: Callable[..., Any]) -> int:
    """Detect whether ``preprocess_fn`` expects 1 ``(C, H, W)`` array or 2 ``(vv, vh)`` arrays."""
    try:
        sig = inspect.signature(preprocess_fn)
    except (TypeError, ValueError):
        return 2
    pos_count = 0
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_POSITIONAL:
            return 2
        if param.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            pos_count += 1
    return 1 if pos_count == 1 else 2


def _unpack_preprocess_result(
    res: Any,
    fallback_valid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Normalize custom ``preprocess_fn`` return into ``(features_chw, valid_mask_hw)``."""
    if hasattr(res, "stacked_features") and hasattr(res, "valid_mask"):
        feat = np.asarray(res.stacked_features, dtype=np.float32)
        valid = np.asarray(res.valid_mask, dtype=bool)
    elif isinstance(res, tuple) and len(res) == 2:
        feat = np.asarray(res[0], dtype=np.float32)
        valid = np.asarray(res[1], dtype=bool)
    else:
        feat = np.asarray(res, dtype=np.float32)
        valid = fallback_valid.astype(bool)

    if feat.ndim == 2:
        feat = feat[np.newaxis, :, :]
    if feat.ndim != 3:
        raise ValueError(f"Preprocessed tile features must be 3D (C, H, W), got {feat.shape}.")
    return feat, valid


def _sigmoid_f32(logits: np.ndarray) -> np.ndarray:
    x = np.clip(logits.astype(np.float64), -60.0, 60.0)
    return (1.0 / (1.0 + np.exp(-x))).astype(np.float32)


def _normalize_predictor_output(
    raw_out: Any,
    batch_size: int,
    win_h: int,
    win_w: int,
) -> np.ndarray:
    """Convert predictor outputs into ``(B, win_h, win_w)`` float32 water probabilities in ``[0, 1]``."""
    if hasattr(raw_out, "detach"):
        raw_out = raw_out.detach().cpu().numpy()
    arr = np.asarray(raw_out, dtype=np.float32)

    if arr.ndim == 2:
        if batch_size != 1 or arr.shape != (win_h, win_w):
            raise ValueError(
                f"Expected 2D predictor output shape ({win_h}, {win_w}) for B=1, got {arr.shape}."
            )
        arr = arr[np.newaxis, :, :]
        if float(np.nanmin(arr)) < -1e-4 or float(np.nanmax(arr)) > 1.0 + 1e-4:
            arr = _sigmoid_f32(arr)
    elif arr.ndim == 3:
        if arr.shape == (batch_size, win_h, win_w):
            if float(np.nanmin(arr)) < -1e-4 or float(np.nanmax(arr)) > 1.0 + 1e-4:
                arr = _sigmoid_f32(arr)
        elif batch_size == 1 and arr.shape == (2, win_h, win_w):
            arr = _normalize_two_channel(arr[np.newaxis, :, :, :])
        elif batch_size == 1 and arr.shape == (1, win_h, win_w):
            if float(np.nanmin(arr)) < -1e-4 or float(np.nanmax(arr)) > 1.0 + 1e-4:
                arr = _sigmoid_f32(arr)
        else:
            raise ValueError(
                f"Unexpected 3D predictor output shape {arr.shape} for batch ({batch_size}, {win_h}, {win_w})."
            )
    elif arr.ndim == 4:
        if arr.shape == (batch_size, 1, win_h, win_w):
            arr = arr[:, 0, :, :]
            if float(np.nanmin(arr)) < -1e-4 or float(np.nanmax(arr)) > 1.0 + 1e-4:
                arr = _sigmoid_f32(arr)
        elif arr.shape == (batch_size, 2, win_h, win_w):
            arr = _normalize_two_channel(arr)
        else:
            raise ValueError(
                f"Unexpected 4D predictor output shape {arr.shape} for batch ({batch_size}, C, {win_h}, {win_w})."
            )
    else:
        raise ValueError(f"Unsupported predictor output ndim={arr.ndim} with shape {arr.shape}.")

    return np.clip(arr, 0.0, 1.0).astype(np.float32)


def _normalize_two_channel(arr_b2hw: np.ndarray) -> np.ndarray:
    """Extract foreground water probability (channel 1) from 2-channel probabilities or logits."""
    in_unit_interval = (
        float(np.nanmin(arr_b2hw)) >= -1e-4 and float(np.nanmax(arr_b2hw)) <= 1.0 + 1e-4
    )
    sums_to_one = in_unit_interval and np.allclose(
        np.sum(arr_b2hw, axis=1), 1.0, rtol=1e-3, atol=1e-3
    )
    if sums_to_one:
        return arr_b2hw[:, 1, :, :].astype(np.float32)

    shifted = arr_b2hw.astype(np.float64) - np.max(arr_b2hw, axis=1, keepdims=True)
    exp_v = np.exp(shifted)
    probs = exp_v[:, 1, :, :] / np.sum(exp_v, axis=1)
    return probs.astype(np.float32)


def _build_output_profile(
    height: int,
    width: int,
    crs: Any,
    transform: Affine,
    dtype: str,
    tile_size: int,
) -> dict[str, Any]:
    """Construct a single-band GeoTIFF profile strictly preserving ``crs`` and ``transform``."""
    profile: dict[str, Any] = {
        "driver": "GTiff",
        "height": height,
        "width": width,
        "count": 1,
        "dtype": dtype,
        "crs": crs,
        "transform": transform,
        "compress": "deflate",
    }
    block_size = max(16, min(256, (int(tile_size) // 16) * 16))
    if height >= block_size and width >= block_size:
        profile.update(
            {
                "tiled": True,
                "blockxsize": block_size,
                "blockysize": block_size,
            }
        )
    return profile


def _write_array_windowed(
    dst: GeoTIFFSink,
    array_2d: np.ndarray,
    profile: dict[str, Any],
    strip_height: int,
) -> None:
    """Stream a 2D raster into ``dst`` using non-overlapping ``rasterio.windows.Window`` strips."""
    height, width = array_2d.shape
    step = max(16, int(strip_height))
    with _open_sink_dataset(dst, profile) as writer:
        for r0 in range(0, height, step):
            h = min(step, height - r0)
            win = Window(col_off=0, row_off=r0, width=width, height=h)
            writer.write(array_2d[r0 : r0 + h, :], 1, window=win)


def predict_geotiff_streaming(
    src: GeoTIFFSource,
    predictor_fn: Callable[[np.ndarray], Any],
    dst_mask: GeoTIFFSink | None = None,
    dst_prob: GeoTIFFSink | None = None,
    cfg: SlidingWindowConfig | None = None,
    preprocess_fn: Callable[..., Any] | None = None,
) -> StreamingPredictionResult:
    """Run CRS-preserving sliding-window inference over a Sentinel-1 SAR GeoTIFF.

    Parameters
    ----------
    src:
        Input GeoTIFF path (``str | Path``), ``rasterio.DatasetReader``, or ``MemoryFile``.
    predictor_fn:
        Callable mapping ``(B, C, H_t, W_t)`` float32 features to water probabilities
        ``(B, H_t, W_t)`` in ``[0, 1]`` (also accepts ``(H_t, W_t)``, ``(B, 1, H_t, W_t)``,
        or 2-channel ``(B, 2, H_t, W_t)`` logits/probabilities).
    dst_mask:
        Optional output GeoTIFF path or ``MemoryFile`` for the binary ``uint8`` water mask.
    dst_prob:
        Optional output GeoTIFF path or ``MemoryFile`` for the ``float32`` probability map.
    cfg:
        Sliding-window, band selection, and speckle-suppression parameters.
    preprocess_fn:
        Optional custom feature builder overriding ``sar_infer.physics.build_dual_pol_features``.

    Returns
    -------
    StreamingPredictionResult
        Binary water mask ``{0, 1}`` uint8, blended probability map float32, validity mask,
        preserved CRS and Affine transform, and processed tile count.
    """
    if cfg is None:
        cfg = SlidingWindowConfig()
    if cfg.batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {cfg.batch_size}.")
    if not (0.0 <= cfg.threshold <= 1.0):
        raise ValueError(f"threshold must lie in [0, 1], got {cfg.threshold}.")

    with _open_source_dataset(src) as ds:
        height = int(ds.height)
        width = int(ds.width)
        crs = ds.crs
        transform = ds.transform
        nodatavals = list(ds.nodatavals) if ds.nodatavals else [None] * ds.count

        tiles = compute_tile_grid(
            height=height,
            width=width,
            tile_size=cfg.tile_size,
            overlap=cfg.overlap,
        )

        use_halo = bool(cfg.speckle_filter and cfg.speckle_filter.strip().lower() != "none")
        halo = max(int(cfg.speckle_window), 0) if use_halo else 0

        custom_arity = (
            _resolve_custom_preprocess_arity(preprocess_fn)
            if preprocess_fn is not None
            else 2
        )
        if preprocess_fn is None or custom_arity >= 2:
            if cfg.vv_band < 1 or cfg.vv_band > ds.count:
                raise ValueError(
                    f"vv_band={cfg.vv_band} out of range for GeoTIFF with {ds.count} band(s)."
                )
            if cfg.vh_band < 1 or cfg.vh_band > ds.count:
                raise ValueError(
                    f"vh_band={cfg.vh_band} out of range for GeoTIFF with {ds.count} band(s)."
                )

        weight_cache: dict[tuple[int, int], np.ndarray] = {}
        prob_sum = np.zeros((height, width), dtype=np.float64)
        weight_sum = np.zeros((height, width), dtype=np.float64)
        valid_acc = np.ones((height, width), dtype=bool)
        covered_acc = np.zeros((height, width), dtype=bool)

        idx = 0
        num_tiles = len(tiles)
        while idx < num_tiles:
            first_h, first_w = tiles[idx][2], tiles[idx][3]
            batch_specs: list[tuple[int, int, int, int]] = []
            batch_feats: list[np.ndarray] = []
            batch_valids: list[np.ndarray] = []

            while (
                idx < num_tiles
                and len(batch_specs) < cfg.batch_size
                and tiles[idx][2] == first_h
                and tiles[idx][3] == first_w
            ):
                row_off, col_off, win_h, win_w = tiles[idx]
                idx += 1

                read_r0 = max(0, row_off - halo)
                read_c0 = max(0, col_off - halo)
                read_r1 = min(height, row_off + win_h + halo)
                read_c1 = min(width, col_off + win_w + halo)
                read_win = Window(
                    col_off=read_c0,
                    row_off=read_r0,
                    width=read_c1 - read_c0,
                    height=read_r1 - read_r0,
                )

                if preprocess_fn is None:
                    vv_raw = _mask_band_nodata(
                        ds.read(cfg.vv_band, window=read_win),
                        nodatavals[cfg.vv_band - 1],
                    )
                    vh_raw = _mask_band_nodata(
                        ds.read(cfg.vh_band, window=read_win),
                        nodatavals[cfg.vh_band - 1],
                    )
                    feat_chw, valid_hw = _default_preprocess(vv_raw, vh_raw, cfg)
                elif custom_arity == 1:
                    raw_all = ds.read(window=read_win).astype(np.float32)
                    for b_idx in range(ds.count):
                        raw_all[b_idx] = _mask_band_nodata(raw_all[b_idx], nodatavals[b_idx])
                    fallback_valid = np.all(np.isfinite(raw_all), axis=0)
                    feat_chw, valid_hw = _unpack_preprocess_result(
                        preprocess_fn(raw_all),
                        fallback_valid=fallback_valid,
                    )
                else:
                    vv_raw = _mask_band_nodata(
                        ds.read(cfg.vv_band, window=read_win),
                        nodatavals[cfg.vv_band - 1],
                    )
                    vh_raw = _mask_band_nodata(
                        ds.read(cfg.vh_band, window=read_win),
                        nodatavals[cfg.vh_band - 1],
                    )
                    fallback_valid = np.isfinite(vv_raw) & np.isfinite(vh_raw)
                    feat_chw, valid_hw = _unpack_preprocess_result(
                        preprocess_fn(vv_raw, vh_raw),
                        fallback_valid=fallback_valid,
                    )

                cr0 = row_off - read_r0
                cc0 = col_off - read_c0
                feat_crop = np.ascontiguousarray(
                    feat_chw[:, cr0 : cr0 + win_h, cc0 : cc0 + win_w],
                    dtype=np.float32,
                )
                valid_crop = np.asarray(
                    valid_hw[cr0 : cr0 + win_h, cc0 : cc0 + win_w],
                    dtype=bool,
                )

                batch_specs.append((row_off, col_off, win_h, win_w))
                batch_feats.append(feat_crop)
                batch_valids.append(valid_crop)

            batch_tensor = np.stack(batch_feats, axis=0)
            batch_probs = _normalize_predictor_output(
                predictor_fn(batch_tensor),
                batch_size=len(batch_specs),
                win_h=first_h,
                win_w=first_w,
            )

            shape_key = (first_h, first_w)
            if shape_key not in weight_cache:
                if first_h == cfg.tile_size and first_w == cfg.tile_size:
                    w2d = build_2d_window(
                        tile_size=cfg.tile_size,
                        window_type=cfg.window_type,
                        sigma_ratio=cfg.sigma_ratio,
                        min_weight=cfg.min_weight,
                    )
                else:
                    w2d = build_2d_window_for_shape(
                        win_h=first_h,
                        win_w=first_w,
                        window_type=cfg.window_type,
                        sigma_ratio=cfg.sigma_ratio,
                        min_weight=cfg.min_weight,
                    )
                weight_cache[shape_key] = w2d.astype(np.float64)

            w2d_f64 = weight_cache[shape_key]
            for b_i, (r_off, c_off, win_h, win_w) in enumerate(batch_specs):
                r_end = r_off + win_h
                c_end = c_off + win_w
                prob_sum[r_off:r_end, c_off:c_end] += (
                    batch_probs[b_i].astype(np.float64) * w2d_f64
                )
                weight_sum[r_off:r_end, c_off:c_end] += w2d_f64
                valid_acc[r_off:r_end, c_off:c_end] &= batch_valids[b_i]
                covered_acc[r_off:r_end, c_off:c_end] = True

    final_valid = valid_acc & covered_acc
    norm_prob = (prob_sum / np.maximum(weight_sum, 1e-12)).astype(np.float32)
    probability_map = np.where(
        final_valid,
        np.clip(norm_prob, 0.0, 1.0),
        np.float32(0.0),
    ).astype(np.float32)
    water_mask = ((probability_map >= float(cfg.threshold)) & final_valid).astype(np.uint8)

    if dst_mask is not None:
        mask_profile = _build_output_profile(
            height=height,
            width=width,
            crs=crs,
            transform=transform,
            dtype="uint8",
            tile_size=cfg.tile_size,
        )
        _write_array_windowed(
            dst=dst_mask,
            array_2d=water_mask,
            profile=mask_profile,
            strip_height=cfg.tile_size,
        )

    if dst_prob is not None:
        prob_profile = _build_output_profile(
            height=height,
            width=width,
            crs=crs,
            transform=transform,
            dtype="float32",
            tile_size=cfg.tile_size,
        )
        _write_array_windowed(
            dst=dst_prob,
            array_2d=probability_map,
            profile=prob_profile,
            strip_height=cfg.tile_size,
        )

    return StreamingPredictionResult(
        water_mask=water_mask,
        probability_map=probability_map,
        valid_mask=final_valid,
        crs=crs,
        transform=transform,
        tile_count=num_tiles,
    )
