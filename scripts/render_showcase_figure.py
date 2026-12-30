"""Render 300 DPI 4-panel Sentinel-1 SAR (σ⁰, λ = 5.55 cm, θ) showcase figure from real held-out test data.

Panels:
  (a) Real Sentinel-1 Dual-Pol SAR False-Color Composite (R=VV σ⁰ dB, G=VH σ⁰ dB, B=VH−VV dB)
      annotated with C-band λ = 5.55 cm, θ ≈ 36.5°, CRS, held-out test scene ID, and Panel (b) ROI.
  (b) Quantitative Speckle Suppression Comparison (Raw vs. Lee vs. Frost vs. Refined Lee 7×7 on
      linear σ⁰ intensity, displayed in dB) with measured homogeneous-clutter ENL and shoreline EPI.
  (c) Seamless 2D-Gaussian Sliding-Window Water Extraction & Georeferenced GeoJSON Polygon Overlay
      (256×256 tiles, overlap=64) with extracted flood area in km² and held-out scene IoU / F1.
  (d) Spaceborne Edge Deployment Pareto Comparison (ResNet34-UNet vs. MobileNetV3-UNet across
      PyTorch FP32, ONNX FP32, ONNX FP16, ONNX INT8 Dynamic & Static QDQ on the 90-chip test split).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio.io import MemoryFile
import requests
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from sar_infer import SENTINEL1_DEFAULT_INCIDENCE_DEG, SENTINEL1_WAVELENGTH_M  # noqa: E402
from sar_infer.deploy import SARInferenceRunner  # noqa: E402
from sar_infer.geotiff import SlidingWindowConfig, predict_geotiff_streaming  # noqa: E402
from sar_infer.models import ConfusionAccumulator  # noqa: E402
from sar_infer.physics import (  # noqa: E402
    build_dual_pol_features,
    db_to_linear,
    edge_preservation_index,
    equivalent_number_of_looks,
    frost_filter,
    lee_filter,
    linear_to_db,
    refined_lee_filter,
)


def find_best_shoreline_zoom_box(
    vv_lin: np.ndarray,
    label: np.ndarray,
    valid_mask: np.ndarray,
    crop_size: int = 136,
    stride: int = 16,
) -> tuple[int, int, np.ndarray, np.ndarray]:
    """Locate a shoreline-rich zoom window containing both homogeneous water/land and sharp edges."""
    h, w = label.shape
    best_y, best_x = (h - crop_size) // 2, (w - crop_size) // 2
    best_score = -1.0

    water_bin = (label == 1) & valid_mask
    land_bin = (label == 0) & valid_mask
    homo_water_full = ndimage.binary_erosion(water_bin, iterations=5)
    homo_land_full = ndimage.binary_erosion(land_bin, iterations=5)
    edge_band_full = (
        ndimage.binary_dilation(water_bin, iterations=2)
        ^ ndimage.binary_erosion(water_bin, iterations=2)
    ) & valid_mask

    for y0 in range(0, h - crop_size + 1, stride):
        for x0 in range(0, w - crop_size + 1, stride):
            sl = (slice(y0, y0 + crop_size), slice(x0, x0 + crop_size))
            if float(valid_mask[sl].mean()) < 0.995:
                continue
            hw_cnt = int(homo_water_full[sl].sum())
            hl_cnt = int(homo_land_full[sl].sum())
            eb_cnt = int(edge_band_full[sl].sum())
            if hw_cnt < 250 or hl_cnt < 250 or eb_cnt < 150:
                continue
            wf = float(water_bin[sl].mean())
            balance = 1.0 - abs(wf - 0.45)
            score = eb_cnt * max(balance, 0.1)
            if score > best_score:
                best_score = score
                best_y, best_x = y0, x0

    sl_best = (slice(best_y, best_y + crop_size), slice(best_x, best_x + crop_size))
    # Homogeneous ROI mask for ENL: pick largest homogeneous class interior inside zoom crop
    hw_crop = homo_water_full[sl_best]
    hl_crop = homo_land_full[sl_best]
    homo_mask = hl_crop if int(hl_crop.sum()) >= int(hw_crop.sum()) else hw_crop
    if int(homo_mask.sum()) < 64:
        homo_mask = valid_mask[sl_best]

    # Pick a compact uniform patch (24×24) inside homo_mask with lowest raw gradient to avoid texture contamination in ENL
    best_patch = np.zeros_like(homo_mask, dtype=bool)
    min_cv = 1e12
    ps = 22
    vv_crop = vv_lin[sl_best]
    for py in range(0, crop_size - ps + 1, 4):
        for px in range(0, crop_size - ps + 1, 4):
            sub_m = homo_mask[py : py + ps, px : px + ps]
            if float(sub_m.mean()) < 0.95:
                continue
            vals = vv_crop[py : py + ps, px : px + ps][sub_m]
            mu = float(np.mean(vals))
            if mu <= 1e-9:
                continue
            cv2 = float(np.var(vals)) / (mu * mu)
            if cv2 < min_cv:
                min_cv = cv2
                best_patch.fill(False)
                best_patch[py : py + ps, px : px + ps] = sub_m

    if int(best_patch.sum()) >= 100:
        homo_mask = best_patch

    edge_mask = edge_band_full[sl_best]
    if int(edge_mask.sum()) < 32:
        edge_mask = valid_mask[sl_best]
    return best_y, best_x, homo_mask, edge_mask


def geojson_rings_to_pixel_coords(
    geojson_dict: dict[str, Any],
    inv_transform: Any,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Transform georeferenced GeoJSON Polygon/MultiPolygon rings back to raster (col, row) coordinates."""
    exteriors: list[np.ndarray] = []
    holes: list[np.ndarray] = []

    def _convert_ring(coords: list[list[float]]) -> np.ndarray:
        pts = np.asarray(coords, dtype=np.float64)
        cols, rows = inv_transform * (pts[:, 0], pts[:, 1])
        return np.column_stack([cols, rows])

    for feat in geojson_dict.get("features", []):
        geom = feat.get("geometry") or {}
        gtype = geom.get("type")
        coords = geom.get("coordinates") or []
        if gtype == "Polygon" and coords:
            exteriors.append(_convert_ring(coords[0]))
            for h_ring in coords[1:]:
                holes.append(_convert_ring(h_ring))
        elif gtype == "MultiPolygon":
            for poly_coords in coords:
                if poly_coords:
                    exteriors.append(_convert_ring(poly_coords[0]))
                    for h_ring in poly_coords[1:]:
                        holes.append(_convert_ring(h_ring))
    return exteriors, holes


def render_showcase_figure(
    data_dir: Path,
    weights_dir: Path,
    benchmarks_dir: Path,
    output_png: Path,
) -> Path:
    """Render the 300 DPI 4-panel Sentinel-1 SAR pipeline showcase figure."""
    pareto_path = benchmarks_dir / "sen1floods11_pareto_benchmark.json"
    geojson_path = benchmarks_dir / "sen1floods11_test_sample_water.geojson"

    pareto_data = json.loads(pareto_path.read_text(encoding="utf-8"))
    geojson_data = json.loads(geojson_path.read_text(encoding="utf-8"))

    scene_info = pareto_data["showcase_test_scene"]
    scene_id = scene_info["scene_id"]
    s1_tif = data_dir / "S1Hand" / f"{scene_id}_S1Hand.tif"
    lbl_tif = data_dir / "LabelHand" / f"{scene_id}_LabelHand.tif"

    gcs_base = "https://storage.googleapis.com/sen1floods11/v1.1/data/flood_events/HandLabeled"
    s1_bytes: bytes | None = None
    if s1_tif.is_file() and lbl_tif.is_file():
        with rasterio.open(s1_tif) as ds_s1, rasterio.open(lbl_tif) as ds_lbl:
            vv_raw = ds_s1.read(1).astype(np.float32)
            vh_raw = ds_s1.read(2).astype(np.float32)
            lbl_gt = ds_lbl.read(1).astype(np.int64)
            bounds = ds_s1.bounds
            crs_str = str(ds_s1.crs)
            transform = ds_s1.transform
    else:
        r1 = requests.get(f"{gcs_base}/S1Hand/{scene_id}_S1Hand.tif", timeout=60)
        r1.raise_for_status()
        s1_bytes = r1.content
        r2 = requests.get(f"{gcs_base}/LabelHand/{scene_id}_LabelHand.tif", timeout=60)
        r2.raise_for_status()
        lbl_bytes = r2.content
        with MemoryFile(s1_bytes) as mf_s1, MemoryFile(lbl_bytes) as mf_lbl:
            with mf_s1.open() as ds_s1, mf_lbl.open() as ds_lbl:
                vv_raw = ds_s1.read(1).astype(np.float32)
                vh_raw = ds_s1.read(2).astype(np.float32)
                lbl_gt = ds_lbl.read(1).astype(np.int64)
                bounds = ds_s1.bounds
                crs_str = str(ds_s1.crs)
                transform = ds_s1.transform

    dual_pol = build_dual_pol_features(
        vv=vv_raw,
        vh=vh_raw,
        input_domain="auto",
        speckle_filter="none",
    )
    valid_mask = dual_pol.valid_mask
    vv_lin = db_to_linear(dual_pol.vv_db, valid_mask=valid_mask)

    # Compute full-scene linear-domain speckle filters for Panel (b) zoom crop
    vv_lee_lin = lee_filter(np.where(valid_mask, vv_lin, np.nan), window_size=7, enl_looks=4.4)
    vv_frost_lin = frost_filter(
        np.where(valid_mask, vv_lin, np.nan), window_size=7, damping=1.0, enl_looks=4.4
    )
    vv_reflee_lin = refined_lee_filter(
        np.where(valid_mask, vv_lin, np.nan), window_size=7, enl_looks=4.4
    )

    crop_sz = 136
    zy0, zx0, homo_mask, edge_mask = find_best_shoreline_zoom_box(
        vv_lin, lbl_gt, valid_mask, crop_size=crop_sz
    )
    zsl = (slice(zy0, zy0 + crop_sz), slice(zx0, zx0 + crop_sz))

    raw_crop_lin = vv_lin[zsl]
    lee_crop_lin = vv_lee_lin[zsl]
    frost_crop_lin = vv_frost_lin[zsl]
    reflee_crop_lin = vv_reflee_lin[zsl]

    speckle_panels = [
        (
            "Raw Sentinel-1 σ⁰_VV",
            dual_pol.vv_db[zsl],
            equivalent_number_of_looks(raw_crop_lin, mask=homo_mask),
            1.000,
        ),
        (
            "Lee MMSE Filter (7×7)",
            linear_to_db(lee_crop_lin)[0],
            equivalent_number_of_looks(lee_crop_lin, mask=homo_mask),
            edge_preservation_index(raw_crop_lin, lee_crop_lin, mask=edge_mask),
        ),
        (
            "Frost Damped Filter (7×7)",
            linear_to_db(frost_crop_lin)[0],
            equivalent_number_of_looks(frost_crop_lin, mask=homo_mask),
            edge_preservation_index(raw_crop_lin, frost_crop_lin, mask=edge_mask),
        ),
        (
            "Refined Lee Directional (7×7)",
            linear_to_db(reflee_crop_lin)[0],
            equivalent_number_of_looks(reflee_crop_lin, mask=homo_mask),
            edge_preservation_index(raw_crop_lin, reflee_crop_lin, mask=edge_mask),
        ),
    ]

    # Run seamless 2D-Gaussian sliding-window prediction on the real GeoTIFF via MobileNetV3-UNet ONNX
    onnx_model_path = weights_dir / "mobilenetv3_unet_fp32.onnx"
    if not onnx_model_path.is_file():
        onnx_model_path = weights_dir / "mobilenetv3_unet_sen1floods11.pt"
    runner = SARInferenceRunner(onnx_model_path, backend="auto", device="cpu")
    stream_cfg = SlidingWindowConfig(
        tile_size=256,
        overlap=64,
        window_type="gaussian",
        threshold=0.5,
        input_domain="auto",
        speckle_filter="none",
    )
    if s1_bytes is not None:
        with MemoryFile(s1_bytes) as mf_stream:
            stream_res = predict_geotiff_streaming(mf_stream, predictor_fn=runner, cfg=stream_cfg)
    else:
        stream_res = predict_geotiff_streaming(s1_tif, predictor_fn=runner, cfg=stream_cfg)
    scene_acc = ConfusionAccumulator(ignore_index=-1)
    scene_acc.update(stream_res.water_mask, np.where(valid_mask, lbl_gt, -1))
    scene_m = scene_acc.compute()

    exteriors_px, holes_px = geojson_rings_to_pixel_coords(geojson_data, ~transform)
    wavelength_cm = SENTINEL1_WAVELENGTH_M * 100.0

    # Configure crisp publication typography
    plt.rcParams.update(
        {
            "font.sans-serif": ["DejaVu Sans", "Arial"],
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.85,
            "xtick.color": "#334155",
            "ytick.color": "#334155",
        }
    )

    fig = plt.figure(figsize=(15.6, 11.5), dpi=300, facecolor="white")
    fig.suptitle(
        f"Sentinel-1 C-Band SAR (λ = {wavelength_cm:.2f} cm, θ ≈ {SENTINEL1_DEFAULT_INCIDENCE_DEG:.1f}°) "
        "Physical Calibration (σ⁰), Speckle Suppression, Seamless GeoTIFF Segmentation & Edge ONNX Quantization",
        fontsize=12.0,
        fontweight="bold",
        color="#0F172A",
        y=0.980,
    )

    outer_gs = gridspec.GridSpec(
        2,
        2,
        figure=fig,
        left=0.050,
        right=0.942,
        bottom=0.082,
        top=0.922,
        wspace=0.19,
        hspace=0.26,
        width_ratios=[1.0, 1.15],
    )

    # -----------------------------------------------------------------------
    # Panel (a): Real Dual-Pol SAR Composite (VV_dB, VH_dB, VH - VV dB)
    # -----------------------------------------------------------------------
    ax_a = fig.add_subplot(outer_gs[0, 0])
    extent_geo = [bounds.left, bounds.right, bounds.bottom, bounds.top]
    # Gentle gamma lift (0.9) on normalized [0,1] RGB composite for crisp land/water print contrast
    rgb_disp = np.clip(np.power(dual_pol.rgb_composite, 0.90), 0.0, 1.0)
    ax_a.imshow(rgb_disp, extent=extent_geo, aspect="auto", interpolation="nearest")

    # Draw Panel (b) zoom ROI rectangle in geographic coordinates
    x_min_roi, y_max_roi = transform * (zx0, zy0)
    x_max_roi, y_min_roi = transform * (zx0 + crop_sz, zy0 + crop_sz)
    roi_rect = mpatches.Rectangle(
        (x_min_roi, y_min_roi),
        x_max_roi - x_min_roi,
        y_max_roi - y_min_roi,
        linewidth=1.6,
        edgecolor="#FACC15",
        facecolor="none",
        linestyle="--",
    )
    ax_a.add_patch(roi_rect)
    ax_a.text(
        x_min_roi,
        y_max_roi + 0.0015 * abs(bounds.top - bounds.bottom),
        "Panel (b) ROI",
        color="#FEF08A",
        fontsize=7.8,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.18", "facecolor": "#0F172A", "alpha": 0.78, "edgecolor": "#FACC15", "lw": 0.7},
    )

    ax_a.set_title(
        f"(a) Real Sentinel-1 Dual-Pol σ⁰ Composite ({scene_id}, Test Split)",
        fontsize=10.5,
        fontweight="bold",
        loc="left",
        color="#0F172A",
        pad=14,
    )
    ax_a.set_xlabel(f"Longitude (°E, {crs_str})", fontsize=8.8)
    ax_a.set_ylabel(f"Latitude (°N, {crs_str})", fontsize=8.8)
    ax_a.tick_params(labelsize=8.0)
    ax_a.xaxis.set_major_locator(plt.MaxNLocator(4))
    ax_a.yaxis.set_major_locator(plt.MaxNLocator(4))

    info_a = (
        f"R: σ⁰_VV ∈ [-25, 0] dB\n"
        f"G: σ⁰_VH ∈ [-32.5, -5] dB\n"
        f"B: σ⁰_VH − σ⁰_VV ∈ [-15, 0] dB\n"
        f"C-band λ = {wavelength_cm:.2f} cm | 512×512 px"
    )
    ax_a.text(
        0.025,
        0.03,
        info_a,
        transform=ax_a.transAxes,
        fontsize=7.7,
        color="#F8FAFC",
        verticalalignment="bottom",
        bbox={"boxstyle": "round,pad=0.32", "facecolor": "#0F172A", "alpha": 0.82, "edgecolor": "#475569", "lw": 0.7},
    )

    # -----------------------------------------------------------------------
    # Panel (b): Speckle Suppression Quantitative Comparison (2×2 sub-grid)
    # -----------------------------------------------------------------------
    gs_b = gridspec.GridSpecFromSubplotSpec(
        2,
        3,
        subplot_spec=outer_gs[0, 1],
        width_ratios=[1.0, 1.0, 0.045],
        wspace=0.08,
        hspace=0.18,
    )
    # Header label spanning Panel (b) positioned cleanly above sub-panel titles
    ax_b_header = fig.add_subplot(outer_gs[0, 1])
    ax_b_header.axis("off")
    ax_b_header.set_title(
        "(b) Linear-Domain σ⁰ Speckle Suppression & Shoreline EPI (Zoom ROI)",
        fontsize=10.5,
        fontweight="bold",
        loc="left",
        color="#0F172A",
        pad=18,
    )

    im_b = None
    for idx, (sub_title, db_arr, enl_val, epi_val) in enumerate(speckle_panels):
        r_i, c_i = divmod(idx, 2)
        ax_sub = fig.add_subplot(gs_b[r_i, c_i])
        im_b = ax_sub.imshow(
            db_arr,
            cmap="cividis",
            vmin=-24.0,
            vmax=-2.0,
            interpolation="nearest",
        )
        ax_sub.set_title(sub_title, fontsize=8.6, fontweight="bold", color="#1E293B", pad=3)
        ax_sub.set_xticks([])
        ax_sub.set_yticks([])
        badge = f"ENL = {enl_val:.1f}  |  EPI = {epi_val:.3f}"
        ax_sub.text(
            0.035,
            0.045,
            badge,
            transform=ax_sub.transAxes,
            fontsize=7.6,
            fontweight="bold",
            color="#F8FAFC",
            bbox={
                "boxstyle": "round,pad=0.24",
                "facecolor": "#0F172A",
                "alpha": 0.84,
                "edgecolor": "#38BDF8" if idx == 3 else "#64748B",
                "lw": 0.8,
            },
        )

    cax_b = fig.add_subplot(gs_b[:, 2])
    cb_b = fig.colorbar(im_b, cax=cax_b)
    cb_b.set_label("Backscatter σ⁰_VV (dB)", fontsize=8.5, color="#1E293B")
    cb_b.ax.tick_params(labelsize=7.8)

    # -----------------------------------------------------------------------
    # Panel (c): Seamless Gaussian Sliding-Window Water Mask & GeoJSON Vectors
    # -----------------------------------------------------------------------
    ax_c = fig.add_subplot(outer_gs[1, 0])
    ax_c.imshow(
        dual_pol.vv_db,
        cmap="gray",
        vmin=-25.0,
        vmax=0.0,
        interpolation="nearest",
    )

    # Semi-transparent segmentation agreement overlay: TP (cyan), FP (coral), FN (amber)
    h_img, w_img = dual_pol.vv_db.shape
    overlay_rgba = np.zeros((h_img, w_img, 4), dtype=np.float32)
    gt_valid = valid_mask & (lbl_gt >= 0)
    pred_w = stream_res.water_mask == 1
    gt_w = (lbl_gt == 1) & gt_valid

    tp_mask = pred_w & gt_w
    fp_mask = pred_w & (~gt_w) & gt_valid
    fn_mask = (~pred_w) & gt_w

    overlay_rgba[tp_mask] = [0.06, 0.71, 0.96, 0.36]  # Cyan-blue true flood water
    overlay_rgba[fp_mask] = [0.96, 0.25, 0.37, 0.55]  # Rose-red false positive
    overlay_rgba[fn_mask] = [0.66, 0.33, 0.97, 0.55]  # Violet false negative
    ax_c.imshow(overlay_rgba, interpolation="nearest")

    for ring in exteriors_px:
        ax_c.plot(ring[:, 0], ring[:, 1], color="#FACC15", linewidth=0.95, alpha=0.95)
    for h_ring in holes_px:
        ax_c.plot(h_ring[:, 0], h_ring[:, 1], color="#22D3EE", linewidth=0.7, linestyle=":", alpha=0.9)

    # Draw subtle 256×256 sliding-window tile grid guide lines (stride=192)
    for g_coord in (192, 256, 320):
        ax_c.axhline(g_coord, color="#94A3B8", linestyle=":", linewidth=0.45, alpha=0.45)
        ax_c.axvline(g_coord, color="#94A3B8", linestyle=":", linewidth=0.45, alpha=0.45)

    ax_c.set_xlim(0, w_img - 1)
    ax_c.set_ylim(h_img - 1, 0)
    ax_c.set_title(
        f"(c) Seamless Gaussian Sliding-Window & GeoJSON Polygons ({crs_str})",
        fontsize=10.5,
        fontweight="bold",
        loc="left",
        color="#0F172A",
        pad=18,
    )
    ax_c.set_xlabel("Swath Range Pixel X (tile=256, overlap=64, 2D Gaussian)", fontsize=8.8)
    ax_c.set_ylabel("Swath Azimuth Pixel Y", fontsize=8.8)
    ax_c.tick_params(labelsize=8.0)

    gj_sum = geojson_data["summary"]
    stats_c = (
        f"MobileNetV3-UNet ONNX | {stream_res.tile_count} Tiles Blended\n"
        f"Scene Water IoU: {scene_m['water_iou']*100:.1f}%  |  F1: {scene_m['water_f1']*100:.1f}%\n"
        f"GeoJSON Polygons: {gj_sum['polygon_count']} (filtered {gj_sum['filtered_speckle_count']} speckles)\n"
        f"Total Flood Area: {gj_sum['total_water_area_km2']:.2f} km²"
    )
    ax_c.text(
        0.025,
        0.03,
        stats_c,
        transform=ax_c.transAxes,
        fontsize=7.7,
        color="#F8FAFC",
        verticalalignment="bottom",
        bbox={"boxstyle": "round,pad=0.32", "facecolor": "#0F172A", "alpha": 0.85, "edgecolor": "#38BDF8", "lw": 0.8},
    )

    legend_handles_c = [
        mpatches.Patch(facecolor="#0EB5F5", alpha=0.65, label="Extracted Water (TP)"),
        plt.Line2D([0], [0], color="#FACC15", lw=1.4, label="GeoJSON Boundary"),
        mpatches.Patch(facecolor="#F43F5E", alpha=0.75, label="False Pos."),
        mpatches.Patch(facecolor="#A855F7", alpha=0.75, label="False Neg."),
    ]
    ax_c.legend(
        handles=legend_handles_c,
        loc="upper right",
        fontsize=7.3,
        ncol=2,
        framealpha=0.90,
        facecolor="#0F172A",
        edgecolor="#475569",
        labelcolor="#F8FAFC",
    )

    # -----------------------------------------------------------------------
    # Panel (d): Spaceborne Edge Deployment Pareto Comparison (Shared-Row 1×2)
    # -----------------------------------------------------------------------
    gs_d = gridspec.GridSpecFromSubplotSpec(
        1,
        2,
        subplot_spec=outer_gs[1, 1],
        width_ratios=[1.05, 1.05],
        wspace=0.14,
    )
    ax_d_header = fig.add_subplot(outer_gs[1, 1])
    ax_d_header.axis("off")

    eval_proto = pareto_data.get("evaluation_protocol", {})
    gpu_hw = eval_proto.get("cuda_gpu_hardware") or "CUDA GPU"
    gpu_short = (
        "RTX 4050"
        if "4050" in gpu_hw
        else ("Tesla T4" if "T4" in gpu_hw else gpu_hw.split()[-1])
    )
    ax_d_header.set_title(
        "(d) Held-Out Test Split (90 Chips) Edge ONNX Quantization Pareto",
        fontsize=10.5,
        fontweight="bold",
        loc="left",
        color="#0F172A",
        pad=24,
    )

    rows = pareto_data["pareto_table"]
    short_labels = {
        "resnet34_unet_pytorch_fp32": "ResNet34-UNet\nPyTorch FP32",
        "resnet34_unet_onnx_fp32": "ResNet34-UNet\nONNX FP32",
        "mobilenetv3_unet_pytorch_fp32": "MobileNetV3-UNet\nPyTorch FP32",
        "mobilenetv3_unet_onnx_fp32": "MobileNetV3-UNet\nONNX FP32",
        "mobilenetv3_unet_onnx_fp16": "MobileNetV3-UNet\nONNX FP16",
        "mobilenetv3_unet_onnx_int8_dynamic": "MobileNetV3-UNet\nONNX INT8 Dyn",
        "mobilenetv3_unet_onnx_int8_static": "MobileNetV3-UNet\nONNX INT8 QDQ",
    }
    row_colors = {
        "resnet34_unet_pytorch_fp32": "#64748B",
        "resnet34_unet_onnx_fp32": "#475569",
        "mobilenetv3_unet_pytorch_fp32": "#3B82F6",
        "mobilenetv3_unet_onnx_fp32": "#0284C7",
        "mobilenetv3_unet_onnx_fp16": "#0D9488",
        "mobilenetv3_unet_onnx_int8_dynamic": "#16A34A",
        "mobilenetv3_unet_onnx_int8_static": "#059669",
    }

    y_pos = np.arange(len(rows))
    y_labels = [short_labels.get(r["variant_id"], r["display_name"]) for r in rows]
    sizes_mb = [float(r["model_size_mb"]) for r in rows]
    cpu_ms = [float(r["cpu_latency_512x512_median_ms"]) for r in rows]
    gpu_ms = [r.get("gpu_latency_512x512_median_ms") for r in rows]
    ious_pct = [float(r["water_iou"]) * 100.0 for r in rows]
    f1s_pct = [float(r["water_f1"]) * 100.0 for r in rows]
    colors = [row_colors.get(r["variant_id"], "#2563EB") for r in rows]

    # Sub-panel d1: Footprint (MB, log scale) + 2-line Latency annotation (zero spine overflow)
    ax_d1 = fig.add_subplot(gs_d[0, 0])
    bars_sz = ax_d1.barh(y_pos, sizes_mb, height=0.62, color=colors, alpha=0.88, edgecolor="#1E293B", lw=0.6)
    ax_d1.set_xscale("log")
    ax_d1.set_yticks(y_pos)
    ax_d1.set_yticklabels(y_labels, fontsize=7.5, fontweight="bold", color="#1E293B")
    ax_d1.invert_yaxis()
    max_sz = max(sizes_mb)
    ax_d1.set_xlim(0.5, max_sz * 850.0)
    ax_d1.set_xlabel("Model Size (MB, log) & 512² Latency", fontsize=8.3)
    ax_d1.tick_params(axis="x", labelsize=7.6)
    ax_d1.grid(True, axis="x", linestyle="--", linewidth=0.4, alpha=0.55)

    for idx, bar in enumerate(bars_sz):
        sz = sizes_mb[idx]
        c_lat = cpu_ms[idx]
        g_lat = gpu_ms[idx]
        if g_lat is not None:
            txt = f"{sz:.2f} MB\n{c_lat:.0f}ms CPU | {g_lat:.1f}ms {gpu_short}"
        else:
            txt = f"{sz:.2f} MB\n{c_lat:.0f}ms Edge CPU"
        ax_d1.text(
            sz * 1.14,
            bar.get_y() + bar.get_height() / 2.0,
            txt,
            va="center",
            ha="left",
            fontsize=6.5,
            linespacing=1.15,
            color="#0F172A",
            fontweight="bold",
        )

    # Sub-panel d2: Held-out 90-chip Test Water IoU (%) and Water F1 (%)
    ax_d2 = fig.add_subplot(gs_d[0, 1])
    bar_h = 0.30
    ax_d2.barh(
        y_pos - bar_h / 2.0,
        ious_pct,
        height=bar_h,
        color="#0284C7",
        alpha=0.92,
        label="Water IoU (%)",
    )
    ax_d2.barh(
        y_pos + bar_h / 2.0,
        f1s_pct,
        height=bar_h,
        color="#10B981",
        alpha=0.90,
        label="Water F1 (%)",
    )
    ax_d2.set_yticks(y_pos)
    ax_d2.set_yticklabels([])
    ax_d2.invert_yaxis()
    min_metric = max(0.0, min(ious_pct) - 12.0)
    ax_d2.set_xlim(min_metric, 96.0)
    ax_d2.set_xlabel("90-Chip Test Accuracy (%)", fontsize=8.3)
    ax_d2.tick_params(axis="x", labelsize=7.6)
    ax_d2.grid(True, axis="x", linestyle="--", linewidth=0.4, alpha=0.55)

    for idx in range(len(rows)):
        ax_d2.text(
            ious_pct[idx] + 0.6,
            y_pos[idx] - bar_h / 2.0,
            f"{ious_pct[idx]:.1f}%",
            va="center",
            ha="left",
            fontsize=6.9,
            color="#0369A1",
            fontweight="bold",
        )
        ax_d2.text(
            f1s_pct[idx] + 0.6,
            y_pos[idx] + bar_h / 2.0,
            f"{f1s_pct[idx]:.1f}%",
            va="center",
            ha="left",
            fontsize=6.9,
            color="#047857",
            fontweight="bold",
        )

    ax_d2.legend(
        loc="lower right",
        bbox_to_anchor=(1.0, 1.008),
        ncol=2,
        fontsize=7.1,
        framealpha=0.92,
        edgecolor="#CBD5E1",
        columnspacing=0.9,
        handlelength=1.3,
    )

    hl = pareto_data.get("key_highlights", {})
    footer_note = (
        f"Highlights: {hl.get('parameter_reduction_ratio', 0):.1f}× fewer params & "
        f"{hl.get('size_reduction_resnet_fp32_to_mbv3_int8_x', 0):.1f}× smaller footprint "
        f"(ResNet34 FP32 → MobileNetV3 INT8 QDQ, ΔIoU = {hl.get('mbv3_int8_static_iou_delta_vs_fp32_pct_pts', 0):+.2f}% pts) | "
        f"Cloud ORT CPU: {eval_proto.get('edge_cpu_hardware', 'Intel Xeon')} ({eval_proto.get('edge_cpu_threads', 2)}T)"
    )
    fig.text(
        0.5,
        0.012,
        footer_note,
        ha="center",
        va="bottom",
        fontsize=8.1,
        color="#334155",
        style="italic",
    )

    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, dpi=300)
    plt.close(fig)
    print(
        f"[FIGURE] Rendered 300 DPI showcase -> {output_png} "
        f"({output_png.stat().st_size / 1024:.1f} KB)",
        flush=True,
    )
    return output_png


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Render 300 DPI 4-panel Sentinel-1 SAR (σ⁰, λ = 5.55 cm) showcase figure."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=ROOT / "data" / "sen1floods11",
    )
    parser.add_argument(
        "--weights-dir",
        type=Path,
        default=ROOT / "weights",
    )
    parser.add_argument(
        "--benchmarks-dir",
        type=Path,
        default=ROOT / "benchmarks",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "assets" / "sentinel1_sar_pipeline_showcase.png",
    )
    args = parser.parse_args()
    render_showcase_figure(
        data_dir=args.data_dir,
        weights_dir=args.weights_dir,
        benchmarks_dir=args.benchmarks_dir,
        output_png=args.output,
    )


if __name__ == "__main__":
    main()
