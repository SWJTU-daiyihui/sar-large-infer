"""End-to-end Sentinel-1 SAR (σ⁰, λ = 5.55 cm, θ) training, ONNX FP16/INT8 Pareto benchmark, and GeoJSON export.

Trains standard ground-segment ``ResNet34UNet`` and spaceborne lightweight ``MobileNetV3UNet``
backbones on the official public ``Sen1Floods11 v1.1 HandLabeled`` dual-polarization (VV, VH)
flood segmentation dataset with strict train/val/test split isolation (252 / 89 / 90 chips,
zero scene overlap). Exports PyTorch checkpoints and ONNX (FP32, FP16, INT8 Dynamic, and
INT8 Static QDQ calibrated strictly on validation tiles), benchmarks accuracy, numerical
parity, model size, and single-scene (512×512) latency across CUDA GPU and Edge/Cloud CPU
execution providers, and extracts CRS-preserving GeoJSON flood polygons on a held-out test scene.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
import math
import os
from pathlib import Path
import platform
import random
import ssl
import subprocess
import sys
import time
from typing import Any
import urllib.request

import numpy as np
import rasterio
import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from sar_infer import (  # noqa: E402
    SENTINEL1_CENTER_FREQ_HZ,
    SENTINEL1_DEFAULT_INCIDENCE_DEG,
    SENTINEL1_WAVELENGTH_M,
)
from sar_infer.deploy import (  # noqa: E402
    SARInferenceRunner,
    convert_onnx_to_fp16,
    export_model_to_onnx,
    quantize_onnx_dynamic_int8,
    quantize_onnx_static_int8,
)
from sar_infer.geotiff import (  # noqa: E402
    SlidingWindowConfig,
    predict_geotiff_streaming,
    vectorize_water_mask,
)
from sar_infer.models import (  # noqa: E402
    ConfusionAccumulator,
    MobileNetV3UNet,
    ResNet34UNet,
    SARWaterLoss,
    count_parameters,
    load_checkpoint,
    save_checkpoint,
)
from sar_infer.physics import build_dual_pol_features  # noqa: E402

GCS_HTTP_BASE = "https://storage.googleapis.com/sen1floods11/v1.1"
SPLIT_CSV_NAMES = {
    "train": "flood_train_data.csv",
    "val": "flood_valid_data.csv",
    "test": "flood_test_data.csv",
}


def set_global_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible training & calibration."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_cpu_name() -> str:
    """Query human-readable CPU model string across Linux and Windows."""
    if Path("/proc/cpuinfo").is_file():
        try:
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
                if "model name" in line:
                    return line.split(":", 1)[1].strip()
        except Exception:
            pass
    return platform.processor() or platform.machine() or "x86_64 CPU"


def _build_url_opener() -> urllib.request.OpenerDirector:
    handlers: list[Any] = []
    try:
        import certifi

        ctx = ssl.create_default_context(cafile=certifi.where())
        handlers.append(urllib.request.HTTPSHandler(context=ctx))
    except ImportError:
        pass
    proxy = os.environ.get("HTTPS_PROXY") or os.environ.get("HTTP_PROXY")
    if proxy:
        handlers.append(urllib.request.ProxyHandler({"https": proxy, "http": proxy}))
    return urllib.request.build_opener(*handlers)


def ensure_sen1floods11_handlabeled(data_dir: Path) -> dict[str, Any]:
    """Ensure official Sen1Floods11 v1.1 HandLabeled splits exist and verify 0-overlap isolation."""
    splits_dir = data_dir / "splits"
    s1_dir = data_dir / "S1Hand"
    lbl_dir = data_dir / "LabelHand"
    for d in (splits_dir, s1_dir, lbl_dir):
        d.mkdir(parents=True, exist_ok=True)

    opener = _build_url_opener()

    def _download(url: str, dst: Path) -> None:
        if dst.is_file() and dst.stat().st_size > 100:
            return
        tmp = dst.with_suffix(dst.suffix + ".part")
        last_err: Exception | None = None
        for attempt in range(4):
            try:
                req = urllib.request.Request(
                    url, headers={"User-Agent": "sar-infer-benchmark/0.1"}
                )
                with opener.open(req, timeout=45) as resp, open(tmp, "wb") as f:
                    f.write(resp.read())
                tmp.replace(dst)
                return
            except Exception as exc:
                last_err = exc
                time.sleep(0.5 * (attempt + 1))
        raise RuntimeError(f"Failed downloading {url}: {last_err}")

    for fname in SPLIT_CSV_NAMES.values():
        dst_csv = splits_dir / fname
        if not dst_csv.is_file():
            try:
                _download(f"{GCS_HTTP_BASE}/splits/flood_handlabeled/{fname}", dst_csv)
            except Exception:
                subprocess.run(
                    [
                        "gsutil",
                        "cp",
                        f"gs://sen1floods11/v1.1/splits/flood_handlabeled/{fname}",
                        str(dst_csv),
                    ],
                    check=True,
                )

    splits: dict[str, list[tuple[str, str]]] = {}
    for split_name, fname in SPLIT_CSV_NAMES.items():
        pairs: list[tuple[str, str]] = []
        with open(splits_dir / fname, "r", encoding="utf-8") as f:
            for row in csv.reader(f):
                if row and len(row) >= 2 and row[0].strip().endswith(".tif"):
                    pairs.append((Path(row[0].strip()).name, Path(row[1].strip()).name))
        splits[split_name] = pairs

    train_ids = {p[0] for p in splits["train"]}
    val_ids = {p[0] for p in splits["val"]}
    test_ids = {p[0] for p in splits["test"]}

    overlap_tv = len(train_ids & val_ids)
    overlap_tt = len(train_ids & test_ids)
    overlap_vt = len(val_ids & test_ids)
    if overlap_tv != 0 or overlap_tt != 0 or overlap_vt != 0:
        raise AssertionError(
            f"Split leakage detected! train&val={overlap_tv}, train&test={overlap_tt}, val&test={overlap_vt}"
        )

    missing_tasks: list[tuple[str, Path]] = []
    for pairs in splits.values():
        for s1_name, lbl_name in pairs:
            s1_dst = s1_dir / s1_name
            lbl_dst = lbl_dir / lbl_name
            if not (s1_dst.is_file() and s1_dst.stat().st_size > 100):
                missing_tasks.append(
                    (f"{GCS_HTTP_BASE}/data/flood_events/HandLabeled/S1Hand/{s1_name}", s1_dst)
                )
            if not (lbl_dst.is_file() and lbl_dst.stat().st_size > 100):
                missing_tasks.append(
                    (
                        f"{GCS_HTTP_BASE}/data/flood_events/HandLabeled/LabelHand/{lbl_name}",
                        lbl_dst,
                    )
                )

    if missing_tasks:
        print(f"[Sen1Floods11] Downloading {len(missing_tasks)} missing GeoTIFFs...", flush=True)
        with ThreadPoolExecutor(max_workers=16) as pool:
            futs = [pool.submit(_download, url, dst) for url, dst in missing_tasks]
            for idx, fut in enumerate(as_completed(futs), start=1):
                fut.result()
                if idx % 150 == 0 or idx == len(missing_tasks):
                    print(f"[Sen1Floods11] {idx}/{len(missing_tasks)} downloaded", flush=True)

    return {
        "splits": splits,
        "audit": {
            "dataset": "Sen1Floods11 v1.1 HandLabeled (Sentinel-1 IW Dual-Pol VV/VH σ⁰)",
            "radar_band": "C-band",
            "center_frequency_ghz": round(SENTINEL1_CENTER_FREQ_HZ / 1e9, 3),
            "wavelength_cm": round(SENTINEL1_WAVELENGTH_M * 100.0, 2),
            "nominal_incidence_angle_theta_deg": SENTINEL1_DEFAULT_INCIDENCE_DEG,
            "source_bucket": "gs://sen1floods11/v1.1/data/flood_events/HandLabeled",
            "chip_resolution_px": [512, 512],
            "train_chips": len(splits["train"]),
            "val_chips": len(splits["val"]),
            "test_chips": len(splits["test"]),
            "total_chips": len(splits["train"]) + len(splits["val"]) + len(splits["test"]),
            "train_val_overlap": overlap_tv,
            "train_test_overlap": overlap_tt,
            "val_test_overlap": overlap_vt,
        },
    }


def load_split_tensors(
    data_dir: Path,
    pairs: list[tuple[str, str]],
    speckle_filter: str = "none",
) -> list[dict[str, Any]]:
    """Precompute calibrated 3-channel dual-pol SAR features ``[VV, VH, VH-VV]`` for a split."""
    s1_dir = data_dir / "S1Hand"
    lbl_dir = data_dir / "LabelHand"
    items: list[dict[str, Any]] = []

    for s1_name, lbl_name in pairs:
        s1_path = s1_dir / s1_name
        lbl_path = lbl_dir / lbl_name
        with rasterio.open(s1_path) as ds_s1, rasterio.open(lbl_path) as ds_lbl:
            vv = ds_s1.read(1).astype(np.float32)
            vh = ds_s1.read(2).astype(np.float32)
            lbl = ds_lbl.read(1).astype(np.int64)
            crs_str = str(ds_s1.crs)

        feats = build_dual_pol_features(
            vv=vv,
            vh=vh,
            input_domain="auto",
            speckle_filter=speckle_filter,
        )
        clean_lbl = np.where(feats.valid_mask & (lbl >= 0), lbl, -1).astype(np.int64)
        water_ys, water_xs = np.nonzero(clean_lbl == 1)

        items.append(
            {
                "scene_id": Path(s1_name).stem.replace("_S1Hand", ""),
                "s1_path": s1_path,
                "lbl_path": lbl_path,
                "crs": crs_str,
                "features": np.ascontiguousarray(feats.stacked_features, dtype=np.float32),
                "label": clean_lbl,
                "water_ys": water_ys.astype(np.int32),
                "water_xs": water_xs.astype(np.int32),
                "valid_fraction": float((clean_lbl != -1).mean()),
                "water_fraction": float(
                    (clean_lbl[clean_lbl != -1] == 1).mean()
                    if np.any(clean_lbl != -1)
                    else 0.0
                ),
            }
        )
    return items


class RandomCropSARDataset(torch.utils.data.Dataset):
    """Random 256×256 crop + dihedral D4 flip/rotation dataset over preloaded 512×512 SAR chips."""

    def __init__(
        self,
        items: list[dict[str, Any]],
        crop_size: int = 256,
        crops_per_chip: int = 4,
        water_focus_prob: float = 0.5,
    ) -> None:
        self.items = items
        self.crop_size = int(crop_size)
        self.crops_per_chip = int(crops_per_chip)
        self.water_focus_prob = float(water_focus_prob)

    def __len__(self) -> int:
        return len(self.items) * self.crops_per_chip

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        item = self.items[index % len(self.items)]
        feat: np.ndarray = item["features"]  # (3, H, W)
        lbl: np.ndarray = item["label"]  # (H, W)
        _, h, w = feat.shape
        cs = self.crop_size

        wys: np.ndarray = item["water_ys"]
        wxs: np.ndarray = item["water_xs"]
        if wys.size > 0 and random.random() < self.water_focus_prob:
            pick = random.randrange(wys.size)
            cy, cx = int(wys[pick]), int(wxs[pick])
            jitter_y = random.randint(-cs // 3, cs // 3)
            jitter_x = random.randint(-cs // 3, cs // 3)
            y0 = min(max(0, cy - cs // 2 + jitter_y), h - cs)
            x0 = min(max(0, cx - cs // 2 + jitter_x), w - cs)
        else:
            y0 = random.randint(0, h - cs)
            x0 = random.randint(0, w - cs)

        f_crop = feat[:, y0 : y0 + cs, x0 : x0 + cs]
        l_crop = lbl[y0 : y0 + cs, x0 : x0 + cs]

        # Dihedral D4 geometric augmentations (valid for nadir/slant-range geocoded SAR chips)
        if random.random() < 0.5:
            f_crop = f_crop[:, :, ::-1]
            l_crop = l_crop[:, ::-1]
        if random.random() < 0.5:
            f_crop = f_crop[:, ::-1, :]
            l_crop = l_crop[::-1, :]
        rot_k = random.randint(0, 3)
        if rot_k > 0:
            f_crop = np.rot90(f_crop, k=rot_k, axes=(1, 2))
            l_crop = np.rot90(l_crop, k=rot_k, axes=(0, 1))

        return (
            torch.from_numpy(np.ascontiguousarray(f_crop, dtype=np.float32)),
            torch.from_numpy(np.ascontiguousarray(l_crop, dtype=np.int64)),
        )


def evaluate_pytorch_split(
    model: torch.nn.Module,
    items: list[dict[str, Any]],
    criterion: SARWaterLoss,
    device: torch.device,
    batch_size: int = 8,
    use_amp: bool = False,
) -> dict[str, float]:
    """Evaluate a PyTorch model across full 512×512 chips in ``items``."""
    model.eval()
    acc = ConfusionAccumulator(ignore_index=-1)
    total_loss = 0.0
    num_batches = 0

    with torch.no_grad():
        for start in range(0, len(items), batch_size):
            chunk = items[start : start + batch_size]
            x_np = np.stack([c["features"] for c in chunk], axis=0)
            y_np = np.stack([c["label"] for c in chunk], axis=0)
            x_t = torch.from_numpy(x_np).to(device, non_blocking=True)
            y_t = torch.from_numpy(y_np).to(device, non_blocking=True)

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(x_t)
                loss = criterion(logits, y_t)

            total_loss += float(loss.item())
            num_batches += 1
            acc.update(logits.float(), y_t)

    metrics = acc.compute()
    metrics["loss"] = total_loss / max(num_batches, 1)
    return metrics


def train_single_architecture(
    arch: str,
    model: torch.nn.Module,
    train_items: list[dict[str, Any]],
    val_items: list[dict[str, Any]],
    ckpt_path: Path,
    device: torch.device,
    epochs: int = 40,
    batch_size: int = 16,
    crops_per_chip: int = 4,
    lr: float = 1e-3,
    seed: int = 42,
) -> dict[str, Any]:
    """Train ``model`` on ``train_items`` and save checkpoint with highest ``val`` ``water_iou``."""
    set_global_seed(seed)
    model = model.to(device)
    use_amp = device.type == "cuda"

    dataset = RandomCropSARDataset(
        train_items,
        crop_size=256,
        crops_per_chip=crops_per_chip,
        water_focus_prob=0.5,
    )
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    criterion = SARWaterLoss(ce_weight=0.5, dice_weight=0.5, water_pos_weight=1.5, ignore_index=-1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=1e-5
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    params_count = count_parameters(model)
    best_val_iou = -1.0
    best_epoch = 0
    best_val_metrics: dict[str, float] = {}
    history: list[dict[str, Any]] = []

    print(
        f"\n[TRAIN] Starting {arch} ({params_count:,} params) on {device} "
        f"for {epochs} epochs (AMP={use_amp})...",
        flush=True,
    )
    t_train_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        running_loss = 0.0
        steps = 0

        for x_t, y_t in loader:
            x_t = x_t.to(device, non_blocking=True)
            y_t = y_t.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(x_t)
                loss = criterion(logits, y_t)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            scaler.step(optimizer)
            scaler.update()

            running_loss += float(loss.item())
            steps += 1

        current_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step()

        train_loss = running_loss / max(steps, 1)
        val_metrics = evaluate_pytorch_split(
            model, val_items, criterion, device=device, batch_size=8, use_amp=False
        )
        ep_sec = time.perf_counter() - t0

        row = {
            "epoch": epoch,
            "lr": round(current_lr, 7),
            "train_loss": round(train_loss, 5),
            "val_loss": round(val_metrics["loss"], 5),
            "val_water_iou": round(val_metrics["water_iou"], 5),
            "val_water_f1": round(val_metrics["water_f1"], 5),
            "val_water_precision": round(val_metrics["water_precision"], 5),
            "val_water_recall": round(val_metrics["water_recall"], 5),
            "val_miou": round(val_metrics["miou"], 5),
            "val_oa": round(val_metrics["oa"], 5),
            "epoch_time_s": round(ep_sec, 2),
        }
        history.append(row)

        if val_metrics["water_iou"] > best_val_iou:
            best_val_iou = float(val_metrics["water_iou"])
            best_epoch = epoch
            best_val_metrics = dict(val_metrics)
            save_checkpoint(
                ckpt_path,
                model,
                arch=arch,
                extra={
                    "dataset": "Sen1Floods11_v1.1_HandLabeled",
                    "best_epoch": best_epoch,
                    "best_val_water_iou": best_val_iou,
                    "best_val_water_f1": float(val_metrics["water_f1"]),
                    "params_count": params_count,
                },
            )

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(
                f"  [{arch}] Ep {epoch:02d}/{epochs:02d} | train_loss={train_loss:.4f} | "
                f"val_iou={val_metrics['water_iou']*100:.2f}% | "
                f"val_f1={val_metrics['water_f1']*100:.2f}% | "
                f"best_iou={best_val_iou*100:.2f}% (ep {best_epoch}) | {ep_sec:.1f}s",
                flush=True,
            )

    total_train_s = time.perf_counter() - t_train_start
    return {
        "arch": arch,
        "params_count": params_count,
        "params_m": round(params_count / 1e6, 4),
        "checkpoint_path": str(ckpt_path.name),
        "checkpoint_size_mb": round(ckpt_path.stat().st_size / (1024 * 1024), 3),
        "epochs": epochs,
        "best_epoch": best_epoch,
        "best_val_metrics": {k: round(float(v), 5) for k, v in best_val_metrics.items()},
        "total_train_time_s": round(total_train_s, 2),
        "history": history,
    }


def benchmark_pytorch_cuda_latency(
    model: torch.nn.Module,
    sample_512: np.ndarray,
    device: torch.device,
    use_fp16: bool = False,
    warmup: int = 10,
    runs: int = 50,
) -> dict[str, float]:
    """Measure synchronized CUDA single-scene (1×3×512×512) forward+softmax latency in ms."""
    model = model.to(device).eval()
    x_t = torch.from_numpy(sample_512[np.newaxis, ...]).to(device)

    with torch.no_grad():
        for _ in range(warmup):
            with torch.amp.autocast(device_type="cuda", enabled=use_fp16):
                logits = model(x_t)
                _ = torch.softmax(logits, dim=1)[:, 1]
            torch.cuda.synchronize(device)

        timings_ms: list[float] = []
        for _ in range(runs):
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            with torch.amp.autocast(device_type="cuda", enabled=use_fp16):
                logits = model(x_t)
                _ = torch.softmax(logits, dim=1)[:, 1]
            torch.cuda.synchronize(device)
            timings_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(timings_ms, dtype=np.float64)
    return {
        "latency_median_ms": round(float(np.median(arr)), 3),
        "latency_mean_ms": round(float(np.mean(arr)), 3),
        "latency_std_ms": round(float(np.std(arr)), 3),
        "latency_p95_ms": round(float(np.percentile(arr, 95)), 3),
    }


def benchmark_runner_latency(
    runner: SARInferenceRunner,
    sample_512: np.ndarray,
    warmup: int = 10,
    runs: int = 50,
) -> dict[str, float]:
    """Measure single-scene (1×3×512×512) wall-clock inference latency for a SARInferenceRunner."""
    batch_in = np.ascontiguousarray(sample_512[np.newaxis, ...], dtype=np.float32)
    for _ in range(warmup):
        _ = runner(batch_in)

    timings_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        _ = runner(batch_in)
        timings_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(timings_ms, dtype=np.float64)
    return {
        "latency_median_ms": round(float(np.median(arr)), 3),
        "latency_mean_ms": round(float(np.mean(arr)), 3),
        "latency_std_ms": round(float(np.std(arr)), 3),
        "latency_p95_ms": round(float(np.percentile(arr, 95)), 3),
    }


def evaluate_runner_on_test(
    runner: SARInferenceRunner,
    test_items: list[dict[str, Any]],
    ref_probs_list: list[np.ndarray] | None = None,
) -> tuple[dict[str, float], list[np.ndarray]]:
    """Evaluate a runner across all 90 held-out 512×512 test chips and compute parity vs FP32."""
    acc = ConfusionAccumulator(ignore_index=-1, threshold=0.5)
    probs_out: list[np.ndarray] = []
    max_abs_diff = 0.0
    sum_abs_diff = 0.0
    total_pixels = 0

    for idx, item in enumerate(test_items):
        prob = runner(item["features"])  # (512, 512) float32 in [0, 1]
        acc.update(prob, item["label"])
        if ref_probs_list is None:
            probs_out.append(prob)
        else:
            diff = np.abs(prob.astype(np.float64) - ref_probs_list[idx].astype(np.float64))
            max_abs_diff = max(max_abs_diff, float(np.max(diff)))
            sum_abs_diff += float(np.sum(diff))
            total_pixels += int(diff.size)

    metrics = {k: round(float(v), 5) for k, v in acc.compute().items()}
    if ref_probs_list is None:
        metrics["max_abs_prob_diff_vs_pytorch_fp32"] = 0.0
        metrics["mean_abs_prob_diff_vs_pytorch_fp32"] = 0.0
    else:
        metrics["max_abs_prob_diff_vs_pytorch_fp32"] = round(max_abs_diff, 6)
        metrics["mean_abs_prob_diff_vs_pytorch_fp32"] = round(
            sum_abs_diff / max(total_pixels, 1), 6
        )
    return metrics, probs_out


def build_val_calibration_tiles(
    val_items: list[dict[str, Any]],
    num_tiles: int = 64,
    tile_size: int = 256,
    seed: int = 42,
) -> list[np.ndarray]:
    """Extract deterministic 256×256 calibration tiles strictly from the validation split."""
    rng = np.random.default_rng(seed)
    calib: list[np.ndarray] = []
    for i in range(num_tiles):
        item = val_items[i % len(val_items)]
        feat = item["features"]
        _, h, w = feat.shape
        y0 = int(rng.integers(0, h - tile_size + 1))
        x0 = int(rng.integers(0, w - tile_size + 1))
        tile = np.ascontiguousarray(
            feat[np.newaxis, :, y0 : y0 + tile_size, x0 : x0 + tile_size],
            dtype=np.float32,
        )
        calib.append(tile)
    return calib


def select_representative_test_scene(
    test_items: list[dict[str, Any]],
    preferred_scene_id: str | None = None,
) -> dict[str, Any]:
    """Pick a flood-rich held-out test scene with minimal nodata and strong radar contrast."""
    if preferred_scene_id:
        for item in test_items:
            if item["scene_id"] == preferred_scene_id:
                return item

    best_item = test_items[0]
    best_score = -1e9
    for item in test_items:
        if item["valid_fraction"] < 0.99:
            continue
        wf = item["water_fraction"]
        if not (0.20 <= wf <= 0.48):
            continue
        vv_norm = item["features"][0]
        contrast = float(np.percentile(vv_norm, 90) - np.percentile(vv_norm, 10))
        if contrast > best_score:
            best_score = contrast
            best_item = item
    return best_item


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Train ResNet34-UNet & MobileNetV3-UNet on Sen1Floods11 Sentinel-1 SAR (σ⁰, λ=5.55 cm), "
            "export & quantize ONNX (FP32/FP16/INT8), benchmark Pareto metrics, and export GeoJSON."
        )
    )
    parser.add_argument(
        "--mode",
        choices=["all", "train", "export_and_bench"],
        default="all",
        help="Execution stage: full pipeline ('all'), training only ('train'), or ONNX export & test Pareto benchmark ('export_and_bench').",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=ROOT / "data" / "sen1floods11",
        help="Directory storing Sen1Floods11 splits/, S1Hand/, and LabelHand/.",
    )
    parser.add_argument(
        "--weights-dir",
        type=Path,
        default=ROOT / "weights",
        help="Directory for .pt and .onnx weight artifacts.",
    )
    parser.add_argument(
        "--benchmarks-dir",
        type=Path,
        default=ROOT / "benchmarks",
        help="Directory for JSON benchmark tables and GeoJSON water polygons.",
    )
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--crops-per-chip", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--showcase-scene-id", type=str, default="Sri-Lanka_713926")
    parser.add_argument(
        "--cuda-latency-json",
        type=Path,
        default=None,
        help="Optional path to save/load CUDA GPU latency JSON across hybrid GPU/Cloud runs.",
    )
    parser.add_argument(
        "--environment-note",
        type=str,
        default="",
        help="Optional provenance note recorded in benchmark JSON metadata.",
    )
    args = parser.parse_args()

    args.weights_dir.mkdir(parents=True, exist_ok=True)
    args.benchmarks_dir.mkdir(parents=True, exist_ok=True)
    set_global_seed(args.seed)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    ds_bundle = ensure_sen1floods11_handlabeled(args.data_dir)
    splits = ds_bundle["splits"]
    audit = ds_bundle["audit"]

    resnet_ckpt = args.weights_dir / "resnet34_unet_sen1floods11.pt"
    mbv3_ckpt = args.weights_dir / "mobilenetv3_unet_sen1floods11.pt"

    if args.mode in ("all", "train"):
        print("[LOAD] Precomputing calibrated σ⁰ dual-pol features for train & val splits...", flush=True)
        train_items = load_split_tensors(args.data_dir, splits["train"])
        val_items = load_split_tensors(args.data_dir, splits["val"])

        resnet_model = ResNet34UNet(in_channels=3, num_classes=2)
        resnet_hist = train_single_architecture(
            arch="resnet34_unet",
            model=resnet_model,
            train_items=train_items,
            val_items=val_items,
            ckpt_path=resnet_ckpt,
            device=device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            crops_per_chip=args.crops_per_chip,
            lr=args.lr,
            seed=args.seed,
        )

        mbv3_model = MobileNetV3UNet(in_channels=3, num_classes=2)
        mbv3_hist = train_single_architecture(
            arch="mobilenetv3_unet",
            model=mbv3_model,
            train_items=train_items,
            val_items=val_items,
            ckpt_path=mbv3_ckpt,
            device=device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            crops_per_chip=args.crops_per_chip,
            lr=args.lr,
            seed=args.seed,
        )

        gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else None
        train_report: dict[str, Any] = {
            "dataset_audit": audit,
            "training_environment": {
                "device_type": device.type,
                "gpu_device": gpu_name,
                "cpu_device": get_cpu_name(),
                "platform": platform.platform(),
                "torch_version": torch.__version__,
                "amp_fp16": device.type == "cuda",
                "optimizer": "AdamW",
                "initial_lr": args.lr,
                "weight_decay": 1e-4,
                "lr_scheduler": "CosineAnnealingLR",
                "loss_function": "SARWaterLoss(0.5 * WeightedCE(pos_weight=1.5) + 0.5 * SoftDice, ignore_index=-1)",
                "crop_size": [256, 256],
                "crops_per_chip_per_epoch": args.crops_per_chip,
                "batch_size": args.batch_size,
                "checkpoint_selection_rule": "strictly_highest_val_water_iou",
                "note": args.environment_note,
            },
            "models": {
                "resnet34_unet": resnet_hist,
                "mobilenetv3_unet": mbv3_hist,
            },
        }

        # Also measure synchronized CUDA GPU inference latency (512×512) if running on CUDA
        if device.type == "cuda":
            sample_512 = val_items[0]["features"]
            res_best, _ = load_checkpoint(resnet_ckpt, map_location=device)
            mbv_best, _ = load_checkpoint(mbv3_ckpt, map_location=device)
            cuda_lat = {
                "gpu_device": gpu_name,
                "torch_version": torch.__version__,
                "scene_input_shape": [1, 3, 512, 512],
                "warmup_runs": 10,
                "timed_runs": 50,
                "resnet34_unet_pytorch_cuda_fp32": benchmark_pytorch_cuda_latency(
                    res_best, sample_512, device=device, use_fp16=False
                ),
                "resnet34_unet_pytorch_cuda_fp16": benchmark_pytorch_cuda_latency(
                    res_best, sample_512, device=device, use_fp16=True
                ),
                "mobilenetv3_unet_pytorch_cuda_fp32": benchmark_pytorch_cuda_latency(
                    mbv_best, sample_512, device=device, use_fp16=False
                ),
                "mobilenetv3_unet_pytorch_cuda_fp16": benchmark_pytorch_cuda_latency(
                    mbv_best, sample_512, device=device, use_fp16=True
                ),
            }
            train_report["cuda_gpu_latency_512x512"] = cuda_lat
            if args.cuda_latency_json is not None:
                args.cuda_latency_json.parent.mkdir(parents=True, exist_ok=True)
                args.cuda_latency_json.write_text(
                    json.dumps(cuda_lat, indent=2), encoding="utf-8"
                )

        hist_out = args.benchmarks_dir / "sen1floods11_train_history.json"
        hist_out.write_text(json.dumps(train_report, indent=2), encoding="utf-8")
        print(f"[SAVED] Training history & split audit -> {hist_out}", flush=True)

    if args.mode in ("all", "export_and_bench"):
        import onnx
        import onnxruntime as ort

        print("[LOAD] Loading val & held-out 90-chip test split for ONNX quantization & Pareto evaluation...", flush=True)
        val_items = load_split_tensors(args.data_dir, splits["val"])
        test_items = load_split_tensors(args.data_dir, splits["test"])
        sample_512 = test_items[0]["features"]

        resnet_model, resnet_meta = load_checkpoint(resnet_ckpt, map_location="cpu")
        mbv3_model, mbv3_meta = load_checkpoint(mbv3_ckpt, map_location="cpu")

        resnet_params = count_parameters(resnet_model)
        mbv3_params = count_parameters(mbv3_model)

        resnet_fp32_onnx = args.weights_dir / "resnet34_unet_fp32.onnx"
        mbv3_fp32_onnx = args.weights_dir / "mobilenetv3_unet_fp32.onnx"
        mbv3_fp16_onnx = args.weights_dir / "mobilenetv3_unet_fp16.onnx"
        mbv3_int8_dyn_onnx = args.weights_dir / "mobilenetv3_unet_int8_dynamic.onnx"
        mbv3_int8_stat_onnx = args.weights_dir / "mobilenetv3_unet_int8_static.onnx"

        print("[ONNX] Exporting FP32 ONNX graphs (opset 17, dynamic batch & spatial)...", flush=True)
        export_model_to_onnx(
            resnet_model,
            resnet_fp32_onnx,
            sample_shape=(1, 3, 256, 256),
            opset_version=17,
            dynamic_batch=True,
            dynamic_spatial=True,
        )
        export_model_to_onnx(
            mbv3_model,
            mbv3_fp32_onnx,
            sample_shape=(1, 3, 256, 256),
            opset_version=17,
            dynamic_batch=True,
            dynamic_spatial=True,
        )

        print("[ONNX] Converting MobileNetV3-UNet to FP16, Dynamic INT8, and Static QDQ INT8...", flush=True)
        convert_onnx_to_fp16(mbv3_fp32_onnx, mbv3_fp16_onnx, keep_io_types=True)
        quantize_onnx_dynamic_int8(mbv3_fp32_onnx, mbv3_int8_dyn_onnx)
        calib_tiles = build_val_calibration_tiles(
            val_items, num_tiles=64, tile_size=256, seed=args.seed
        )
        quantize_onnx_static_int8(mbv3_fp32_onnx, mbv3_int8_stat_onnx, calib_tiles)

        # Optional pre-recorded CUDA latency (from CUDA GPU stage or current CUDA device)
        cuda_lat_data: dict[str, Any] | None = None
        if args.cuda_latency_json is not None and args.cuda_latency_json.is_file():
            cuda_lat_data = json.loads(args.cuda_latency_json.read_text(encoding="utf-8"))
        elif torch.cuda.is_available():
            cuda_dev = torch.device("cuda")
            cuda_lat_data = {
                "gpu_device": torch.cuda.get_device_name(0),
                "torch_version": torch.__version__,
                "scene_input_shape": [1, 3, 512, 512],
                "warmup_runs": 10,
                "timed_runs": 50,
                "resnet34_unet_pytorch_cuda_fp32": benchmark_pytorch_cuda_latency(
                    resnet_model, sample_512, device=cuda_dev, use_fp16=False
                ),
                "resnet34_unet_pytorch_cuda_fp16": benchmark_pytorch_cuda_latency(
                    resnet_model, sample_512, device=cuda_dev, use_fp16=True
                ),
                "mobilenetv3_unet_pytorch_cuda_fp32": benchmark_pytorch_cuda_latency(
                    mbv3_model, sample_512, device=cuda_dev, use_fp16=False
                ),
                "mobilenetv3_unet_pytorch_cuda_fp16": benchmark_pytorch_cuda_latency(
                    mbv3_model, sample_512, device=cuda_dev, use_fp16=True
                ),
            }

        avail_ort_providers = ort.get_available_providers()
        has_ort_cuda = "CUDAExecutionProvider" in avail_ort_providers
        cpu_name = get_cpu_name()
        eff_threads = min(int(args.cpu_threads), max(1, int(os.cpu_count() or 2)))
        torch.set_num_threads(eff_threads)

        print(
            f"[BENCH] Evaluating full 90-chip held-out test split "
            f"(CPU='{cpu_name}', threads={eff_threads}, ORT={ort.__version__}, providers={avail_ort_providers})...",
            flush=True,
        )

        # Reference PyTorch FP32 evaluations on test split
        res_pt_runner = SARInferenceRunner(resnet_model, backend="torch", device="cpu")
        res_pt_metrics, res_ref_probs = evaluate_runner_on_test(res_pt_runner, test_items, None)
        res_pt_cpu_lat = benchmark_runner_latency(res_pt_runner, sample_512)

        mbv_pt_runner = SARInferenceRunner(mbv3_model, backend="torch", device="cpu")
        mbv_pt_metrics, mbv_ref_probs = evaluate_runner_on_test(mbv_pt_runner, test_items, None)
        mbv_pt_cpu_lat = benchmark_runner_latency(mbv_pt_runner, sample_512)

        def _bench_onnx_variant(
            variant_id: str,
            display_name: str,
            arch_name: str,
            precision: str,
            onnx_file: Path,
            params_cnt: int,
            ref_probs: list[np.ndarray],
            cuda_lat_key: str | None = None,
        ) -> dict[str, Any]:
            cpu_runner = SARInferenceRunner(
                onnx_file,
                backend="onnxruntime",
                providers=["CPUExecutionProvider"],
                num_threads=eff_threads,
            )
            acc_metrics, _ = evaluate_runner_on_test(cpu_runner, test_items, ref_probs)
            cpu_lat = benchmark_runner_latency(cpu_runner, sample_512)

            entry: dict[str, Any] = {
                "variant_id": variant_id,
                "display_name": display_name,
                "architecture": arch_name,
                "format": "ONNX",
                "precision": precision,
                "artifact_file": onnx_file.name,
                "params_count": params_cnt,
                "params_m": round(params_cnt / 1e6, 4),
                "model_size_mb": round(onnx_file.stat().st_size / (1024 * 1024), 3),
                "edge_cpu_provider": "CPUExecutionProvider",
                "edge_cpu_hardware": cpu_name,
                "edge_cpu_threads": eff_threads,
                "cpu_latency_512x512_median_ms": cpu_lat["latency_median_ms"],
                "cpu_latency_512x512_mean_ms": cpu_lat["latency_mean_ms"],
                "cpu_latency_512x512_p95_ms": cpu_lat["latency_p95_ms"],
            }

            if has_ort_cuda and precision in ("FP32", "FP16"):
                gpu_runner = SARInferenceRunner(
                    onnx_file,
                    backend="onnxruntime",
                    providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
                )
                ort_gpu_lat = benchmark_runner_latency(gpu_runner, sample_512)
                entry["gpu_provider"] = "CUDAExecutionProvider"
                entry["gpu_hardware"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CUDA GPU"
                entry["gpu_latency_512x512_median_ms"] = ort_gpu_lat["latency_median_ms"]
                entry["gpu_latency_512x512_mean_ms"] = ort_gpu_lat["latency_mean_ms"]
            elif cuda_lat_data is not None and cuda_lat_key in cuda_lat_data:
                entry["gpu_provider"] = "PyTorch CUDA"
                entry["gpu_hardware"] = cuda_lat_data["gpu_device"]
                entry["gpu_latency_512x512_median_ms"] = cuda_lat_data[cuda_lat_key]["latency_median_ms"]
                entry["gpu_latency_512x512_mean_ms"] = cuda_lat_data[cuda_lat_key]["latency_mean_ms"]
            else:
                entry["gpu_provider"] = None
                entry["gpu_hardware"] = None
                entry["gpu_latency_512x512_median_ms"] = None
                entry["gpu_latency_512x512_mean_ms"] = None

            entry.update(acc_metrics)
            print(
                f"  [{display_name}] size={entry['model_size_mb']:.2f} MB | "
                f"CPU={entry['cpu_latency_512x512_median_ms']:.1f} ms | "
                f"test_water_IoU={entry['water_iou']*100:.2f}% | "
                f"F1={entry['water_f1']*100:.2f}% | "
                f"max_diff={entry['max_abs_prob_diff_vs_pytorch_fp32']:.5f}",
                flush=True,
            )
            return entry

        pareto_rows: list[dict[str, Any]] = [
            {
                "variant_id": "resnet34_unet_pytorch_fp32",
                "display_name": "ResNet34-UNet (PyTorch FP32)",
                "architecture": "resnet34_unet",
                "format": "PyTorch",
                "precision": "FP32",
                "artifact_file": resnet_ckpt.name,
                "params_count": resnet_params,
                "params_m": round(resnet_params / 1e6, 4),
                "model_size_mb": round(resnet_ckpt.stat().st_size / (1024 * 1024), 3),
                "edge_cpu_provider": "PyTorch CPU",
                "edge_cpu_hardware": cpu_name,
                "edge_cpu_threads": eff_threads,
                "cpu_latency_512x512_median_ms": res_pt_cpu_lat["latency_median_ms"],
                "cpu_latency_512x512_mean_ms": res_pt_cpu_lat["latency_mean_ms"],
                "cpu_latency_512x512_p95_ms": res_pt_cpu_lat["latency_p95_ms"],
                "gpu_provider": "PyTorch CUDA" if cuda_lat_data else None,
                "gpu_hardware": cuda_lat_data["gpu_device"] if cuda_lat_data else None,
                "gpu_latency_512x512_median_ms": (
                    cuda_lat_data["resnet34_unet_pytorch_cuda_fp32"]["latency_median_ms"]
                    if cuda_lat_data
                    else None
                ),
                "gpu_latency_512x512_mean_ms": (
                    cuda_lat_data["resnet34_unet_pytorch_cuda_fp32"]["latency_mean_ms"]
                    if cuda_lat_data
                    else None
                ),
                **res_pt_metrics,
            },
            _bench_onnx_variant(
                "resnet34_unet_onnx_fp32",
                "ResNet34-UNet (ONNX FP32)",
                "resnet34_unet",
                "FP32",
                resnet_fp32_onnx,
                resnet_params,
                res_ref_probs,
                cuda_lat_key="resnet34_unet_pytorch_cuda_fp32",
            ),
            {
                "variant_id": "mobilenetv3_unet_pytorch_fp32",
                "display_name": "MobileNetV3-UNet (PyTorch FP32)",
                "architecture": "mobilenetv3_unet",
                "format": "PyTorch",
                "precision": "FP32",
                "artifact_file": mbv3_ckpt.name,
                "params_count": mbv3_params,
                "params_m": round(mbv3_params / 1e6, 4),
                "model_size_mb": round(mbv3_ckpt.stat().st_size / (1024 * 1024), 3),
                "edge_cpu_provider": "PyTorch CPU",
                "edge_cpu_hardware": cpu_name,
                "edge_cpu_threads": eff_threads,
                "cpu_latency_512x512_median_ms": mbv_pt_cpu_lat["latency_median_ms"],
                "cpu_latency_512x512_mean_ms": mbv_pt_cpu_lat["latency_mean_ms"],
                "cpu_latency_512x512_p95_ms": mbv_pt_cpu_lat["latency_p95_ms"],
                "gpu_provider": "PyTorch CUDA" if cuda_lat_data else None,
                "gpu_hardware": cuda_lat_data["gpu_device"] if cuda_lat_data else None,
                "gpu_latency_512x512_median_ms": (
                    cuda_lat_data["mobilenetv3_unet_pytorch_cuda_fp32"]["latency_median_ms"]
                    if cuda_lat_data
                    else None
                ),
                "gpu_latency_512x512_mean_ms": (
                    cuda_lat_data["mobilenetv3_unet_pytorch_cuda_fp32"]["latency_mean_ms"]
                    if cuda_lat_data
                    else None
                ),
                **mbv_pt_metrics,
            },
            _bench_onnx_variant(
                "mobilenetv3_unet_onnx_fp32",
                "MobileNetV3-UNet (ONNX FP32)",
                "mobilenetv3_unet",
                "FP32",
                mbv3_fp32_onnx,
                mbv3_params,
                mbv_ref_probs,
                cuda_lat_key="mobilenetv3_unet_pytorch_cuda_fp32",
            ),
            _bench_onnx_variant(
                "mobilenetv3_unet_onnx_fp16",
                "MobileNetV3-UNet (ONNX FP16)",
                "mobilenetv3_unet",
                "FP16",
                mbv3_fp16_onnx,
                mbv3_params,
                mbv_ref_probs,
                cuda_lat_key="mobilenetv3_unet_pytorch_cuda_fp16",
            ),
            _bench_onnx_variant(
                "mobilenetv3_unet_onnx_int8_dynamic",
                "MobileNetV3-UNet (ONNX INT8 Dynamic)",
                "mobilenetv3_unet",
                "INT8_DYNAMIC",
                mbv3_int8_dyn_onnx,
                mbv3_params,
                mbv_ref_probs,
                cuda_lat_key=None,
            ),
            _bench_onnx_variant(
                "mobilenetv3_unet_onnx_int8_static",
                "MobileNetV3-UNet (ONNX INT8 Static QDQ)",
                "mobilenetv3_unet",
                "INT8_STATIC_QDQ",
                mbv3_int8_stat_onnx,
                mbv3_params,
                mbv_ref_probs,
                cuda_lat_key=None,
            ),
        ]

        # Real held-out test scene seamless Gaussian sliding-window inference + GeoJSON export
        showcase_item = select_representative_test_scene(
            test_items, preferred_scene_id=args.showcase_scene_id
        )
        onnx_edge_runner = SARInferenceRunner(
            mbv3_fp32_onnx,
            backend="onnxruntime",
            providers=["CPUExecutionProvider"],
            num_threads=eff_threads,
        )
        sw_cfg = SlidingWindowConfig(
            tile_size=256,
            overlap=64,
            window_type="gaussian",
            threshold=0.5,
            batch_size=4,
            input_domain="auto",
            speckle_filter="none",
        )
        stream_res = predict_geotiff_streaming(
            showcase_item["s1_path"],
            predictor_fn=onnx_edge_runner,
            cfg=sw_cfg,
        )
        scene_acc = ConfusionAccumulator(ignore_index=-1)
        scene_acc.update(stream_res.water_mask, showcase_item["label"])
        scene_metrics = {k: round(float(v), 5) for k, v in scene_acc.compute().items()}

        geojson_dict = vectorize_water_mask(
            mask=stream_res.water_mask,
            transform=stream_res.transform,
            crs=stream_res.crs,
            min_area_km2=0.001,
            min_pixels=16,
        )
        geojson_dict["metadata"] = {
            "dataset": "Sen1Floods11 v1.1 HandLabeled (held-out test split)",
            "scene_id": showcase_item["scene_id"],
            "source_geotiff": showcase_item["s1_path"].name,
            "radar_parameters": "Sentinel-1 C-band (λ = 5.55 cm), Dual-Pol (VV, VH) σ⁰",
            "model": "MobileNetV3-UNet (ONNX)",
            "sliding_window": {
                "tile_size": sw_cfg.tile_size,
                "overlap": sw_cfg.overlap,
                "window_type": sw_cfg.window_type,
                "tile_count": stream_res.tile_count,
            },
            "scene_test_metrics": scene_metrics,
        }
        geojson_out = args.benchmarks_dir / "sen1floods11_test_sample_water.geojson"
        geojson_out.write_text(json.dumps(geojson_dict, indent=2), encoding="utf-8")
        print(
            f"[GEOJSON] Exported {geojson_dict['summary']['polygon_count']} polygons "
            f"({geojson_dict['summary']['total_water_area_km2']:.3f} km², "
            f"IoU={scene_metrics['water_iou']*100:.2f}%) for test scene {showcase_item['scene_id']} -> {geojson_out}",
            flush=True,
        )

        # Compression & speedup highlights
        res_onnx_row = next(r for r in pareto_rows if r["variant_id"] == "resnet34_unet_onnx_fp32")
        mbv_fp32_row = next(r for r in pareto_rows if r["variant_id"] == "mobilenetv3_unet_onnx_fp32")
        mbv_fp16_row = next(r for r in pareto_rows if r["variant_id"] == "mobilenetv3_unet_onnx_fp16")
        mbv_int8_row = next(r for r in pareto_rows if r["variant_id"] == "mobilenetv3_unet_onnx_int8_static")

        pareto_report = {
            "benchmark_title": "Sen1Floods11 Sentinel-1 SAR (σ⁰, λ = 5.55 cm) Held-Out Test Split Edge Pareto Benchmark",
            "dataset_audit": audit,
            "evaluation_protocol": {
                "split": "official_flood_test_data.csv (90 held-out 512×512 chips, 0% overlap with train/val)",
                "int8_static_calibration": "64 deterministic 256×256 tiles from flood_valid_data.csv (0 test tiles used)",
                "latency_protocol": "1×3×512×512 single-scene inference, 10 warm-up runs + 50 timed runs",
                "onnx_version": onnx.__version__,
                "onnxruntime_version": ort.__version__,
                "edge_cpu_hardware": cpu_name,
                "edge_cpu_threads": eff_threads,
                "cuda_gpu_hardware": cuda_lat_data["gpu_device"] if cuda_lat_data else None,
                "note": args.environment_note,
            },
            "key_highlights": {
                "parameter_reduction_ratio": round(resnet_params / max(mbv3_params, 1), 2),
                "size_reduction_resnet_fp32_to_mbv3_fp16_x": round(
                    res_onnx_row["model_size_mb"] / max(mbv_fp16_row["model_size_mb"], 1e-6), 2
                ),
                "size_reduction_resnet_fp32_to_mbv3_int8_x": round(
                    res_onnx_row["model_size_mb"] / max(mbv_int8_row["model_size_mb"], 1e-6), 2
                ),
                "edge_cpu_speedup_resnet_to_mbv3_fp32_x": round(
                    res_onnx_row["cpu_latency_512x512_median_ms"]
                    / max(mbv_fp32_row["cpu_latency_512x512_median_ms"], 1e-6),
                    2,
                ),
                "edge_cpu_speedup_resnet_to_mbv3_int8_x": round(
                    res_onnx_row["cpu_latency_512x512_median_ms"]
                    / max(mbv_int8_row["cpu_latency_512x512_median_ms"], 1e-6),
                    2,
                ),
                "mbv3_int8_static_iou_delta_vs_fp32_pct_pts": round(
                    (mbv_int8_row["water_iou"] - mbv_fp32_row["water_iou"]) * 100.0, 3
                ),
            },
            "showcase_test_scene": {
                "scene_id": showcase_item["scene_id"],
                "crs": showcase_item["crs"],
                "geojson_file": geojson_out.name,
                "summary": geojson_dict["summary"],
                "scene_test_metrics": scene_metrics,
            },
            "pareto_table": pareto_rows,
        }

        pareto_out = args.benchmarks_dir / "sen1floods11_pareto_benchmark.json"
        pareto_out.write_text(json.dumps(pareto_report, indent=2), encoding="utf-8")
        print(f"[SAVED] Pareto benchmark table -> {pareto_out}", flush=True)

        # Re-export final production 256×256 dynamic-batch FP32 ONNX graph (dynamic_spatial=False)
        # so both ONNX Runtime AND zero-ORT OpenCV cv2.dnn.readNetFromONNX load it seamlessly
        # for 256×256 sliding-window GeoTIFF streaming inference.
        export_model_to_onnx(
            mbv3_model,
            mbv3_fp32_onnx,
            sample_shape=(1, 3, 256, 256),
            opset_version=17,
            dynamic_batch=True,
            dynamic_spatial=False,
        )
        print(f"[ONNX] Saved cv2.dnn + ORT compatible 256×256 dynamic-batch graph -> {mbv3_fp32_onnx}", flush=True)


if __name__ == "__main__":
    main()
