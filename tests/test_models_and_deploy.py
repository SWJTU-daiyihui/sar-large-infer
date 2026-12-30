"""Unit tests for SAR segmentation models, losses, TorchScript, and ONNX edge deployment.

All tests execute strictly in-memory (``io.BytesIO``) without disk writes, while
automatically validating real disk artifacts in ``weights/`` when present.
"""

from __future__ import annotations

import importlib.util
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from sar_infer.deploy import (
    SARDeployWrapper,
    SARInferenceRunner,
    convert_onnx_to_fp16,
    export_model_to_onnx,
    export_model_to_torchscript,
    quantize_onnx_dynamic_int8,
    quantize_onnx_static_int8,
    verify_numerical_parity,
)
from sar_infer.models import (
    ConfusionAccumulator,
    MobileNetV3UNet,
    ResNet34UNet,
    SARWaterLoss,
    build_model,
    count_parameters,
    load_checkpoint,
    save_checkpoint,
)

HAS_ONNX = importlib.util.find_spec("onnx") is not None
HAS_ORT = importlib.util.find_spec("onnxruntime") is not None
HAS_CV2 = importlib.util.find_spec("cv2") is not None

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestSARBackbonesAndCheckpoints(unittest.TestCase):
    """Verify ResNet34UNet and MobileNetV3UNet architectures, parameter counts, and I/O."""

    def test_parameter_counts_and_10x_compression_ratio(self) -> None:
        resnet = build_model("resnet34_unet", in_channels=3, num_classes=2)
        mbv3 = build_model("mobilenetv3_unet", in_channels=3, num_classes=2)

        n_resnet = count_parameters(resnet)
        n_mbv3 = count_parameters(mbv3)

        self.assertIsInstance(resnet, ResNet34UNet)
        self.assertIsInstance(mbv3, MobileNetV3UNet)
        self.assertGreaterEqual(n_resnet, 20_000_000)
        self.assertLessEqual(n_resnet, 26_000_000)
        self.assertGreaterEqual(n_mbv3, 1_100_000)
        self.assertLessEqual(n_mbv3, 2_300_000)
        self.assertGreater(
            n_resnet,
            10 * n_mbv3,
            msg=f"Expected ResNet34UNet ({n_resnet}) > 10x MobileNetV3UNet ({n_mbv3}).",
        )

        with self.assertRaises(ValueError):
            build_model("unknown_backbone")

    def test_forward_shapes_divisible_and_arbitrary_spatial(self) -> None:
        torch.manual_seed(42)
        for arch in ("resnet34_unet", "mobilenetv3_unet"):
            model = build_model(arch, in_channels=3, num_classes=2).eval()
            for shape in ((1, 3, 128, 128), (2, 3, 256, 256), (1, 3, 130, 142)):
                x = torch.randn(*shape, dtype=torch.float32)
                with torch.no_grad():
                    logits = model(x)
                self.assertEqual(logits.shape, (shape[0], 2, shape[2], shape[3]))
                self.assertTrue(bool(torch.isfinite(logits).all()))

    def test_in_memory_checkpoint_roundtrip(self) -> None:
        torch.manual_seed(7)
        x = np.random.default_rng(7).standard_normal((1, 3, 128, 128)).astype(np.float32)

        for arch in ("resnet34_unet", "mobilenetv3_unet"):
            model = build_model(arch, in_channels=3, num_classes=2).eval()
            buf = io.BytesIO()
            save_checkpoint(
                buf,
                model=model,
                arch=arch,
                extra={"val_water_iou": np.float64(0.8245), "epoch": 36},
            )

            loaded_model, meta = load_checkpoint(buf, map_location="cpu")
            self.assertEqual(meta["arch"], arch)
            self.assertAlmostEqual(meta["extra"]["val_water_iou"], 0.8245, places=6)
            self.assertEqual(meta["extra"]["epoch"], 36)

            runner_from_buf = SARInferenceRunner(buf, backend="auto")
            self.assertEqual(runner_from_buf.backend, "torch")
            parity = verify_numerical_parity(model, runner_from_buf, x)
            self.assertLessEqual(parity["prob_max_abs_diff"], 1e-7)

            runner_loaded = SARInferenceRunner(loaded_model, backend="torch")
            parity_loaded = verify_numerical_parity(model, runner_loaded, x)
            self.assertEqual(parity_loaded["prob_max_abs_diff"], 0.0)


class TestSARWaterLossAndConfusionAccumulator(unittest.TestCase):
    """Verify ignore-index (-1) masking in SARWaterLoss and ConfusionAccumulator."""

    def test_sar_water_loss_ignore_invariance_and_gradients(self) -> None:
        criterion = SARWaterLoss(
            ce_weight=0.5, dice_weight=0.5, water_pos_weight=2.0, ignore_index=-1
        )
        torch.manual_seed(11)

        # Include int16 targets matching Sen1Floods11 LabelHand GeoTIFF dtype
        targets_np = np.array(
            [
                [
                    [0, 0, 1, 1],
                    [0, -1, -1, 1],
                    [0, 0, 1, -1],
                    [-1, 0, 1, 1],
                ]
            ],
            dtype=np.int16,
        )
        targets = torch.from_numpy(targets_np)

        logits_a = torch.randn(1, 2, 4, 4, requires_grad=True)
        loss_a = criterion(logits_a, targets)
        self.assertTrue(bool(torch.isfinite(loss_a)))
        loss_a.backward()
        self.assertIsNotNone(logits_a.grad)
        assert logits_a.grad is not None
        self.assertTrue(bool(torch.isfinite(logits_a.grad).all()))
        # Ignored pixels must receive exact zero gradient
        ignore_mask = targets == -1
        self.assertEqual(float(logits_a.grad[:, :, ignore_mask[0]].abs().max().item()), 0.0)

        # Perturbing logits strictly on ignore_index == -1 pixels must not alter loss
        logits_b = logits_a.detach().clone()
        logits_b[:, 0, ignore_mask[0]] = 50.0
        logits_b[:, 1, ignore_mask[0]] = -50.0
        loss_b = criterion(logits_b, targets)
        self.assertAlmostEqual(float(loss_a.item()), float(loss_b.item()), places=6)

        # Good predictions must yield strictly lower loss than inverted predictions
        good_logits = torch.zeros(1, 2, 4, 4)
        good_logits[:, 0] = torch.where(targets == 0, 4.0, -4.0)
        good_logits[:, 1] = torch.where(targets == 1, 4.0, -4.0)
        bad_logits = -good_logits
        self.assertLess(
            float(criterion(good_logits, targets).item()),
            float(criterion(bad_logits, targets).item()),
        )

        # All-ignore batch must produce finite 0.0 without NaN
        all_ignored = torch.full((2, 8, 8), -1, dtype=torch.int16)
        logits_c = torch.randn(2, 2, 8, 8, requires_grad=True)
        zero_loss = criterion(logits_c, all_ignored)
        self.assertEqual(float(zero_loss.item()), 0.0)
        zero_loss.backward()
        assert logits_c.grad is not None
        self.assertTrue(bool(torch.isfinite(logits_c.grad).all()))

    def test_confusion_accumulator_exact_metrics_with_ignore_pixels(self) -> None:
        # 8 valid pixels + 2 ignored (-1) pixels:
        # Ground truth valid: 4 water (1), 4 land (0)
        # Predictions on valid: TP=3, FN=1, FP=1, TN=3
        targets = np.array(
            [[1, 1, 1, 1, 0], [0, 0, 0, -1, -1]],
            dtype=np.int16,
        )
        # Ignored positions have opposite predictions (1 and 0) to verify full exclusion
        pred_probs = np.array(
            [[0.9, 0.8, 0.7, 0.2, 0.85], [0.1, 0.05, 0.3, 0.99, 0.01]],
            dtype=np.float32,
        )

        acc = ConfusionAccumulator(ignore_index=-1, threshold=0.5)
        acc.update(pred_probs, targets)
        self.assertEqual((acc.tp, acc.fp, acc.fn, acc.tn), (3, 1, 1, 3))

        metrics = acc.compute()
        # water_iou = 3 / (3 + 1 + 1) = 0.6
        # land_iou = 3 / (3 + 1 + 1) = 0.6
        # water_precision = 3 / 4 = 0.75, water_recall = 3 / 4 = 0.75, water_f1 = 0.75
        # oa = 6 / 8 = 0.75
        self.assertAlmostEqual(metrics["water_iou"], 0.6, places=6)
        self.assertAlmostEqual(metrics["land_iou"], 0.6, places=6)
        self.assertAlmostEqual(metrics["miou"], 0.6, places=6)
        self.assertAlmostEqual(metrics["water_precision"], 0.75, places=6)
        self.assertAlmostEqual(metrics["water_recall"], 0.75, places=6)
        self.assertAlmostEqual(metrics["water_f1"], 0.75, places=6)
        self.assertAlmostEqual(metrics["oa"], 0.75, places=6)

        # Verify identical accumulation when fed 4D (B, 2, H, W) torch logits
        logits = torch.zeros(1, 2, 2, 5, dtype=torch.float32)
        logits[0, 1] = torch.from_numpy(pred_probs) * 4.0 - 2.0
        acc_logits = ConfusionAccumulator(ignore_index=-1)
        acc_logits.update(logits, torch.from_numpy(targets).unsqueeze(0))
        self.assertEqual((acc_logits.tp, acc_logits.fp, acc_logits.fn, acc_logits.tn), (3, 1, 1, 3))


class TestTorchScriptAndONNXParity(unittest.TestCase):
    """Verify TorchScript and ONNX numerical parity across batch and tile resolutions."""

    def test_deploy_wrapper_and_torchscript_parity(self) -> None:
        rng = np.random.default_rng(123)
        torch.manual_seed(123)

        for arch in ("resnet34_unet", "mobilenetv3_unet"):
            model = build_model(arch, in_channels=3, num_classes=2).eval()

            wrapper = SARDeployWrapper(model, output_probs=True).eval()
            sample_t = torch.randn(1, 3, 128, 128)
            with torch.no_grad():
                wrapped_p = wrapper(sample_t)
                expected_p = torch.softmax(model(sample_t), dim=1)[:, 1:2]
            self.assertEqual(wrapped_p.shape, (1, 1, 128, 128))
            self.assertLess(float((wrapped_p - expected_p).abs().max().item()), 1e-6)

            scripted = export_model_to_torchscript(model, sample_shape=(1, 3, 256, 256))
            ts_runner = SARInferenceRunner(scripted, backend="torch")

            for shape in ((3, 256, 256), (1, 3, 256, 256), (2, 3, 128, 128), (1, 3, 512, 512)):
                inp = rng.standard_normal(shape).astype(np.float32)
                out = ts_runner(inp)
                expected_out_shape = shape[1:] if len(shape) == 3 else (shape[0], shape[2], shape[3])
                self.assertEqual(out.shape, expected_out_shape)
                self.assertEqual(out.dtype, np.float32)

                parity = verify_numerical_parity(model, ts_runner, inp)
                self.assertLess(
                    parity["prob_max_abs_diff"],
                    1e-5,
                    msg=f"{arch} TorchScript diff too large for shape {shape}: {parity}",
                )

    def test_in_memory_onnx_export_and_runner_parity(self) -> None:
        if not (HAS_ORT or HAS_CV2):
            self.skipTest("Neither onnxruntime nor opencv-python (cv2) is installed.")

        rng = np.random.default_rng(2026)
        torch.manual_seed(2026)

        for arch in ("resnet34_unet", "mobilenetv3_unet"):
            model = build_model(arch, in_channels=3, num_classes=2).eval()
            onnx_buf = io.BytesIO()
            export_model_to_onnx(model, onnx_buf, sample_shape=(1, 3, 256, 256))
            self.assertGreater(len(onnx_buf.getvalue()), 1024)

            runner = SARInferenceRunner(onnx_buf, backend="auto")
            self.assertIn(runner.backend, ("onnxruntime", "opencv_dnn"))

            test_shapes: tuple[tuple[int, ...], ...] = (
                (3, 256, 256),
                (1, 3, 256, 256),
                (2, 3, 256, 256),
                (4, 3, 256, 256),
            )
            for shape in test_shapes:
                inp = rng.standard_normal(shape).astype(np.float32)
                parity = verify_numerical_parity(model, runner, inp)
                self.assertLess(
                    parity["prob_max_abs_diff"],
                    1e-4,
                    msg=f"{arch} ONNX ({runner.backend}) diff too large on {shape}: {parity}",
                )

    @unittest.skipUnless(HAS_ONNX and HAS_ORT, "Requires onnx and onnxruntime for FP16/INT8 PTQ.")
    def test_live_onnx_fp16_and_int8_quantization_pipeline(self) -> None:
        rng = np.random.default_rng(99)
        torch.manual_seed(99)
        model = build_model("mobilenetv3_unet", in_channels=3, num_classes=2).eval()

        with tempfile.TemporaryDirectory() as tmp_str:
            tmp = Path(tmp_str)
            fp32_path = tmp / "mbv3_fp32.onnx"
            fp16_path = tmp / "mbv3_fp16.onnx"
            int8_dyn_path = tmp / "mbv3_int8_dyn.onnx"
            int8_stat_path = tmp / "mbv3_int8_stat.onnx"

            export_model_to_onnx(model, fp32_path, sample_shape=(1, 3, 128, 128))
            convert_onnx_to_fp16(fp32_path, fp16_path, keep_io_types=True)
            quantize_onnx_dynamic_int8(fp32_path, int8_dyn_path)
            calib = [rng.standard_normal((1, 3, 128, 128)).astype(np.float32) for _ in range(4)]
            quantize_onnx_static_int8(fp32_path, int8_stat_path, calib)

            sample = rng.standard_normal((1, 3, 128, 128)).astype(np.float32)
            fp32_parity = verify_numerical_parity(
                model, SARInferenceRunner(fp32_path, backend="onnxruntime"), sample
            )
            self.assertLess(fp32_parity["prob_max_abs_diff"], 1e-4)

            fp16_parity = verify_numerical_parity(
                model, SARInferenceRunner(fp16_path, backend="onnxruntime"), sample
            )
            self.assertLess(fp16_parity["prob_max_abs_diff"], 1e-2)

            for q_path in (int8_dyn_path, int8_stat_path):
                q_out = SARInferenceRunner(q_path, backend="onnxruntime")(sample)
                self.assertEqual(q_out.shape, (1, 128, 128))
                self.assertTrue(bool(np.isfinite(q_out).all()))

    def test_pretrained_disk_weights_parity_if_present(self) -> None:
        pt_path = REPO_ROOT / "weights" / "mobilenetv3_unet_sen1floods11.pt"
        onnx_path = REPO_ROOT / "weights" / "mobilenetv3_unet_fp32.onnx"
        if not (pt_path.exists() and onnx_path.exists()):
            self.skipTest("Cloud-trained weights not yet present in weights/.")

        pt_model, _ = load_checkpoint(pt_path, map_location="cpu")
        onnx_runner = SARInferenceRunner(onnx_path, backend="auto")

        rng = np.random.default_rng(2025)
        sample = rng.uniform(0.0, 1.0, size=(2, 3, 256, 256)).astype(np.float32)
        parity = verify_numerical_parity(pt_model, onnx_runner, sample)
        self.assertLess(
            parity["prob_max_abs_diff"],
            1e-4,
            msg=f"Pretrained disk ONNX vs PyTorch parity exceeded 1e-4: {parity}",
        )


if __name__ == "__main__":
    unittest.main()
