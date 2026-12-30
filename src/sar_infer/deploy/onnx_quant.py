"""Edge ONNX export, FP16 / INT8 quantization, TorchScript tracing, and unified runner.

Supports spaceborne & edge deployment of Sentinel-1 SAR (σ⁰, λ ≈ 5.55 cm) dual-pol
segmentation models across PyTorch, TorchScript, ONNX Runtime (CUDA / CPU FP32, FP16,
Dynamic INT8, Static QDQ INT8), and zero-ORT OpenCV ``cv2.dnn`` fallback.
"""

from __future__ import annotations

import copy
import io
import tempfile
import warnings
from pathlib import Path
from typing import Any, BinaryIO, Sequence

import numpy as np
import torch
import torch.nn as nn

from sar_infer.models.backbones import load_checkpoint


class SARDeployWrapper(nn.Module):
    """Deployment wrapper around a 2-class SAR segmentation ``nn.Module``.

    Parameters
    ----------
    model : nn.Module
        Segmentation model mapping ``(B, C, H, W)`` -> ``(B, 2, H, W)`` logits.
    output_probs : bool
        If ``True`` (default), outputs ``(B, 1, H, W)`` foreground water probability
        ``softmax(logits, dim=1)[:, 1:2]``. If ``False``, passes raw ``(B, 2, H, W)``
        logits through unchanged.
    """

    def __init__(self, model: nn.Module, output_probs: bool = True) -> None:
        super().__init__()
        self.model = model
        self.output_probs = bool(output_probs)

    def forward(self, sar_features: torch.Tensor) -> torch.Tensor:
        logits = self.model(sar_features)
        if self.output_probs:
            return torch.softmax(logits, dim=1)[:, 1:2, :, :]
        return logits


def _export_onnx_without_onnx_pkg(
    model_cpu: nn.Module,
    dummy_input: torch.Tensor,
    onnx_target: str | Path | io.BytesIO | BinaryIO,
    opset_version: int,
    input_names: list[str],
    output_names: list[str],
    dynamic_axes: dict[str, dict[int, str]] | None,
) -> None:
    """Serialize ONNX ModelProto directly via libtorch C++ exporter when ``onnx`` pkg is absent."""
    from torch.onnx import _globals, utils as onnx_utils

    prev_opset = _globals.GLOBALS.export_onnx_opset_version
    _globals.GLOBALS.export_onnx_opset_version = opset_version
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            graph, params_dict, _ = onnx_utils._model_to_graph(
                model_cpu,
                (dummy_input,),
                input_names=input_names,
                output_names=output_names,
                operator_export_type=torch.onnx.OperatorExportTypes.ONNX,
                do_constant_folding=True,
                dynamic_axes=dynamic_axes or {},
            )
            proto_bytes, _, _, _ = graph._export_onnx(
                params_dict,
                opset_version,
                {},
                False,
                torch.onnx.OperatorExportTypes.ONNX,
                True,
                False,
                {},
                True,
                "",
                {},
            )
    finally:
        _globals.GLOBALS.export_onnx_opset_version = prev_opset

    if isinstance(onnx_target, (str, Path)):
        out_path = Path(onnx_target)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(proto_bytes)
    else:
        onnx_target.write(proto_bytes)


def export_model_to_onnx(
    model: nn.Module,
    onnx_path: str | Path | io.BytesIO,
    sample_shape: tuple[int, int, int, int] = (1, 3, 256, 256),
    opset_version: int = 17,
    dynamic_batch: bool = True,
    dynamic_spatial: bool = False,
) -> None:
    """Export a SAR segmentation model to ONNX (``sar_features`` -> ``logits``).

    Creates a deep-copied CPU float32 eval view so the caller's training/GPU model
    device and mode are never mutated.
    """
    model_cpu = copy.deepcopy(model).cpu().eval()
    dummy_input = torch.randn(*sample_shape, dtype=torch.float32)

    input_names = ["sar_features"]
    if isinstance(model_cpu, SARDeployWrapper) and model_cpu.output_probs:
        output_names = ["water_prob"]
    else:
        output_names = ["logits"]

    dynamic_axes: dict[str, dict[int, str]] | None = None
    if dynamic_batch or dynamic_spatial:
        axes: dict[int, str] = {}
        if dynamic_batch:
            axes[0] = "batch"
        if dynamic_spatial:
            axes[2] = "height"
            axes[3] = "width"
        dynamic_axes = {input_names[0]: dict(axes), output_names[0]: dict(axes)}

    if isinstance(onnx_path, (str, Path)):
        Path(onnx_path).parent.mkdir(parents=True, exist_ok=True)

    export_kwargs: dict[str, Any] = {
        "export_params": True,
        "opset_version": int(opset_version),
        "do_constant_folding": True,
        "input_names": input_names,
        "output_names": output_names,
        "dynamic_axes": dynamic_axes,
    }

    with torch.no_grad():
        try:
            try:
                torch.onnx.export(
                    model_cpu,
                    dummy_input,
                    onnx_path,
                    dynamo=False,
                    **export_kwargs,
                )
            except TypeError:
                torch.onnx.export(
                    model_cpu,
                    dummy_input,
                    onnx_path,
                    **export_kwargs,
                )
        except Exception as exc:
            msg = str(exc)
            if isinstance(exc, ModuleNotFoundError) or "onnx is not installed" in msg:
                if not isinstance(onnx_path, (str, Path)) and hasattr(onnx_path, "seek"):
                    onnx_path.seek(0)
                    onnx_path.truncate(0)
                _export_onnx_without_onnx_pkg(
                    model_cpu=model_cpu,
                    dummy_input=dummy_input,
                    onnx_target=onnx_path,
                    opset_version=int(opset_version),
                    input_names=input_names,
                    output_names=output_names,
                    dynamic_axes=dynamic_axes,
                )
            else:
                raise


def export_model_to_torchscript(
    model: nn.Module,
    sample_shape: tuple[int, int, int, int] = (1, 3, 256, 256),
) -> torch.jit.ScriptModule:
    """Trace a SAR segmentation model into a self-contained TorchScript ``ScriptModule``."""
    try:
        param_device = next(model.parameters()).device
    except StopIteration:
        param_device = torch.device("cpu")

    model_copy = copy.deepcopy(model).to(param_device).eval()
    dummy_input = torch.randn(*sample_shape, dtype=torch.float32, device=param_device)
    with torch.no_grad():
        scripted = torch.jit.trace(model_copy, dummy_input, check_trace=False)
        scripted.eval()
    return scripted


def _pure_onnx_convert_to_fp16(model_proto: Any, keep_io_types: bool = True) -> Any:
    """Version-independent pure-``onnx`` FP32 -> FP16 graph & weight converter fallback."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    model_fp16 = copy.deepcopy(model_proto)
    graph = model_fp16.graph

    # Resize 'roi' (input 1) and 'scales' (input 2) must remain FLOAT in ONNX opset >= 11
    fp32_protected: set[str] = set()
    for node in graph.node:
        if node.op_type == "Resize":
            for idx in (1, 2):
                if idx < len(node.input) and node.input[idx]:
                    fp32_protected.add(node.input[idx])

    for idx, init in enumerate(graph.initializer):
        if init.data_type == TensorProto.FLOAT and init.name not in fp32_protected:
            arr = numpy_helper.to_array(init)
            arr_fp16 = np.clip(arr, -65504.0, 65504.0).astype(np.float16)
            new_init = numpy_helper.from_array(arr_fp16, name=init.name)
            graph.initializer[idx].CopyFrom(new_init)

    for node in graph.node:
        if node.op_type == "Constant" and (
            not node.output or node.output[0] not in fp32_protected
        ):
            for attr in node.attribute:
                if attr.type == onnx.AttributeProto.TENSOR and attr.t.data_type == TensorProto.FLOAT:
                    arr = numpy_helper.to_array(attr.t)
                    arr_fp16 = np.clip(arr, -65504.0, 65504.0).astype(np.float16)
                    attr.t.CopyFrom(numpy_helper.from_array(arr_fp16, name=attr.t.name))
        elif node.op_type == "Cast":
            for attr in node.attribute:
                if attr.name == "to" and attr.i == TensorProto.FLOAT:
                    attr.i = TensorProto.FLOAT16

    # Clear intermediate value_info so ONNX / ORT infers FLOAT16 cleanly
    del graph.value_info[:]

    if keep_io_types:
        prepend_casts: list[Any] = []
        for inp in graph.input:
            if inp.type.tensor_type.elem_type == TensorProto.FLOAT:
                fp16_name = f"{inp.name}_fp16_in"
                for node in graph.node:
                    for i, in_name in enumerate(node.input):
                        if in_name == inp.name:
                            node.input[i] = fp16_name
                prepend_casts.append(
                    helper.make_node(
                        "Cast",
                        inputs=[inp.name],
                        outputs=[fp16_name],
                        name=f"Cast_in_{inp.name}",
                        to=TensorProto.FLOAT16,
                    )
                )
        for node in reversed(prepend_casts):
            graph.node.insert(0, node)

        append_casts: list[Any] = []
        for out in graph.output:
            if out.type.tensor_type.elem_type == TensorProto.FLOAT:
                fp16_name = f"{out.name}_fp16_out"
                for node in graph.node:
                    for i, out_name in enumerate(node.output):
                        if out_name == out.name:
                            node.output[i] = fp16_name
                append_casts.append(
                    helper.make_node(
                        "Cast",
                        inputs=[fp16_name],
                        outputs=[out.name],
                        name=f"Cast_out_{out.name}",
                        to=TensorProto.FLOAT,
                    )
                )
        graph.node.extend(append_casts)
    else:
        for inp in graph.input:
            if inp.type.tensor_type.elem_type == TensorProto.FLOAT:
                inp.type.tensor_type.elem_type = TensorProto.FLOAT16
        for out in graph.output:
            if out.type.tensor_type.elem_type == TensorProto.FLOAT:
                out.type.tensor_type.elem_type = TensorProto.FLOAT16

    return model_fp16


def _validate_onnx_proto_in_ort(model_proto: Any, keep_io_types: bool) -> bool:
    """If ``onnxruntime`` is installed, smoke-test the converted FP16 graph on CPU."""
    try:
        import onnxruntime as ort
    except ImportError:
        return True

    try:
        sess = ort.InferenceSession(
            model_proto.SerializeToString(),
            providers=["CPUExecutionProvider"],
        )
        in_meta = sess.get_inputs()[0]
        dtype = np.float32 if keep_io_types else np.float16
        dummy = np.zeros((1, 3, 64, 64), dtype=dtype)
        sess.run(None, {in_meta.name: dummy})
        return True
    except Exception:
        return False


def convert_onnx_to_fp16(
    fp32_onnx_path: str | Path,
    fp16_onnx_path: str | Path,
    keep_io_types: bool = True,
) -> Path:
    """Convert an FP32 ONNX model to FP16 with automatic multi-backend fallback.

    Tries ``onnxconverter_common.float16``, ``onnxruntime.transformers.float16``, and
    a pure-``onnx`` ``numpy_helper`` FP16 converter, verifying execution in ORT when
    available so version skew between ``onnx`` and ``onnxconverter-common`` never fails.
    """
    import onnx

    src_path = Path(fp32_onnx_path)
    dst_path = Path(fp16_onnx_path)
    dst_path.parent.mkdir(parents=True, exist_ok=True)

    base_model = onnx.load(str(src_path))
    converters = []

    try:
        from onnxconverter_common import float16 as occ_fp16

        converters.append(
            lambda m: occ_fp16.convert_float_to_float16(
                copy.deepcopy(m), keep_io_types=keep_io_types
            )
        )
    except ImportError:
        pass

    try:
        from onnxruntime.transformers import float16 as ort_fp16

        converters.append(
            lambda m: ort_fp16.convert_float_to_float16(
                copy.deepcopy(m), keep_io_types=keep_io_types
            )
        )
    except ImportError:
        pass

    converters.append(lambda m: _pure_onnx_convert_to_fp16(m, keep_io_types=keep_io_types))

    last_err: Exception | None = None
    for conv_fn in converters:
        try:
            candidate = conv_fn(base_model)
            if _validate_onnx_proto_in_ort(candidate, keep_io_types=keep_io_types):
                onnx.save(candidate, str(dst_path))
                return dst_path
        except Exception as exc:
            last_err = exc

    raise RuntimeError(f"Failed to convert {src_path} to FP16 ONNX: {last_err}")


def _maybe_preprocess_for_quant(src_path: Path, tmp_dir: Path) -> Path:
    """Run ORT ``quant_pre_process`` if available, falling back gracefully on shape quirks."""
    try:
        from onnxruntime.quantization.shape_inference import quant_pre_process
    except ImportError:
        return src_path

    pre_path = tmp_dir / "preprocessed.onnx"
    for skip_sym in (False, True):
        try:
            quant_pre_process(
                str(src_path),
                str(pre_path),
                skip_symbolic_shape=skip_sym,
            )
            if pre_path.exists():
                return pre_path
        except Exception:
            continue
    return src_path


def _find_grouped_conv_node_names(onnx_path: Path) -> list[str]:
    """Identify depthwise/grouped Conv node names (for ConvInteger CPU kernel fallback)."""
    try:
        import onnx
    except ImportError:
        return []

    model = onnx.load(str(onnx_path))
    grouped: list[str] = []
    for idx, node in enumerate(model.graph.node):
        if node.op_type == "Conv":
            for attr in node.attribute:
                if attr.name == "group" and attr.i > 1:
                    if node.name:
                        grouped.append(node.name)
                    else:
                        grouped.append(f"Conv_{idx}")
    return grouped


def quantize_onnx_dynamic_int8(
    fp32_onnx_path: str | Path,
    int8_onnx_path: str | Path,
) -> Path:
    """Apply dynamic INT8 weight quantization to an FP32 ONNX model."""
    import onnxruntime as ort
    from onnxruntime.quantization import QuantType, quantize_dynamic

    src_path = Path(fp32_onnx_path)
    dst_path = Path(int8_onnx_path)
    dst_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp_str:
        tmp_dir = Path(tmp_str)
        work_input = _maybe_preprocess_for_quant(src_path, tmp_dir)

        # Try full Conv/MatMul dynamic UINT8 weight quantization first; if ORT's CPU
        # ConvInteger kernel lacks grouped/depthwise Conv support, exclude grouped Convs
        # while still quantizing all 1x1 & standard 3x3 Convs (~95% of parameters).
        grouped_convs = _find_grouped_conv_node_names(work_input)
        attempts: list[tuple[Any, list[str]]] = [
            (QuantType.QUInt8, []),
            (QuantType.QUInt8, grouped_convs),
            (QuantType.QInt8, grouped_convs),
        ]

        last_err: Exception | None = None
        for w_type, excluded in attempts:
            try:
                quantize_dynamic(
                    model_input=str(work_input),
                    model_output=str(dst_path),
                    weight_type=w_type,
                    nodes_to_exclude=excluded if excluded else None,
                )
                sess = ort.InferenceSession(
                    str(dst_path), providers=["CPUExecutionProvider"]
                )
                in_name = sess.get_inputs()[0].name
                sess.run(None, {in_name: np.zeros((1, 3, 64, 64), dtype=np.float32)})
                return dst_path
            except Exception as exc:
                last_err = exc

    raise RuntimeError(f"Dynamic INT8 quantization failed for {src_path}: {last_err}")


def quantize_onnx_static_int8(
    fp32_onnx_path: str | Path,
    int8_onnx_path: str | Path,
    calibration_inputs: Sequence[np.ndarray],
) -> Path:
    """Apply static post-training QDQ INT8 quantization calibrated on real SAR tiles."""
    if not calibration_inputs:
        raise ValueError("calibration_inputs must contain at least one numpy array.")

    import onnxruntime as ort
    from onnxruntime.quantization import (
        CalibrationDataReader,
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quantize_static,
    )

    src_path = Path(fp32_onnx_path)
    dst_path = Path(int8_onnx_path)
    dst_path.parent.mkdir(parents=True, exist_ok=True)

    probe_sess = ort.InferenceSession(str(src_path), providers=["CPUExecutionProvider"])
    input_name = probe_sess.get_inputs()[0].name

    formatted_batches: list[np.ndarray] = []
    for arr in calibration_inputs:
        x = np.ascontiguousarray(arr, dtype=np.float32)
        if x.ndim == 3:
            x = x[np.newaxis, ...]
        if x.ndim != 4:
            raise ValueError(
                f"Expected 3D (C, H, W) or 4D (B, C, H, W) calibration sample, got {x.shape}."
            )
        formatted_batches.append(x)

    class _SARCalibrationReader(CalibrationDataReader):
        def __init__(self, name: str, batches: list[np.ndarray]) -> None:
            self._name = name
            self._batches = batches
            self._index = 0

        def get_next(self) -> dict[str, np.ndarray] | None:
            if self._index >= len(self._batches):
                return None
            item = {self._name: self._batches[self._index]}
            self._index += 1
            return item

        def rewind(self) -> None:
            self._index = 0

    with tempfile.TemporaryDirectory() as tmp_str:
        tmp_dir = Path(tmp_str)
        work_input = _maybe_preprocess_for_quant(src_path, tmp_dir)

        attempts = [
            (QuantType.QUInt8, QuantType.QInt8),
            (QuantType.QUInt8, QuantType.QUInt8),
        ]
        last_err: Exception | None = None
        for act_type, w_type in attempts:
            try:
                reader = _SARCalibrationReader(input_name, formatted_batches)
                quantize_static(
                    model_input=str(work_input),
                    model_output=str(dst_path),
                    calibration_data_reader=reader,
                    quant_format=QuantFormat.QDQ,
                    activation_type=act_type,
                    weight_type=w_type,
                    calibrate_method=CalibrationMethod.MinMax,
                )
                sess = ort.InferenceSession(
                    str(dst_path), providers=["CPUExecutionProvider"]
                )
                sess.run(None, {input_name: formatted_batches[0][:1]})
                return dst_path
            except Exception as exc:
                last_err = exc

    raise RuntimeError(f"Static INT8 quantization failed for {src_path}: {last_err}")


def _logits_to_water_prob(outputs: np.ndarray) -> np.ndarray:
    """Convert raw model outputs ``(B, 2, H, W)`` or ``(B, 1, H, W)`` to ``(B, H, W)`` float32 probs."""
    arr = np.asarray(outputs, dtype=np.float32)
    if arr.ndim == 4 and arr.shape[1] >= 2:
        shifted = arr - np.max(arr, axis=1, keepdims=True)
        exp_scores = np.exp(shifted)
        probs = exp_scores[:, 1] / np.maximum(np.sum(exp_scores, axis=1), 1e-12)
        return probs.astype(np.float32, copy=False)
    if arr.ndim == 4 and arr.shape[1] == 1:
        ch = arr[:, 0]
        if float(np.min(ch)) < -1e-4 or float(np.max(ch)) > 1.0 + 1e-4:
            ch = 1.0 / (1.0 + np.exp(-ch))
        return np.clip(ch, 0.0, 1.0).astype(np.float32, copy=False)
    if arr.ndim == 3:
        return np.clip(arr, 0.0, 1.0).astype(np.float32, copy=False)
    raise ValueError(f"Unexpected model output shape {arr.shape}.")


class SARInferenceRunner:
    """Unified edge/cloud SAR water probability inference runner.

    Accepts an in-memory ``nn.Module`` / ``ScriptModule``, a ``.pt`` checkpoint or
    TorchScript file, or an ``.onnx`` file / byte buffer across ``torch``,
    ``onnxruntime``, and ``opencv_dnn`` (``cv2.dnn.readNetFromONNX``) backends.

    Calling ``runner(features)`` with ``(3, H, W)`` or ``(B, 3, H, W)`` float32 arrays
    returns ``(H, W)`` or ``(B, H, W)`` float32 water probabilities in ``[0, 1]``,
    plugging directly into ``predict_geotiff_streaming(..., predictor_fn=runner)``.
    """

    def __init__(
        self,
        model_or_path: nn.Module | str | Path | bytes | bytearray | io.BytesIO,
        backend: str = "auto",
        device: str | torch.device = "cpu",
        providers: Sequence[str] | None = None,
        num_threads: int | None = None,
    ) -> None:
        valid_backends = ("auto", "torch", "onnxruntime", "opencv_dnn")
        if backend not in valid_backends:
            raise ValueError(
                f"Unsupported backend {backend!r}. Expected one of {valid_backends}."
            )

        self.device = str(device)
        self._torch_device = torch.device(device)
        self._model: nn.Module | None = None
        self._session: Any = None
        self._input_name: str = "sar_features"
        self._input_dtype: Any = np.float32
        self._net: Any = None
        self.backend: str = backend

        if isinstance(model_or_path, nn.Module):
            if backend not in ("auto", "torch"):
                raise ValueError(
                    f"nn.Module requires backend='auto' or 'torch', got {backend!r}."
                )
            self.backend = "torch"
            self._model = model_or_path.to(self._torch_device).eval()
            return

        if isinstance(model_or_path, (bytes, bytearray, io.BytesIO)):
            raw = (
                model_or_path.getvalue()
                if isinstance(model_or_path, io.BytesIO)
                else bytes(model_or_path)
            )
            if backend == "torch" or (backend == "auto" and raw[:2] == b"PK"):
                self._init_torch_from_source(io.BytesIO(raw))
            else:
                self._init_onnx_from_source(
                    raw, backend=backend, providers=providers, num_threads=num_threads
                )
            return

        path = Path(model_or_path)
        if not path.exists():
            raise FileNotFoundError(f"Model weight artifact not found: {path}")

        suffix = path.suffix.lower()
        if suffix == ".onnx" or backend in ("onnxruntime", "opencv_dnn"):
            self._init_onnx_from_source(
                path, backend=backend, providers=providers, num_threads=num_threads
            )
        else:
            self._init_torch_from_source(path)

    def _init_torch_from_source(self, src: Path | io.BytesIO) -> None:
        self.backend = "torch"
        try:
            model, _ = load_checkpoint(src, map_location=self._torch_device)
            self._model = model.to(self._torch_device).eval()
        except Exception:
            if isinstance(src, io.BytesIO):
                src.seek(0)
                scripted = torch.jit.load(src, map_location=self._torch_device)
            else:
                scripted = torch.jit.load(str(src), map_location=self._torch_device)
            self._model = scripted.to(self._torch_device).eval()

    def _init_onnx_from_source(
        self,
        src: Path | bytes,
        backend: str,
        providers: Sequence[str] | None,
        num_threads: int | None,
    ) -> None:
        if backend in ("auto", "onnxruntime"):
            try:
                import onnxruntime as ort

                sess_opts = ort.SessionOptions()
                if num_threads is not None and num_threads > 0:
                    sess_opts.intra_op_num_threads = int(num_threads)

                if providers is not None:
                    prov_list = list(providers)
                else:
                    avail = ort.get_available_providers()
                    if self.device.startswith("cuda") and "CUDAExecutionProvider" in avail:
                        prov_list = ["CUDAExecutionProvider", "CPUExecutionProvider"]
                    else:
                        prov_list = ["CPUExecutionProvider"]

                model_arg: str | bytes = str(src) if isinstance(src, Path) else src
                self._session = ort.InferenceSession(
                    model_arg, sess_options=sess_opts, providers=prov_list
                )
                in_meta = self._session.get_inputs()[0]
                self._input_name = in_meta.name
                self._input_dtype = (
                    np.float16 if "float16" in str(in_meta.type).lower() else np.float32
                )
                self.backend = "onnxruntime"
                return
            except ImportError:
                if backend == "onnxruntime":
                    raise

        # Fallback (or explicit backend="opencv_dnn") using OpenCV DNN module
        import cv2

        if isinstance(src, Path):
            self._net = cv2.dnn.readNetFromONNX(str(src))
        else:
            buf_arr = np.frombuffer(src, dtype=np.uint8)
            self._net = cv2.dnn.readNetFromONNX(buf_arr)
        if hasattr(self._net, "enableWinograd"):
            self._net.enableWinograd(False)
        self.backend = "opencv_dnn"

    def __call__(self, features: np.ndarray | torch.Tensor) -> np.ndarray:
        if isinstance(features, torch.Tensor):
            arr = features.detach().cpu().numpy()
        else:
            arr = np.asarray(features)

        squeeze_batch = False
        if arr.ndim == 3:
            squeeze_batch = True
            arr = arr[np.newaxis, ...]
        elif arr.ndim != 4:
            raise ValueError(
                f"Expected 3D (C, H, W) or 4D (B, C, H, W) input features, got {arr.shape}."
            )

        x = np.ascontiguousarray(arr, dtype=np.float32)

        if self.backend == "torch":
            assert self._model is not None
            with torch.no_grad():
                tensor_in = torch.from_numpy(x).to(self._torch_device)
                raw_out = self._model(tensor_in).detach().cpu().numpy()
        elif self.backend == "onnxruntime":
            x_ort = x.astype(self._input_dtype, copy=False)
            raw_out = self._session.run(None, {self._input_name: x_ort})[0]
        elif self.backend == "opencv_dnn":
            self._net.setInput(x)
            raw_out = self._net.forward()
        else:
            raise RuntimeError(f"Uninitialized runner backend {self.backend!r}.")

        probs = _logits_to_water_prob(raw_out)
        return probs[0] if squeeze_batch else probs


def verify_numerical_parity(
    ref_model: nn.Module,
    candidate_runner: SARInferenceRunner,
    sample_input: np.ndarray,
) -> dict[str, float]:
    """Compare foreground water probability outputs of ``ref_model`` vs ``candidate_runner``."""
    was_training = ref_model.training
    try:
        param_device = next(ref_model.parameters()).device
    except StopIteration:
        param_device = torch.device("cpu")

    ref_runner = SARInferenceRunner(ref_model, backend="torch", device=param_device)
    try:
        ref_probs = ref_runner(sample_input)
    finally:
        ref_model.train(was_training)

    cand_probs = candidate_runner(sample_input)
    if ref_probs.shape != cand_probs.shape:
        raise ValueError(
            f"Parity shape mismatch: reference {ref_probs.shape} vs candidate {cand_probs.shape}."
        )

    diff = np.abs(ref_probs.astype(np.float64) - cand_probs.astype(np.float64))
    return {
        "prob_max_abs_diff": float(np.max(diff)),
        "prob_mean_abs_diff": float(np.mean(diff)),
    }
