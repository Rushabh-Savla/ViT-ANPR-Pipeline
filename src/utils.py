"""Shared ONNX Runtime, image preprocessing, and YOLO postprocessing utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import onnxruntime as ort


@dataclass(frozen=True, slots=True)
class LetterboxInfo:
    """Geometry required to map letterboxed coordinates to source coordinates."""

    scale: float
    pad_x: int
    pad_y: int
    source_width: int
    source_height: int


def create_session(
    model_path: Path,
    require_cuda: bool,
    intra_threads: int,
    inter_threads: int,
) -> ort.InferenceSession:
    """Load an ONNX model with CUDA first and verify the selected provider."""

    if not model_path.is_file():
        raise FileNotFoundError(f"ONNX model does not exist: {model_path}")

    options = ort.SessionOptions()

    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    # Reduce memory usage
    options.enable_mem_pattern = False
    options.enable_cpu_mem_arena = False
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

    options.intra_op_num_threads = intra_threads
    options.inter_op_num_threads = inter_threads

    providers = [
        (
            "CUDAExecutionProvider",
            {
                "device_id": 0,
                "arena_extend_strategy": "kSameAsRequested",
                "gpu_mem_limit": 1024 * 1024 * 1024,   # 1 GB
                "cudnn_conv_algo_search": "HEURISTIC",
                "do_copy_in_default_stream": True,
            },
        ),
        "CPUExecutionProvider",
    ]

    session = ort.InferenceSession(
        str(model_path),
        sess_options=options,
        providers=providers,
    )

    if require_cuda and "CUDAExecutionProvider" not in session.get_providers():
        raise RuntimeError(
            "CUDAExecutionProvider was not selected. Install onnxruntime-gpu and a compatible CUDA/cuDNN runtime."
        )

    return session

def run_batched(session: ort.InferenceSession, input_name: str, tensor: np.ndarray) -> np.ndarray:
    """Run an ONNX input batch, honoring a model's static batch dimension when present."""
    if tensor.ndim < 1 or tensor.shape[0] == 0:
        raise ValueError("ONNX inference requires a non-empty batch.")
    model_batch = session.get_inputs()[0].shape[0]
    if not isinstance(model_batch, int) or model_batch <= 0:
        return np.asarray(session.run(None, {input_name: tensor})[0])
    outputs: list[np.ndarray] = []
    for start in range(0, tensor.shape[0], model_batch):
        chunk = tensor[start : start + model_batch]
        actual_size = chunk.shape[0]
        if actual_size < model_batch:
            padding = np.repeat(chunk[-1:], model_batch - actual_size, axis=0)
            chunk = np.concatenate((chunk, padding), axis=0)
        output = np.asarray(session.run(None, {input_name: chunk})[0])
        outputs.append(output[:actual_size])
    return np.concatenate(outputs, axis=0)


def letterbox(image: np.ndarray, width: int, height: int) -> tuple[np.ndarray, LetterboxInfo]:
    """Resize an image without distortion and pad it to the requested geometry."""
    validate_image(image)
    source_height, source_width = image.shape[:2]
    scale = min(width / source_width, height / source_height)
    resized_width = max(1, int(round(source_width * scale)))
    resized_height = max(1, int(round(source_height * scale)))
    resized = cv2.resize(image, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)
    pad_x = (width - resized_width) // 2
    pad_y = (height - resized_height) // 2
    canvas = np.full((height, width, 3), 114, dtype=np.uint8)
    canvas[pad_y : pad_y + resized_height, pad_x : pad_x + resized_width] = resized
    return canvas, LetterboxInfo(scale, pad_x, pad_y, source_width, source_height)


def prepare_yolo_batch(images: Sequence[np.ndarray], width: int, height: int) -> tuple[np.ndarray, list[LetterboxInfo]]:
    """Convert BGR source images to a contiguous normalized NCHW YOLO batch."""
    if not images:
        raise ValueError("Cannot preprocess an empty image batch.")
    prepared: list[np.ndarray] = []
    metadata: list[LetterboxInfo] = []
    for image in images:
        boxed, info = letterbox(image, width, height)
        rgb = cv2.cvtColor(boxed, cv2.COLOR_BGR2RGB)
        prepared.append(np.transpose(rgb, (2, 0, 1)))
        metadata.append(info)
    tensor = np.ascontiguousarray(np.stack(prepared), dtype=np.float32) / 255.0
    return tensor, metadata


def validate_image(image: np.ndarray) -> None:
    """Raise a clear error for invalid OpenCV images."""
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Image is empty or invalid.")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected a BGR image with shape HxWx3, got {image.shape}.")


def clip_box(box: Sequence[float], image_width: int, image_height: int) -> tuple[int, int, int, int] | None:
    """Round and clip an XYXY box. Return None when it has no drawable area."""
    x1, y1, x2, y2 = (int(round(value)) for value in box)
    x1 = max(0, min(x1, image_width - 1))
    y1 = max(0, min(y1, image_height - 1))
    x2 = max(0, min(x2, image_width))
    y2 = max(0, min(y2, image_height))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def nms_xyxy(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float, max_detections: int) -> np.ndarray:
    """Run deterministic class-agnostic NMS on XYXY boxes."""
    if boxes.size == 0:
        return np.empty(0, dtype=np.int64)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size and len(keep) < max_detections:
        current = int(order[0])
        keep.append(current)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(boxes[current, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[current, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[current, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[current, 3], boxes[rest, 3])
        intersection = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        current_area = (boxes[current, 2] - boxes[current, 0]) * (boxes[current, 3] - boxes[current, 1])
        rest_area = (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1])
        iou = intersection / np.maximum(current_area + rest_area - intersection, 1e-6)
        order = rest[iou <= iou_threshold]
    return np.asarray(keep, dtype=np.int64)


def yolo_rows(raw_output: np.ndarray) -> np.ndarray:
    """Normalize common YOLO ONNX output layouts to BxNxC prediction rows."""
    output = np.asarray(raw_output)
    if output.ndim == 2:
        output = output[None, ...]
    if output.ndim != 3:
        raise ValueError(f"Unsupported YOLO output shape: {output.shape}")
    if output.shape[1] < output.shape[2] and output.shape[1] <= 256:
        output = np.transpose(output, (0, 2, 1))
    if output.shape[-1] < 5:
        raise ValueError(f"YOLO output has too few channels: {output.shape}")
    return output.astype(np.float32, copy=False)


def decode_yolo(
    predictions: np.ndarray,
    info: LetterboxInfo,
    confidence_threshold: float,
    iou_threshold: float,
    max_detections: int,
    class_count: int,
) -> list[dict[str, object]]:
    """Decode an Ultralytics-style YOLO output into source-image detections."""
    rows = predictions
    channels = rows.shape[1]
    if channels == 4 + class_count:
        class_scores = rows[:, 4 : 4 + class_count]
        class_ids = class_scores.argmax(axis=1)
        confidences = class_scores[np.arange(rows.shape[0]), class_ids]
    elif channels >= 5 + class_count:
        objectness = rows[:, 4]
        class_scores = rows[:, 5 : 5 + class_count]
        class_ids = class_scores.argmax(axis=1)
        confidences = objectness * class_scores[np.arange(rows.shape[0]), class_ids]
    else:
        raise ValueError(f"YOLO output channels ({channels}) do not match {class_count} classes.")
    #selected = confidences >= confidence_threshold
    #if not np.any(selected):
    #    return []
    print("=" * 60)
    print("Confidence threshold:", confidence_threshold)
    print("Max confidence:", confidences.max())
    print("Top 20 confidences:")
    print(np.sort(confidences)[-20:])
    print("=" * 60)

    selected = confidences >= confidence_threshold

    if not np.any(selected):
        print("ALL DETECTIONS REMOVED!")
        return []
    rows = rows[selected]
    confidences = confidences[selected]
    class_ids = class_ids[selected]
    centers_x, centers_y, widths, heights = rows[:, 0], rows[:, 1], rows[:, 2], rows[:, 3]
    boxes = np.column_stack((centers_x - widths / 2, centers_y - heights / 2, centers_x + widths / 2, centers_y + heights / 2))
    boxes[:, [0, 2]] = (boxes[:, [0, 2]] - info.pad_x) / info.scale
    boxes[:, [1, 3]] = (boxes[:, [1, 3]] - info.pad_y) / info.scale
    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, info.source_width)
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, info.source_height)
    kept = nms_xyxy(boxes, confidences, iou_threshold, max_detections)
    return [
        {"box": tuple(float(value) for value in boxes[index]), "confidence": float(confidences[index]), "class_id": int(class_ids[index])}
        for index in kept
    ]
