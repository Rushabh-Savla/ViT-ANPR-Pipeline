"""Number-plate detector built on ONNX Runtime CUDA."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from config import DetectionConfig, RuntimeConfig
from utils import clip_box, create_session, decode_yolo, prepare_yolo_batch, run_batched, validate_image, yolo_rows


class PlateDetector:
    """Detect number plates within BGR vehicle crops."""

    def __init__(self, model_path: Path, detection_config: DetectionConfig, runtime_config: RuntimeConfig) -> None:
        self.config = detection_config
        self.session = create_session(model_path, runtime_config.require_cuda, runtime_config.intra_op_num_threads, runtime_config.inter_op_num_threads)
        self.input_name = self.session.get_inputs()[0].name

    def predict(self, image: np.ndarray) -> list[dict[str, Any]]:
        """Return plate detections for one image."""
        return self.predict_batch([image])[0]

    def predict_batch(self, images: Sequence[np.ndarray]) -> list[list[dict[str, Any]]]:
        """Return plate detections for a batch of BGR vehicle images."""
        if not images:
            return []
        tensor, metadata = prepare_yolo_batch(images, self.config.input_width, self.config.input_height)
        output = run_batched(self.session, self.input_name, tensor)
        rows = yolo_rows(output)
        if rows.shape[0] != len(images):
            raise ValueError(f"Plate model returned batch {rows.shape[0]} for input batch {len(images)}.")
        result: list[list[dict[str, Any]]] = []
        for prediction, info in zip(rows, metadata, strict=True):
            decoded = decode_yolo(prediction, info, self.config.plate_confidence_threshold, self.config.nms_iou_threshold, self.config.max_detections, 1)
            result.append([{"box": detection["box"], "confidence": detection["confidence"]} for detection in decoded])
        return result

    @staticmethod
    def crop(image: np.ndarray, box: Sequence[float]) -> np.ndarray | None:
        """Return a safe plate crop, or None when the box is invalid."""
        validate_image(image)
        clipped = clip_box(box, image.shape[1], image.shape[0])
        if clipped is None:
            return None
        x1, y1, x2, y2 = clipped
        return image[y1:y2, x1:x2]

    @staticmethod
    def draw(image: np.ndarray, detection: dict[str, Any], offset: tuple[int, int] = (0, 0), color: tuple[int, int, int] = (0, 165, 255)) -> None:
        """Draw a plate box in-place, optionally translating crop-local coordinates."""
        ox, oy = offset
        x1, y1, x2, y2 = (int(value) for value in detection["box"])
        cv2.rectangle(image, (x1 + ox, y1 + oy), (x2 + ox, y2 + oy), color, 2)
