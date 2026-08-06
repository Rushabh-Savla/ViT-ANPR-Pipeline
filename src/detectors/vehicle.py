"""Vehicle detector built on ONNX Runtime CUDA."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from config import DetectionConfig, RuntimeConfig
from utils import clip_box, create_session, decode_yolo, prepare_yolo_batch, run_batched, validate_image, yolo_rows


class VehicleDetector:
    """Detect cars, motorcycles, buses, and trucks in BGR images."""

    def __init__(self, model_path: Path, detection_config: DetectionConfig, runtime_config: RuntimeConfig) -> None:
        self.config = detection_config
        self.session = create_session(model_path, runtime_config.require_cuda, runtime_config.intra_op_num_threads, runtime_config.inter_op_num_threads)
        self.input_name = self.session.get_inputs()[0].name

    def predict(self, image: np.ndarray) -> list[dict[str, Any]]:
        """Return vehicle detections for one image."""
        return self.predict_batch([image])[0]

    def predict_batch(self, images: Sequence[np.ndarray]) -> list[list[dict[str, Any]]]:
        """Return vehicle detections for a batch of BGR images."""
        if not images:
            return []
        tensor, metadata = prepare_yolo_batch(images, self.config.input_width, self.config.input_height)
        output = run_batched(self.session, self.input_name, tensor)
        rows = yolo_rows(output)
        print("=" * 60)
        print("Raw output shape:", output.shape)
        print("Rows shape:", rows.shape)
        print()

        prediction = rows[0]

        print("First prediction row:")
        print(prediction[0])

        print()

        print("Min :", prediction.min())
        print("Max :", prediction.max())
        print("Mean:", prediction.mean())

        print()

        print("First 5 rows:")
        print(prediction[:5])
        prediction = rows[0]

        print("=" * 60)
        print("Prediction shape:", prediction.shape)

        print("\nFirst detection:")
        print(prediction[0])

        print("\nFirst 10 confidence columns:")
        print(prediction[0][4:14])

        print("\nMaximum values per column:")
        print(prediction.max(axis=0)[:20])

        print("=" * 60)
        if rows.shape[0] != len(images):
            raise ValueError(f"Vehicle model returned batch {rows.shape[0]} for input batch {len(images)}.")
        result: list[list[dict[str, Any]]] = []
        for prediction, info in zip(rows, metadata, strict=True):
            detections = decode_yolo(prediction, info, self.config.vehicle_confidence_threshold, self.config.nms_iou_threshold, self.config.max_detections, 80)
            COCO = {
                2: "car",
                3: "motorcycle",
                5: "bus",
                7: "truck",
            }

            filtered = []

            for detection in detections:
                if detection["class_id"] in COCO:
                    detection["class_name"] = COCO[detection["class_id"]]
                    filtered.append(detection)

            detections = filtered

            result.append(detections)
        return result

    @staticmethod
    def crop(image: np.ndarray, box: Sequence[float]) -> np.ndarray | None:
        """Return a safe vehicle crop, or None when the box is outside the image."""
        validate_image(image)
        clipped = clip_box(box, image.shape[1], image.shape[0])
        if clipped is None:
            return None
        x1, y1, x2, y2 = clipped
        return image[y1:y2, x1:x2]

    @staticmethod
    def draw(image: np.ndarray, detection: dict[str, Any], color: tuple[int, int, int] = (0, 200, 0)) -> None:
        """Draw a vehicle box and label in-place."""
        x1, y1, x2, y2 = (int(value) for value in detection["box"])
        label = f"{detection['class_name']} {float(detection['confidence']):.2f}"
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        cv2.putText(image, label, (x1, max(22, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)

    @staticmethod
    def count(detections: Sequence[dict[str, Any]]) -> dict[str, int]:
        """Return counts grouped by detected vehicle class."""
        counts: dict[str, int] = {}
        for detection in detections:
            name = str(detection["class_name"])
            counts[name] = counts.get(name, 0) + 1
        return counts
