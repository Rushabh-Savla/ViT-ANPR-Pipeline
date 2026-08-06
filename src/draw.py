"""Pure OpenCV drawing helpers for ANPR frame visualisation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True, slots=True)
class OverlayMetrics:
    """Frame-level metrics displayed in the output video."""

    fps: float
    pipeline_latency_ms: float
    gpu_name: str = "CUDA"
    gpu_utilization_percent: float | None = None
    gpu_memory_mb: float | None = None


class FrameDrawer:
    """Draw detection annotations and runtime overlays without inference."""

    vehicle_color = (0, 220, 0)
    plate_color = (0, 165, 255)
    text_color = (255, 255, 255)

    @staticmethod
    def _label(image: np.ndarray, text: str, origin: tuple[int, int], color: tuple[int, int, int]) -> None:
        x, y = origin
        (width, height), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        top = max(0, y - height - baseline - 6)
        cv2.rectangle(image, (x, top), (x + width + 8, y + 2), color, cv2.FILLED)
        cv2.putText(image, text, (x + 4, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.55, FrameDrawer.text_color, 2, cv2.LINE_AA)

    def vehicle(self, image: np.ndarray, detection: dict[str, Any]) -> None:
        """Draw one vehicle annotation."""
        x1, y1, x2, y2 = (int(value) for value in detection["box"])
        cv2.rectangle(image, (x1, y1), (x2, y2), self.vehicle_color, 2)
        self._label(image, f"{detection['class_name']} {float(detection['confidence']):.2f}", (x1, y1), self.vehicle_color)

    def plate(self, image: np.ndarray, box: tuple[float, float, float, float], text: str, confidence: float) -> None:
        """Draw one plate annotation in frame coordinates."""
        x1, y1, x2, y2 = (int(value) for value in box)
        cv2.rectangle(image, (x1, y1), (x2, y2), self.plate_color, 2)
        label = f"{text or 'UNREADABLE'} {confidence:.2f}"
        self._label(image, label, (x1, y1), self.plate_color)

    def metrics(self, image: np.ndarray, metrics: OverlayMetrics, show_gpu_metrics: bool) -> None:
        """Draw fps, latency, and optional CUDA telemetry at the top-left."""
        lines = [f"FPS: {metrics.fps:.1f}", f"Latency: {metrics.pipeline_latency_ms:.1f} ms", f"GPU: {metrics.gpu_name}"]
        if show_gpu_metrics and metrics.gpu_utilization_percent is not None:
            lines.append(f"GPU util: {metrics.gpu_utilization_percent:.0f}%")
        if show_gpu_metrics and metrics.gpu_memory_mb is not None:
            lines.append(f"GPU memory: {metrics.gpu_memory_mb:.0f} MB")
        for index, line in enumerate(lines):
            y = 28 + index * 25
            cv2.putText(image, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(image, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, self.text_color, 1, cv2.LINE_AA)
