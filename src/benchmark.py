"""Latency and NVIDIA GPU telemetry collection for the ANPR pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter
from typing import Iterator

import numpy as np


@dataclass(slots=True)
class LatencyStats:
    """Accumulate durations in milliseconds and expose summary statistics."""

    values_ms: list[float] = field(default_factory=list)

    def add(self, duration_ms: float) -> None:
        """Record one non-negative duration."""
        self.values_ms.append(max(0.0, duration_ms))

    def summary(self) -> dict[str, float]:
        """Return average, min, max, standard deviation, and count."""
        if not self.values_ms:
            return {"count": 0.0, "average_ms": 0.0, "minimum_ms": 0.0, "maximum_ms": 0.0, "stddev_ms": 0.0}
        values = np.asarray(self.values_ms, dtype=np.float64)
        return {"count": float(values.size), "average_ms": float(values.mean()), "minimum_ms": float(values.min()), "maximum_ms": float(values.max()), "stddev_ms": float(values.std())}


class NvidiaTelemetry:
    """Best-effort NVIDIA telemetry; pipeline operation does not depend on NVML."""

    def __init__(self) -> None:
        self._pynvml = None
        self._handle = None
        self.name = "CUDA"
        self.peak_memory_mb = 0.0
        try:
            import pynvml

            pynvml.nvmlInit()
            self._pynvml = pynvml
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            self.name = pynvml.nvmlDeviceGetName(self._handle)
            if isinstance(self.name, bytes):
                self.name = self.name.decode("utf-8", errors="replace")
        except Exception:
            self._pynvml = None
            self._handle = None

    def sample(self) -> tuple[float | None, float | None]:
        """Return current utilization percent and used memory MB."""
        if self._pynvml is None or self._handle is None:
            return None, None
        try:
            utilization = float(self._pynvml.nvmlDeviceGetUtilizationRates(self._handle).gpu)
            memory_mb = float(self._pynvml.nvmlDeviceGetMemoryInfo(self._handle).used) / (1024 * 1024)
            self.peak_memory_mb = max(self.peak_memory_mb, memory_mb)
            return utilization, memory_mb
        except Exception:
            return None, None

    def close(self) -> None:
        """Release NVML when it was initialized successfully."""
        if self._pynvml is not None:
            try:
                self._pynvml.nvmlShutdown()
            except Exception:
                pass


class Benchmark:
    """Collect latency, throughput, and GPU statistics for a video run."""

    def __init__(self) -> None:
        self.vehicle = LatencyStats()
        self.plate = LatencyStats()
        self.ocr = LatencyStats()
        self.drawing = LatencyStats()
        self.pipeline = LatencyStats()
        self.inference = LatencyStats()
        self.frames = 0
        self.telemetry = NvidiaTelemetry()
        self._started_at = perf_counter()

    def timed(self, category: str) -> Iterator[None]:
        """Context manager-like generator retained for direct measurement use."""
        raise RuntimeError("Use measure(category) as a context manager.")

    def measure(self, category: str):
        """Create a context manager that records one category duration."""
        benchmark = self

        class Measurement:
            def __enter__(self) -> None:
                self.started = perf_counter()

            def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
                duration = (perf_counter() - self.started) * 1000.0
                stats = getattr(benchmark, category)
                stats.add(duration)

        return Measurement()

    def complete_frame(self) -> None:
        """Record a completed frame and refresh peak GPU memory."""
        self.frames += 1
        self.telemetry.sample()

    def report(self) -> dict[str, object]:
        """Return serializable benchmark metrics."""
        elapsed = max(perf_counter() - self._started_at, 1e-9)
        utilization, memory = self.telemetry.sample()
        return {
            "frames": self.frames,
            "elapsed_seconds": elapsed,
            "throughput_fps": self.frames / elapsed,
            "vehicle_latency": self.vehicle.summary(),
            "plate_latency": self.plate.summary(),
            "ocr_latency": self.ocr.summary(),
            "drawing_latency": self.drawing.summary(),
            "pipeline_latency": self.pipeline.summary(),
            "inference_latency": self.inference.summary(),
            "gpu": {"name": self.telemetry.name, "utilization_percent": utilization, "memory_mb": memory, "peak_memory_mb": self.telemetry.peak_memory_mb},
        }

    def close(self) -> None:
        """Close external telemetry resources."""
        self.telemetry.close()
