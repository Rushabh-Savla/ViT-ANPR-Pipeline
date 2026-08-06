"""Typed configuration for the ViT-ANPR-Pipeline application."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True, slots=True)
class PathsConfig:
    """Filesystem locations used by the application."""

    root: Path = PROJECT_ROOT
    vehicle_model: Path = PROJECT_ROOT / "models" / "vehicle_detector.onnx"
    plate_model: Path = PROJECT_ROOT / "models" / "plate_detector.onnx"
    ocr_model: Path = PROJECT_ROOT / "models" / "ocr.onnx"
    input_videos: Path = PROJECT_ROOT / "input" / "videos"
    input_images: Path = PROJECT_ROOT / "input" / "images"
    output_videos: Path = PROJECT_ROOT / "output" / "videos"
    vehicle_crops: Path = PROJECT_ROOT / "output" / "crops" / "vehicles"
    plate_crops: Path = PROJECT_ROOT / "output" / "crops" / "plates"
    logs: Path = PROJECT_ROOT / "output" / "logs"

    def create_output_directories(self) -> None:
        """Create all writable output directories."""
        for directory in (
            self.output_videos,
            self.vehicle_crops,
            self.plate_crops,
            self.logs,
        ):
            directory.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True, slots=True)
class DetectionConfig:
    """Detection thresholds and model geometry."""

    input_width: int = 640
    input_height: int = 640
    vehicle_confidence_threshold: float = 0.35
    plate_confidence_threshold: float = 0.30
    nms_iou_threshold: float = 0.45
    max_detections: int = 100
    vehicle_class_names: tuple[str, ...] = ("car", "motorcycle", "bus", "truck")


@dataclass(frozen=True, slots=True)
class OCRConfig:
    """OCR input and decoding settings."""

    input_width: int = 128
    input_height: int = 64
    alphabet: str = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_"
    padding_character: str = "_"


@dataclass(frozen=True, slots=True)
class RuntimeConfig:
    """ONNX Runtime execution and workload settings."""

    require_cuda: bool = True
    intra_op_num_threads: int = 1
    inter_op_num_threads: int = 1
    vehicle_batch_size: int = 1
    plate_batch_size: int = 16
    ocr_batch_size: int = 32
    warmup_iterations: int = 3


@dataclass(frozen=True, slots=True)
class OutputConfig:
    """Video annotations and crop persistence settings."""

    codec: str = "mp4v"
    save_vehicle_crops: bool = False
    save_plate_crops: bool = False
    max_saved_crops: int = 1_000
    show_gpu_metrics: bool = True


@dataclass(frozen=True, slots=True)
class AppConfig:
    """Complete immutable application configuration."""

    paths: PathsConfig = field(default_factory=PathsConfig)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    ocr: OCRConfig = field(default_factory=OCRConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    output: OutputConfig = field(default_factory=OutputConfig)

