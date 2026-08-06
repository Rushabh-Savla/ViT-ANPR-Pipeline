"""Frame-level vehicle detection, plate detection, OCR, and annotation pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Any

import cv2
import numpy as np

from benchmark import Benchmark
from config import AppConfig
from draw import FrameDrawer, OverlayMetrics
from ocr import OCR
from detectors.vehicle import VehicleDetector
from detectors.plate import PlateDetector
from utils import clip_box, validate_image

@dataclass(slots=True)
class PlateRecognition:
    """A plate result represented in original frame coordinates."""

    vehicle: dict[str, Any]
    plate_box: tuple[float, float, float, float]
    plate_confidence: float
    text: str
    ocr_confidence: float


class ANPRPipeline:
    """Reusable GPU ANPR pipeline for BGR video frames."""

    def __init__(self, config: AppConfig, benchmark: Benchmark | None = None) -> None:
        self.config = config
        self.benchmark = benchmark or Benchmark()
        self.vehicle_detector = VehicleDetector(config.paths.vehicle_model, config.detection, config.runtime)
        self.plate_detector = PlateDetector(config.paths.plate_model, config.detection, config.runtime)
        self.ocr = OCR(config.paths.ocr_model, config.ocr, config.runtime)
        self.drawer = FrameDrawer()
        self._frame_index = 0
        self._warm_up()

    def _warm_up(self) -> None:
        """Run all models on synthetic images so first video frame is not cold."""
        frame = np.zeros((self.config.detection.input_height, self.config.detection.input_width, 3), dtype=np.uint8)
        plate = np.zeros((self.config.ocr.input_height, self.config.ocr.input_width, 3), dtype=np.uint8)
        for _ in range(self.config.runtime.warmup_iterations):
            self.vehicle_detector.predict(frame)
            self.plate_detector.predict(frame)
            self.ocr.recognize(plate)

    @staticmethod
    def _frame_box(local_box: tuple[float, float, float, float], vehicle_box: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
        """Translate vehicle-crop-local plate coordinates to frame coordinates."""
        return (local_box[0] + vehicle_box[0], local_box[1] + vehicle_box[1], local_box[2] + vehicle_box[0], local_box[3] + vehicle_box[1])

    def _save_crop(self, crop: np.ndarray, kind: str, index: int) -> None:
        """Persist an optional crop with bounded output growth."""
        if index >= self.config.output.max_saved_crops:
            return
        directory = self.config.paths.vehicle_crops if kind == "vehicle" else self.config.paths.plate_crops
        filename = directory / f"frame_{self._frame_index:06d}_{kind}_{index:03d}.jpg"
        cv2.imwrite(str(filename), crop)

    def process(self, frame: np.ndarray) -> tuple[np.ndarray, list[PlateRecognition], float]:
        """Run complete ANPR on one BGR frame and return annotated frame, records, and latency."""
        validate_image(frame)
        started = perf_counter()
        annotated = frame.copy()
        with self.benchmark.measure("vehicle"):
            vehicles = self.vehicle_detector.predict(frame)
            print("=" * 60)
            print("Vehicles:", len(vehicles))

            for i, vehicle in enumerate(vehicles[:10]):
                print(vehicle)
            print("Vehicles detected:", len(vehicles))

        vehicle_crops = []
        valid_vehicles = []

        for index, vehicle in enumerate(vehicles):

            crop = self.vehicle_detector.crop(frame, vehicle["box"])

            if crop is None:
                continue

            if index == 0:
                cv2.imwrite("debug_vehicle.jpg", crop)

            valid_vehicles.append(vehicle)
            vehicle_crops.append(crop)

            print("Vehicle crop:", crop.shape)

            if self.config.output.save_vehicle_crops:
                self._save_crop(crop, "vehicle", index)
                

        with self.benchmark.measure("plate"):
            plate_groups = self.plate_detector.predict_batch(vehicle_crops)

        print("Plate groups:", len(plate_groups))

        pending = []

        for vehicle, vehicle_crop, plates in zip(
            valid_vehicles,
            vehicle_crops,
            plate_groups,
            strict=True,
        ):

            print("Plates found:", len(plates))

            for plate in plates:

                crop = self.plate_detector.crop(
                    vehicle_crop,
                    plate["box"],
                )

                if crop is None:
                    continue

                cv2.imwrite("debug_plate.jpg", crop)

                pending.append(
                    (
                        vehicle,
                        plate,
                        crop,
                    )
                )
                
                print("Plates found:", len(plates))
        with self.benchmark.measure("ocr"):
            texts = self.ocr.recognize_batch([item[2] for item in pending])
        records: list[PlateRecognition] = []
        for index, ((vehicle, plate, crop), (text, ocr_confidence)) in enumerate(zip(pending, texts, strict=True)):
            records.append(PlateRecognition(vehicle, self._frame_box(plate["box"], vehicle["box"]), float(plate["confidence"]), text, ocr_confidence))
            if self.config.output.save_plate_crops:
                self._save_crop(crop, "plate", index)
        inference_ms = (perf_counter() - started) * 1000.0
        self.benchmark.inference.add(inference_ms)
        gpu_utilization, gpu_memory = self.benchmark.telemetry.sample()
        with self.benchmark.measure("drawing"):
            for vehicle in valid_vehicles:
                self.drawer.vehicle(annotated, vehicle)
            for record in records:
                self.drawer.plate(annotated, record.plate_box, record.text, record.ocr_confidence)
            latency_ms = (perf_counter() - started) * 1000.0
            self.drawer.metrics(annotated, OverlayMetrics(1000.0 / max(latency_ms, 1e-6), latency_ms, self.benchmark.telemetry.name, gpu_utilization, gpu_memory), self.config.output.show_gpu_metrics)
        pipeline_ms = (perf_counter() - started) * 1000.0
        self.benchmark.pipeline.add(pipeline_ms)
        self.benchmark.complete_frame()
        self._frame_index += 1
        return annotated, records, pipeline_ms
