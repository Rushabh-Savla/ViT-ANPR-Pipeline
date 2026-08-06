"""Vision Transformer number-plate OCR using ONNX Runtime CUDA."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import cv2
from matplotlib import text
import numpy as np

from config import OCRConfig, RuntimeConfig
from utils import create_session, run_batched, validate_image


class OCR:
    """Recognize number-plate text from BGR crops."""

    def __init__(self, model_path: Path, ocr_config: OCRConfig, runtime_config: RuntimeConfig) -> None:
        self.config = ocr_config
        self.session = create_session(model_path, runtime_config.require_cuda, runtime_config.intra_op_num_threads, runtime_config.inter_op_num_threads)
        self.input_name = self.session.get_inputs()[0].name
        self.input_shape = self.session.get_inputs()[0].shape

    def preprocess(self, image: np.ndarray) -> np.ndarray:
        """Convert a BGR plate crop to the ONNX model's RGB uint8 input layout."""
        validate_image(image)
        rgb = cv2.cvtColor(cv2.resize(image, (self.config.input_width, self.config.input_height), interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB)
        shape = self.input_shape
        if len(shape) == 4 and shape[1] == 3:
            return np.transpose(rgb, (2, 0, 1))
        return rgb

    def predict(self, image: np.ndarray) -> np.ndarray:
        """Return raw OCR logits or probabilities for one plate crop."""
        return self.predict_batch([image])[0]

    def predict_batch(self, images: Sequence[np.ndarray]) -> np.ndarray:
        """Return raw OCR outputs for a batch of plate crops."""
        if not images:
            return np.empty((0, 12, len(self.config.alphabet)), dtype=np.float32)
        batch = np.ascontiguousarray(np.stack([self.preprocess(image) for image in images]), dtype=np.uint8)
        output = run_batched(self.session, self.input_name, batch)
        if output.shape[0] != len(images):
            raise ValueError(f"OCR model returned batch {output.shape[0]} for input batch {len(images)}.")
        return output

    def decode(self, output: np.ndarray) -> tuple[str, float]:
        """Decode one (12, 37) OCR output and calculate mean character confidence."""
        values = np.asarray(output, dtype=np.float32)
        if values.shape != (12, len(self.config.alphabet)):
            raise ValueError(f"Invalid OCR output shape {values.shape}; expected (12, {len(self.config.alphabet)}).")
        probabilities = values
        row_sums = probabilities.sum(axis=1)
        if np.any(probabilities < 0) or not np.allclose(row_sums, 1.0, atol=1e-3):
            shifted = probabilities - probabilities.max(axis=1, keepdims=True)
            exponentiated = np.exp(shifted)
            probabilities = exponentiated / exponentiated.sum(axis=1, keepdims=True)
        indices = probabilities.argmax(axis=1)
        confidences = probabilities[np.arange(indices.size), indices]
        characters: list[str] = []
        decoded_confidences: list[float] = []
        for index, confidence in zip(indices, confidences, strict=True):
            character = self.config.alphabet[int(index)]
            if character == self.config.padding_character:
                break
            characters.append(character)
            decoded_confidences.append(float(confidence))
        return "".join(characters), float(np.mean(decoded_confidences)) if decoded_confidences else 0.0

    def recognize(self, image: np.ndarray) -> tuple[str, float]:
        text, confidence = self.decode(self.predict(image))

        if confidence < 0.85:
            return "", confidence   # Reject OCR

        return text, confidence

    def recognize_batch(self, images: Sequence[np.ndarray]) -> list[tuple[str, float]]:
        results = []

        for output in self.predict_batch(images):
            text, confidence = self.decode(output)

            if confidence < 0.85:
                results.append(("", confidence))
            else:
                results.append((text, confidence))

        return results
