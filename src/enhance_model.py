"""TFLite model inference wrapper for Zero-DCE/Zero-DCE++ low-light enhancement.

Loads a quantized .tflite model and provides an `enhance(frame) -> frame` interface
matching the same signature as enhance_classical.enhance().
"""

from pathlib import Path
from typing import Optional

import cv2
import numpy as np


class TFLiteEnhancer:
    """Wraps a TFLite model for low-light image enhancement."""

    def __init__(self, model_path: str | Path, input_size: tuple[int, int] = (256, 256)):
        """
        Args:
            model_path: Path to the .tflite model file.
            input_size: (H, W) the model expects as input.
        """
        self.model_path = Path(model_path)
        self.input_size = input_size
        self._interpreter = None
        self._input_details = None
        self._output_details = None
        self._load()

    def _load(self):
        import tflite_runtime.interpreter as tflite

        self._interpreter = tflite.Interpreter(model_path=str(self.model_path))
        self._interpreter.allocate_tensors()
        self._input_details = self._interpreter.get_input_details()
        self._output_details = self._interpreter.get_output_details()

    def enhance(self, frame: np.ndarray) -> np.ndarray:
        """Enhance a single frame using the loaded TFLite model.

        Args:
            frame: Input BGR image of any size.

        Returns:
            Enhanced BGR image at the original resolution.
        """
        original_h, original_w = frame.shape[:2]

        # Resize to model input dimensions
        resized = cv2.resize(frame, (self.input_size[1], self.input_size[0]))

        # Zero-DCE expects normalized float [0,1] RGB input
        # Convert BGR -> RGB, normalize to float32 [0,1]
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        input_data = rgb.astype(np.float32) / 255.0

        # Add batch dimension if model expects it
        input_data = np.expand_dims(input_data, axis=0)

        # If model is INT8 quantized, the interpreter handles quantization internally
        # but we may need to set the input tensor directly
        self._interpreter.set_tensor(self._input_details[0]["index"], input_data)
        self._interpreter.invoke()

        # Get output
        output_data = self._interpreter.get_tensor(self._output_details[0]["index"])

        # Remove batch dimension, clamp to [0, 1], convert to uint8
        output = np.squeeze(output_data, axis=0)
        output = np.clip(output * 255.0, 0, 255).astype(np.uint8)

        # Convert RGB back to BGR
        enhanced_bgr = cv2.cvtColor(output, cv2.COLOR_RGB2BGR)

        # Resize back to original resolution
        enhanced_bgr = cv2.resize(enhanced_bgr, (original_w, original_h))

        return enhanced_bgr


def load_model(
    model_path: str | Path = "models/model.tflite", input_size: tuple[int, int] = (256, 256)
) -> TFLiteEnhancer:
    """Convenience loader."""
    return TFLiteEnhancer(model_path=model_path, input_size=input_size)
