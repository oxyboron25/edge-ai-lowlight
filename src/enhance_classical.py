"""Classical low-light enhancement baselines: CLAHE and histogram equalization.

These serve as non-learned baselines to compare against the neural model.
"""

import cv2
import numpy as np


def enhance_clahe(
    frame: np.ndarray,
    clip_limit: float = 3.0,
    tile_grid_size: tuple[int, int] = (8, 8),
    color_space: str = "lab",
) -> np.ndarray:
    """Apply CLAHE (Contrast Limited Adaptive Histogram Equalization).

    Args:
        frame: Input BGR image.
        clip_limit: Upper contrast limit for CLAHE.
        tile_grid_size: Size of the grid for adaptive equalization.
        color_space: Color space to apply CLAHE in — 'lab' (L channel) or 'yuv' (Y channel).

    Returns:
        Enhanced BGR image.
    """
    if color_space == "lab":
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l_channel = lab[:, :, 0]
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
        lab[:, :, 0] = clahe.apply(l_channel)
        return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    elif color_space == "yuv":
        yuv = cv2.cvtColor(frame, cv2.COLOR_BGR2YUV)
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
        yuv[:, :, 0] = clahe.apply(yuv[:, :, 0])
        return cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR)

    else:
        raise ValueError(f"Unsupported color space: {color_space}")


def enhance_hist_eq(frame: np.ndarray) -> np.ndarray:
    """Apply standard histogram equalization on the luminance channel.

    Less sophisticated than CLAHE but serves as a simple reference.
    """
    yuv = cv2.cvtColor(frame, cv2.COLOR_BGR2YUV)
    yuv[:, :, 0] = cv2.equalizeHist(yuv[:, :, 0])
    return cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR)


def enhance_gamma(frame: np.ndarray, gamma: float = 0.4) -> np.ndarray:
    """Apply gamma correction — a simple non-linear brightness boost.

    gamma < 1 brightens; gamma > 1 darkens.
    """
    inv_gamma = 1.0 / gamma
    table = np.array(
        [((i / 255.0) ** inv_gamma) * 255 for i in range(256)], dtype=np.uint8
    )
    return cv2.LUT(frame, table)


def enhance(frame: np.ndarray, method: str = "clahe", **kwargs) -> np.ndarray:
    """Unified interface for classical enhancement — matches enhance_model.enhance() signature.

    Args:
        frame: Input BGR image.
        method: One of 'clahe', 'hist_eq', 'gamma'.

    Returns:
        Enhanced BGR image.
    """
    if method == "clahe":
        return enhance_clahe(frame, **kwargs)
    elif method == "hist_eq":
        return enhance_hist_eq(frame)
    elif method == "gamma":
        return enhance_gamma(frame, **kwargs.get("gamma", 0.4))
    else:
        raise ValueError(f"Unknown classical method: {method}")
