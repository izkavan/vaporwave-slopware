"""Headless processing pipeline for compositor mode plugins and channel transforms."""

import cv2
import numpy as np


BORDER_MODES = {
    "Black": cv2.BORDER_CONSTANT,
    "Reflect": cv2.BORDER_REFLECT101,
    "Wrap": cv2.BORDER_WRAP,
}


def transform_channel(img: np.ndarray, x_off: int = 0, y_off: int = 0, rot: float = 0.0, fill_mode: str = "Black") -> np.ndarray:
    """Apply affine offset and rotation transform to a single channel image."""
    if x_off == 0 and y_off == 0 and rot == 0:
        return img.copy()

    rows, cols = img.shape[:2]
    matrix = cv2.getRotationMatrix2D((cols / 2.0, rows / 2.0), rot, 1.0)
    matrix[0, 2] += x_off
    matrix[1, 2] += y_off

    border_mode = BORDER_MODES.get(fill_mode, cv2.BORDER_CONSTANT)
    return cv2.warpAffine(img, matrix, (cols, rows), borderMode=border_mode)


def run_plugin(plugin_func, img_r=None, img_g=None, img_b=None, params=None) -> np.ndarray:
    """Execute a loaded compositor plugin headlessly."""
    kwargs = dict(params or {})
    return plugin_func(img_r, img_g, img_b, **kwargs)
