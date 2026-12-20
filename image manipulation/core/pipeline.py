"""Headless processing pipeline for compositor mode plugins and channel transforms."""

import cv2
import numpy as np


BORDER_MODES = {
    "Black": cv2.BORDER_CONSTANT,
    "Reflect": cv2.BORDER_REFLECT101,
    "Wrap": cv2.BORDER_WRAP,
}


def adjust_channel_tone(
    img: np.ndarray,
    exposure_ev: float = 0.0,
    wb_temp: float = 0.0,
    wb_tint: float = 0.0,
    contrast: float = 1.0,
    saturation: float = 1.0,
) -> np.ndarray:
    """Apply per-channel exposure (EV), white balance (temp/tint), contrast, and saturation to a BGR uint8 image."""
    if (
        abs(exposure_ev) < 1e-4
        and abs(wb_temp) < 1e-4
        and abs(wb_tint) < 1e-4
        and abs(contrast - 1.0) < 1e-4
        and abs(saturation - 1.0) < 1e-4
    ):
        return img

    f = img.astype(np.float32) / 255.0

    # Exposure in EV stops
    if abs(exposure_ev) >= 1e-4:
        f *= float(2.0 ** exposure_ev)

    # White balance Temp (-100..+100: cool blue <-> warm amber) & Tint (-100..+100: green <-> magenta)
    if abs(wb_temp) >= 1e-4 or abs(wb_tint) >= 1e-4:
        t = float(np.clip(wb_temp, -100.0, 100.0)) / 100.0
        g_shift = float(np.clip(wb_tint, -100.0, 100.0)) / 100.0
        # OpenCV channel order is BGR
        b_gain = float(2.0 ** (-0.55 * t + 0.25 * g_shift))
        g_gain = float(2.0 ** (-0.45 * g_shift))
        r_gain = float(2.0 ** (0.55 * t + 0.25 * g_shift))
        f[:, :, 0] *= b_gain
        f[:, :, 1] *= g_gain
        f[:, :, 2] *= r_gain

    # Contrast around mid-gray (0.5)
    if abs(contrast - 1.0) >= 1e-4:
        f = (f - 0.5) * float(contrast) + 0.5

    # Saturation via perceptual luminance blend
    if abs(saturation - 1.0) >= 1e-4:
        lum = 0.114 * f[:, :, 0] + 0.587 * f[:, :, 1] + 0.299 * f[:, :, 2]
        f = lum[:, :, None] + (f - lum[:, :, None]) * float(saturation)

    return np.clip(np.round(f * 255.0), 0, 255).astype(np.uint8)


def transform_channel(img: np.ndarray, x_off: float = 0.0, y_off: float = 0.0, rot: float = 0.0, fill_mode: str = "Black") -> np.ndarray:
    """Apply affine offset and rotation transform to a single channel image."""
    if abs(x_off) < 1e-6 and abs(y_off) < 1e-6 and abs(rot) < 1e-6:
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
