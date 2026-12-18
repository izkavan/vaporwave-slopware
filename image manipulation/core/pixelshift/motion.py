"""Motion detection, artifact masking, and single-frame linear Bayer demosaicing."""

from typing import Sequence, Tuple

import cv2
import numpy as np

# Mapping from effective top-left 2x2 Bayer letters to OpenCV Edge-Aware RGB demosaic code
_BAYER_TO_CV2_RGB = {
    "RGGB": cv2.COLOR_BayerBG2RGB_EA,
    "BGGR": cv2.COLOR_BayerRG2RGB_EA,
    "GRBG": cv2.COLOR_BayerGB2RGB_EA,
    "GBRG": cv2.COLOR_BayerGR2RGB_EA,
}


def compute_motion_mask(
    aligned_raw_norm: Sequence[np.ndarray],
    g1: np.ndarray,
    g2: np.ndarray,
    sensitivity: float = 0.5,
) -> np.ndarray:
    """
    Compute a soft `[0.0, 1.0]` motion mask (`float32`, shape `(H, W)`) across 4 aligned frames.

    Combines two complementary cues:
      1. Direct green-channel disparity `|G1 - G2|` (two different capture instants at every pixel).
      2. Cross-frame 2x2 phase-invariant luminance spread `max(L_k) - min(L_k)` across all 4 frames.

    Parameters
    ----------
    aligned_raw_norm:
        4 aligned normalized single-channel Bayer views (`float32`, shape `(H, W)`).
    g1, g2:
        Normalized green channel arrays (`float32`, shape `(H, W)`) from the two green Bayer phases.
    sensitivity:
        Controls masking aggressiveness in `[0.0, 1.0]`.
        `0.0` disables motion masking (returns all zeros).
        `0.5` is a balanced default; `1.0` masks even subtle micro-motion.
    """
    h, w = g1.shape
    if sensitivity <= 0.0:
        return np.zeros((h, w), dtype=np.float32)

    sens = float(np.clip(sensitivity, 0.0, 1.0))

    # Cue 1: Direct G1 vs G2 disparity, normalized for shot noise
    g_mean = 0.5 * (np.maximum(g1, 0.0) + np.maximum(g2, 0.0))
    g_denom = np.sqrt(g_mean + 0.0025)
    g_score = np.abs(g1 - g2) / g_denom

    # Cue 2: Phase-invariant 2x2 box luminance spread across all 4 frames
    # Use cv2.boxFilter(2x2) with border replication to keep exact (H, W) shape
    lums = [cv2.boxFilter(frame, ddepth=cv2.CV_32F, ksize=(2, 2), normalize=True) for frame in aligned_raw_norm]
    lum_stack = np.stack(lums, axis=0)
    lum_spread = np.max(lum_stack, axis=0) - np.min(lum_stack, axis=0)
    lum_mean = np.maximum(np.mean(lum_stack, axis=0), 0.0)
    lum_score = lum_spread / np.sqrt(lum_mean + 0.0025)

    # Combined motion score
    score = np.maximum(g_score, 0.85 * lum_score)

    # Map sensitivity [0.01..1.0] to a threshold on normalized score
    # sens=0.1 -> thresh ~0.22 (conservative); sens=0.5 -> ~0.095; sens=1.0 -> ~0.025
    threshold = 0.25 * (1.0 - 0.90 * sens) ** 1.35

    binary = (score > threshold).astype(np.uint8)

    # Remove isolated 1px sensor noise spikes, then dilate and feather for seamless blending
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, open_kernel)
    dilated = cv2.dilate(cleaned, dilate_kernel, iterations=1)

    mask = cv2.GaussianBlur(dilated.astype(np.float32), (0, 0), sigmaX=2.0)
    return np.clip(mask, 0.0, 1.0)


def demosaic_single_frame_linear(
    frame_view: np.ndarray,
    raw_pattern: np.ndarray,
    color_desc: str,
    black_levels: np.ndarray,
    white_levels: np.ndarray,
    y_offset: int,
    x_offset: int,
) -> np.ndarray:
    """
    Demosaic a single raw Bayer frame slice into normalized linear Camera RGB (`float32`, `[0..~1]`).

    Produces linear Camera RGB in the exact same color space as the 4-shot combiner,
    ensuring zero color/exposure seams when blending motion-masked regions.
    """
    h, w = frame_view.shape
    scale = np.maximum(white_levels - black_levels, 1.0)

    # Normalize per-Bayer-phase into [0, 1] float32, then quantize to uint16 for OpenCV EA demosaic
    norm = np.empty((h, w), dtype=np.float32)
    for py in (0, 1):
        for px in (0, 1):
            c_idx = int(raw_pattern[(y_offset + py) % 2, (x_offset + px) % 2])
            norm[py::2, px::2] = (frame_view[py::2, px::2].astype(np.float32) - black_levels[c_idx]) / scale[c_idx]

    # Preserve highlight headroom above 1.0 if present by recording peak scale
    peak = float(max(1.0, np.max(norm)))
    bayer_u16 = np.clip(np.round((norm / peak) * 65535.0), 0, 65535).astype(np.uint16)

    # Determine effective top-left 2x2 Bayer string at (y_offset, x_offset)
    desc = color_desc.upper()
    letters = "".join(
        desc[int(raw_pattern[(y_offset + py) % 2, (x_offset + px) % 2])]
        for py in (0, 1)
        for px in (0, 1)
    )
    cv_code = _BAYER_TO_CV2_RGB.get(letters, cv2.COLOR_BayerBG2RGB_EA)

    rgb_u16 = cv2.cvtColor(bayer_u16, cv_code)
    return (rgb_u16.astype(np.float32) / 65535.0) * peak
