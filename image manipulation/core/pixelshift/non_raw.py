"""Fallback 4-image alignment and stacking for non-RAW sets (PNG / TIFF / JPEG)."""

from pathlib import Path
from typing import List, Sequence, Tuple

import cv2
import numpy as np


def combine_non_raw_4shot(
    paths: Sequence[str | Path],
    motion_sensitivity: float = 0.35,
    exposure_ev: float = 0.0,
    return_mask: bool = False,
) -> np.ndarray | Tuple[np.ndarray, np.ndarray]:
    """
    Align and combine 4 non-RAW images (PNG/TIFF/JPEG) using sub-pixel phase correlation.

    Static pixels are averaged across all 4 aligned frames (reducing noise and improving detail);
    moving pixels fall back smoothly to frame 0 to prevent ghosting.

    Returns an RGB numpy array (`uint8` or `uint16` matching input depth), or `(rgb, mask)`.
    """
    if len(paths) != 4:
        raise ValueError(f"Expected 4 images, got {len(paths)}")

    imgs: List[np.ndarray] = []
    for p in paths:
        img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise FileNotFoundError(f"Could not load image: {p}")
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        elif img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        imgs.append(img)

    h, w = imgs[0].shape[:2]
    src_dtype = imgs[0].dtype
    max_val = 65535.0 if src_dtype == np.uint16 else 255.0

    floats = []
    for img in imgs:
        if img.shape[:2] != (h, w):
            img = cv2.resize(img, (w, h), interpolation=cv2.INTER_CUBIC)
        floats.append(img.astype(np.float32) / max_val)

    # Sub-pixel alignment via phase correlation on luminance
    ref_gray = cv2.cvtColor(floats[0], cv2.COLOR_RGB2GRAY)
    hann = cv2.createHanningWindow((w, h), cv2.CV_32F)

    aligned = [floats[0]]
    for k in range(1, 4):
        gray_k = cv2.cvtColor(floats[k], cv2.COLOR_RGB2GRAY)
        (dx, dy), _ = cv2.phaseCorrelate(gray_k, ref_gray, hann)
        mat = np.array([[1.0, 0.0, dx], [0.0, 1.0, dy]], dtype=np.float32)
        warped = cv2.warpAffine(
            floats[k],
            mat,
            (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REFLECT101,
        )
        aligned.append(warped)

    stack = np.stack(aligned, axis=0)
    mean_img = np.mean(stack, axis=0)

    if motion_sensitivity > 0.0:
        sens = float(np.clip(motion_sensitivity, 0.0, 1.0))
        spread = np.max(stack, axis=0) - np.min(stack, axis=0)
        score = np.max(spread, axis=-1)
        thresh = 0.25 * (1.0 - 0.90 * sens) ** 1.35
        binary = (score > thresh).astype(np.uint8)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        dilated = cv2.dilate(cleaned, kernel, iterations=1)
        mask = np.clip(cv2.GaussianBlur(dilated.astype(np.float32), (0, 0), sigmaX=2.0), 0.0, 1.0)
        blended = (1.0 - mask[..., None]) * mean_img + mask[..., None] * floats[0]
    else:
        mask = np.zeros((h, w), dtype=np.float32)
        blended = mean_img

    if abs(exposure_ev) > 1e-4:
        blended = np.clip(blended * (2.0 ** exposure_ev), 0.0, 1.0)
    else:
        blended = np.clip(blended, 0.0, 1.0)

    if src_dtype == np.uint16:
        out = np.clip(np.round(blended * 65535.0), 0, 65535).astype(np.uint16)
    else:
        out = np.clip(np.round(blended * 255.0), 0, 255).astype(np.uint8)

    if return_mask:
        return out, mask
    return out
