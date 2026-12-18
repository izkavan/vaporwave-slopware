"""True-color 4-shot Sony pixel-shift reconstruction, motion compensation, and color pipeline."""

from pathlib import Path
from typing import Literal, Optional, Tuple

import cv2
import numpy as np

from .loader import RawFrameSet
from .motion import compute_motion_mask, demosaic_single_frame_linear

# Standard IEC 61966-2-1 XYZ (D65) -> Linear sRGB matrix
XYZ_TO_SRGB = np.array(
    [
        [3.2404542, -1.5371385, -0.4985314],
        [-0.9692660, 1.8760108, 0.0415560],
        [0.0556434, -0.2040259, 1.0572252],
    ],
    dtype=np.float32,
)


def _compute_cam_to_srgb_matrix(rgb_xyz_matrix: np.ndarray) -> np.ndarray:
    """Convert LibRaw's XYZ->CamRGB matrix into a row-normalized CamRGB->Linear sRGB matrix."""
    if np.allclose(rgb_xyz_matrix, 0):
        return np.eye(3, dtype=np.float32)

    cam_to_xyz = np.linalg.inv(rgb_xyz_matrix.astype(np.float64))
    cam_to_srgb = XYZ_TO_SRGB.astype(np.float64) @ cam_to_xyz
    # Row-normalize so white-balanced neutral [1, 1, 1] maps to [1, 1, 1]
    row_sums = cam_to_srgb.sum(axis=1, keepdims=True)
    row_sums = np.where(np.abs(row_sums) < 1e-6, 1.0, row_sums)
    cam_to_srgb /= row_sums
    return cam_to_srgb.astype(np.float32)


def srgb_gamma(linear: np.ndarray) -> np.ndarray:
    """Apply exact IEC 61966-2-1 sRGB opto-electronic transfer function."""
    clipped = np.clip(linear, 0.0, 1.0)
    return np.where(
        clipped <= 0.0031308,
        12.92 * clipped,
        1.055 * np.power(clipped, 1.0 / 2.4) - 0.055,
    )


def to_preview_rgb8(rgb_img: np.ndarray, is_linear: bool = False) -> np.ndarray:
    """Convert uint8, uint16, or float32 RGB image into a display-ready sRGB uint8 array."""
    if rgb_img.dtype == np.float32:
        disp = srgb_gamma(rgb_img) if is_linear else np.clip(rgb_img, 0.0, 1.0)
        return np.ascontiguousarray(np.clip(np.round(disp * 255.0), 0, 255).astype(np.uint8))
    if rgb_img.dtype == np.uint16:
        if is_linear:
            disp = srgb_gamma(rgb_img.astype(np.float32) / 65535.0)
            return np.ascontiguousarray(np.clip(np.round(disp * 255.0), 0, 255).astype(np.uint8))
        return np.ascontiguousarray((rgb_img >> 8).astype(np.uint8))
    return np.ascontiguousarray(rgb_img)


def overlay_motion_mask(preview_rgb8: np.ndarray, motion_mask: Optional[np.ndarray], alpha: float = 0.6) -> np.ndarray:
    """Highlight motion-masked pixels in neon magenta (#ff00ff) on an 8-bit RGB preview."""
    if motion_mask is None:
        return preview_rgb8
    out = preview_rgb8.astype(np.float32)
    m = np.clip(motion_mask, 0.0, 1.0)[..., None] * float(alpha)
    magenta = np.array([255.0, 0.0, 255.0], dtype=np.float32)[None, None, :]
    blended = out * (1.0 - m) + magenta * m
    return np.ascontiguousarray(np.clip(np.round(blended), 0, 255).astype(np.uint8))


def _apply_flip(img: np.ndarray, flip: int) -> np.ndarray:
    """Apply LibRaw orientation flip code (0=none, 3=180, 5=90 CCW, 6=90 CW)."""
    if flip == 3:
        return np.rot90(img, 2)
    if flip == 5:
        return np.rot90(img, 1)
    if flip == 6:
        return np.rot90(img, 3)
    return img


def _resolve_wb_multipliers(
    frame_set: RawFrameSet,
    wb_mode: Literal["camera", "daylight", "auto", "manual"],
    linear_cam_rgb: np.ndarray,
    manual_wb_rgb: Optional[Tuple[float, float, float]] = None,
) -> np.ndarray:
    if wb_mode == "manual" and manual_wb_rgb is not None:
        wb = np.array(manual_wb_rgb, dtype=np.float32)
        g = max(float(wb[1]), 1e-6)
        return wb / g
    if wb_mode == "camera" and frame_set.camera_wb[1] > 0:
        wb = frame_set.camera_wb[:3].astype(np.float32)
        return wb / wb[1]
    if wb_mode == "daylight" and frame_set.daylight_wb[1] > 0:
        wb = frame_set.daylight_wb[:3].astype(np.float32)
        return wb / wb[1]

    # Simple gray-world auto WB on midtones
    means = np.mean(linear_cam_rgb.reshape(-1, 3), axis=0)
    means = np.maximum(means, 1e-6)
    return (means[1] / means).astype(np.float32)


def combine_4shot(
    frame_set: RawFrameSet,
    wb_mode: Literal["camera", "daylight", "auto", "manual"] = "camera",
    manual_wb_rgb: Optional[Tuple[float, float, float]] = None,
    exposure_ev: float = 0.0,
    auto_bright: bool = True,
    auto_bright_thr: float = 0.01,
    bit_depth: Literal[8, 16, 32] = 16,
    linear: bool = False,
    motion_sensitivity: float = 0.0,
    return_mask: bool = False,
) -> np.ndarray | Tuple[np.ndarray, np.ndarray]:
    """
    Combine 4 shifted Bayer RAW frames into a full-color RGB image with zero demosaicing,
    with optional inter-frame motion compensation that seamlessly blends single-frame
    linear demosaiced pixels into moving areas.

    Returns an RGB numpy array (`float32`, `uint16`, or `uint8`), or `(rgb, motion_mask)`
    when `return_mask=True`.
    """
    h, w = frame_set.frames[0].shape
    shifts = frame_set.shifts
    pattern = frame_set.raw_pattern

    # Determine valid overlap region across all 4 shifts
    min_dy = min(dy for dy, _ in shifts)
    max_dy = max(dy for dy, _ in shifts)
    min_dx = min(dx for _, dx in shifts)
    max_dx = max(dx for _, dx in shifts)

    y_start = max(0, -min_dy)
    y_end = h - max(0, max_dy)
    x_start = max(0, -min_dx)
    x_end = w - max(0, max_dx)

    out_h = y_end - y_start
    out_w = x_end - x_start

    # Accumulate the 4 Bayer channels (0=R, 1=G1, 2=B, 3=G2 in RGBG) directly
    channels = np.empty((4, out_h, out_w), dtype=np.float32)
    aligned_norm = [] if motion_sensitivity > 0.0 else None

    bl = frame_set.black_levels
    wl = frame_set.white_levels
    scale = np.maximum(wl - bl, 1.0)

    # Vectorized phase assignment: for each frame, split the output grid into its 4 (2x2) parities
    for frame, (dy, dx) in zip(frame_set.frames, shifts):
        view = frame[y_start + dy : y_end + dy, x_start + dx : x_end + dx]
        frame_norm = np.empty((out_h, out_w), dtype=np.float32) if aligned_norm is not None else None
        for py in (0, 1):
            for px in (0, 1):
                src_y_parity = (y_start + dy + py) % 2
                src_x_parity = (x_start + dx + px) % 2
                color_idx = int(pattern[src_y_parity, src_x_parity])
                norm_slice = (view[py::2, px::2].astype(np.float32) - bl[color_idx]) / scale[color_idx]
                channels[color_idx, py::2, px::2] = norm_slice
                if frame_norm is not None:
                    frame_norm[py::2, px::2] = norm_slice
        if aligned_norm is not None:
            aligned_norm.append(frame_norm)

    # Map color_desc indices (typically b'RGBG': 0=R, 1=G1, 2=B, 3=G2) into 3-channel CamRGB
    desc = frame_set.color_desc.upper()
    if desc == "RGBG":
        r = channels[0]
        g1, g2 = channels[1], channels[3]
        g = 0.5 * (g1 + g2)
        b = channels[2]
    else:
        r_idx = [i for i, ch in enumerate(desc) if ch == "R"]
        g_idx = [i for i, ch in enumerate(desc) if ch == "G"]
        b_idx = [i for i, ch in enumerate(desc) if ch == "B"]
        r = np.mean(channels[r_idx], axis=0)
        g1 = channels[g_idx[0]]
        g2 = channels[g_idx[-1]]
        g = np.mean(channels[g_idx], axis=0)
        b = np.mean(channels[b_idx], axis=0)

    cam_rgb = np.stack([r, g, b], axis=-1)
    np.maximum(cam_rgb, 0.0, out=cam_rgb)

    # Optional motion masking + single-frame linear demosaic blending (in Camera RGB space)
    if motion_sensitivity > 0.0 and aligned_norm is not None:
        motion_mask = compute_motion_mask(aligned_norm, g1, g2, sensitivity=motion_sensitivity)
        if float(motion_mask.max()) > 1e-4:
            dy0, dx0 = shifts[0]
            ref_view = frame_set.frames[0][y_start + dy0 : y_end + dy0, x_start + dx0 : x_end + dx0]
            fallback_cam_rgb = demosaic_single_frame_linear(
                ref_view,
                pattern,
                frame_set.color_desc,
                bl,
                wl,
                y_offset=y_start + dy0,
                x_offset=x_start + dx0,
            )
            np.maximum(fallback_cam_rgb, 0.0, out=fallback_cam_rgb)
            m = motion_mask[..., None]
            cam_rgb = (1.0 - m) * cam_rgb + m * fallback_cam_rgb
    else:
        motion_mask = np.zeros((out_h, out_w), dtype=np.float32)

    # Apply white balance
    wb = _resolve_wb_multipliers(frame_set, wb_mode, cam_rgb, manual_wb_rgb=manual_wb_rgb)
    cam_rgb *= wb[None, None, :]

    # Convert Camera RGB -> Linear sRGB
    cam_to_srgb = _compute_cam_to_srgb_matrix(frame_set.rgb_xyz_matrix)
    linear_srgb = np.tensordot(cam_rgb, cam_to_srgb.T, axes=1)
    np.maximum(linear_srgb, 0.0, out=linear_srgb)

    # Optional LibRaw-style auto-brightness (maps (1 - thr) percentile luminance near 0.95)
    gain = float(2.0 ** exposure_ev)
    if auto_bright:
        lum = (
            0.2126 * linear_srgb[::4, ::4, 0]
            + 0.7152 * linear_srgb[::4, ::4, 1]
            + 0.0722 * linear_srgb[::4, ::4, 2]
        )
        white_pt = float(np.percentile(lum, 100.0 * (1.0 - auto_bright_thr)))
        if white_pt > 1e-5:
            gain *= 0.95 / white_pt

    linear_srgb *= gain
    motion_mask_out = _apply_flip(motion_mask, frame_set.flip)

    # 32-bit float linear: preserve full unclipped HDR/scene-referred range (>1.0 intact)
    if bit_depth == 32:
        out = np.ascontiguousarray(_apply_flip(linear_srgb, frame_set.flip).astype(np.float32))
        return (out, motion_mask_out) if return_mask else out

    # Apply sRGB gamma unless linear 16-bit was explicitly requested
    encoded = np.clip(linear_srgb, 0.0, 1.0) if linear else srgb_gamma(linear_srgb)
    encoded = _apply_flip(encoded, frame_set.flip)

    if bit_depth == 16:
        out = np.clip(np.round(encoded * 65535.0), 0, 65535).astype(np.uint16)
    else:
        out = np.clip(np.round(encoded * 255.0), 0, 255).astype(np.uint8)

    return (out, motion_mask_out) if return_mask else out


def save_pixelshift_image(rgb_img: np.ndarray, output_path: str | Path) -> Path:
    """
    Save an RGB uint8, uint16, or float32 image to PNG, TIFF, or OpenEXR (.exr).

    - `.exr`: writes 32-bit float ZIP-compressed OpenEXR (ideal for Blender / linear workflows).
    - `.tif` / `.tiff`: writes 32-bit float, 16-bit uint16, or 8-bit uint8 TIFF.
    - `.png`: writes 16-bit uint16 or 8-bit uint8 PNG (float32 inputs are gamma-encoded to 16-bit).
    """
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    ext = out.suffix.lower()

    if ext == ".exr":
        import OpenEXR

        if rgb_img.dtype == np.float32:
            exr_rgb = np.ascontiguousarray(rgb_img)
        elif rgb_img.dtype == np.uint16:
            exr_rgb = np.ascontiguousarray(rgb_img.astype(np.float32) / 65535.0)
        else:
            exr_rgb = np.ascontiguousarray(rgb_img.astype(np.float32) / 255.0)

        header = {
            "compression": OpenEXR.ZIP_COMPRESSION,
            "type": OpenEXR.scanlineimage,
        }
        with OpenEXR.File(header, {"RGB": exr_rgb}) as exr_file:
            exr_file.write(str(out))
        return out

    if ext == ".png" and rgb_img.dtype == np.float32:
        # PNG does not support float32; convert linear float32 to 16-bit sRGB PNG
        rgb_to_write = np.clip(np.round(srgb_gamma(rgb_img) * 65535.0), 0, 65535).astype(np.uint16)
    else:
        rgb_to_write = rgb_img

    bgr = cv2.cvtColor(rgb_to_write, cv2.COLOR_RGB2BGR)
    ok = cv2.imwrite(str(out), bgr)
    if not ok:
        raise IOError(f"Failed to write output image to {out}")
    return out
