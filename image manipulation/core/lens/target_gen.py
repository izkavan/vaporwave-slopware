"""Standardized calibration target generator (PNG + SVG) for Lens Lab."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

# 18-patch standardized sRGB reference palette (12 ColorChecker-style hues + 6 neutral grays)
REFERENCE_PATCHES: List[Tuple[str, Tuple[int, int, int]]] = [
    ("Dark Skin", (115, 82, 68)),
    ("Light Skin", (194, 150, 130)),
    ("Blue Sky", (98, 122, 157)),
    ("Foliage", (87, 108, 67)),
    ("Blue Flower", (133, 128, 177)),
    ("Bluish Green", (103, 189, 170)),
    ("Orange", (214, 126, 44)),
    ("Purplish Blue", (80, 91, 166)),
    ("Moderate Red", (193, 90, 99)),
    ("Purple", (94, 60, 108)),
    ("Yellow Green", (157, 188, 64)),
    ("Orange Yellow", (224, 163, 46)),
    ("White", (243, 243, 242)),
    ("Neutral 8", (200, 200, 200)),
    ("Neutral 6.5", (160, 160, 160)),
    ("Neutral 5", (122, 122, 121)),
    ("Neutral 3.5", (85, 85, 85)),
    ("Black", (52, 52, 52)),
]

TARGET_PRESETS: Dict[str, Tuple[int, int]] = {
    "4K Monitor (3840x2160)": (3840, 2160),
    "1080p Monitor (1920x1080)": (1920, 1080),
    "A4 Landscape 300 DPI (3508x2480)": (3508, 2480),
    "US Letter Landscape 300 DPI (3300x2550)": (3300, 2550),
}

CHARUCO_COLS = 13
CHARUCO_ROWS = 8
CHARUCO_SQUARE_LEN = 0.04
CHARUCO_MARKER_LEN = 0.029
CHARUCO_DICT_ID = cv2.aruco.DICT_4X4_250

SHOOTING_GUIDE = """LENS LAB — CALIBRATION SHOOTING GUIDE

1. DISPLAY OR PRINT THE TARGET
   - Print the SVG/PNG on matte paper (avoid glossy glare) and mount flat on a rigid wall, OR display the 4K/1080p PNG fullscreen on a matte monitor at 100% scale.
   - Light the chart evenly from both sides at ~45° to avoid hotspots.

2. CAMERA SETUP
   - Shoot in RAW (.ARW/.DNG) or maximum-quality JPEG/PNG with all in-camera Lens Corrections (Distortion, Chromatic Aberration, Shading/Vignetting) turned OFF.
   - Keep the camera sensor parallel (perpendicular) to the chart, centered so the chart fills ~75-85% of the frame.
   - Use a tripod or fast shutter speed to avoid motion blur.

3. REQUIRED CAPTURE MATRIX
   - PRIME LENS (4 core shots):
     1) Wide Open  + Near Focus  (close to minimum focus distance)
     2) Wide Open  + Far Focus   (further back / approaching infinity)
     3) Stopped Down + Near Focus (smallest practical aperture, e.g. f/11-f/16)
     4) Stopped Down + Far Focus
   - ZOOM LENS (8 core shots + optional middle focal lengths):
     - Repeat the 4-shot set at your WIDEST (lowest mm) and NARROWEST (highest mm) focal lengths.
     - Optionally add any intermediate focal lengths (e.g. 35mm, 50mm) for tighter zoom interpolation.

4. OPTIONAL FLAT-FIELD (FOR ULTRA-ACCURATE VIGNETTING)
   - For any focal length/aperture pair, shoot an evenly lit out-of-focus white wall or blank white screen (defocused to infinity) to measure pure radial light falloff.
"""


@dataclass
class TargetSpec:
    width: int
    height: int
    charuco_cols: int = CHARUCO_COLS
    charuco_rows: int = CHARUCO_ROWS
    board_rect: Tuple[int, int, int, int] = (0, 0, 0, 0)  # x, y, w, h
    strip_rect: Tuple[int, int, int, int] = (0, 0, 0, 0)  # x, y, w, h


def _draw_siemens_star(canvas: np.ndarray, cx: int, cy: int, radius: int, spokes: int = 36) -> None:
    """Draw a high-contrast radial Siemens star for CA and corner sharpness inspection."""
    y0, y1 = max(0, cy - radius), min(canvas.shape[0], cy + radius + 1)
    x0, x1 = max(0, cx - radius), min(canvas.shape[1], cx + radius + 1)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    dy = yy - cy
    dx = xx - cx
    r2 = dx * dx + dy * dy
    in_ring = (r2 <= radius * radius) & (r2 >= (radius * 0.08) ** 2)
    angles = np.arctan2(dy, dx)
    sector = np.floor(((angles + np.pi) / (2.0 * np.pi)) * (spokes * 2)).astype(np.int32)
    black_mask = in_ring & ((sector % 2) == 0)
    canvas[y0:y1, x0:x1][black_mask] = (0, 0, 0)
    cv2.circle(canvas, (cx, cy), radius, (0, 0, 0), max(1, radius // 40), lineType=cv2.LINE_AA)
    cv2.circle(canvas, (cx, cy), max(2, int(radius * 0.08)), (255, 255, 255), -1, lineType=cv2.LINE_AA)


def generate_calibration_target(width: int = 3840, height: int = 2160) -> Tuple[np.ndarray, TargetSpec]:
    """
    Generate the standardized Vaporwave Lens Calibration Target as an RGB uint8 numpy array.

    Includes:
      - Central 13x8 ChArUco board (84 sub-pixel corners, DICT_4X4_250)
      - 4 outer corner Siemens stars (CA & corner sharpness/astigmatism)
      - Bottom 18-patch sRGB color & neutral gray reference strip
      - Clean white framing borders for vignetting estimation
    """
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)

    margin_x = int(width * 0.035)
    margin_y = int(height * 0.035)
    header_h = int(height * 0.04)
    strip_h = int(height * 0.11)
    strip_gap = int(height * 0.025)

    # Corner Siemens stars
    star_r = max(24, int(min(width, height) * 0.048))
    star_centers = [
        (margin_x + star_r, margin_y + star_r),
        (width - margin_x - star_r, margin_y + star_r),
        (margin_x + star_r, height - margin_y - strip_h - strip_gap - star_r),
        (width - margin_x - star_r, height - margin_y - strip_h - strip_gap - star_r),
    ]
    for cx, cy in star_centers:
        _draw_siemens_star(canvas, cx, cy, star_r, spokes=36)

    # Central ChArUco board area (between corner stars, above color strip)
    avail_x0 = margin_x + 2 * star_r + int(width * 0.02)
    avail_x1 = width - margin_x - 2 * star_r - int(width * 0.02)
    avail_y0 = margin_y + header_h
    avail_y1 = height - margin_y - strip_h - strip_gap

    avail_w = max(200, avail_x1 - avail_x0)
    avail_h = max(200, avail_y1 - avail_y0)

    # Fit exact square aspect ratio for CHARUCO_COLS x CHARUCO_ROWS
    sq_px = min(avail_w // CHARUCO_COLS, avail_h // CHARUCO_ROWS)
    board_w = sq_px * CHARUCO_COLS
    board_h = sq_px * CHARUCO_ROWS
    bx = avail_x0 + (avail_w - board_w) // 2
    by = avail_y0 + (avail_h - board_h) // 2

    aruco_dict = cv2.aruco.getPredefinedDictionary(CHARUCO_DICT_ID)
    board = cv2.aruco.CharucoBoard(
        (CHARUCO_COLS, CHARUCO_ROWS),
        CHARUCO_SQUARE_LEN,
        CHARUCO_MARKER_LEN,
        aruco_dict,
    )
    board_gray = board.generateImage((board_w, board_h), marginSize=0, borderBits=1)
    board_rgb = cv2.cvtColor(board_gray, cv2.COLOR_GRAY2RGB)
    canvas[by : by + board_h, bx : bx + board_w] = board_rgb
    cv2.rectangle(canvas, (bx - 2, by - 2), (bx + board_w + 1, by + board_h + 1), (0, 0, 0), 2)

    # Bottom 18-patch standardized sRGB color & neutral gray strip
    n_patches = len(REFERENCE_PATCHES)
    strip_x0 = margin_x
    strip_w = width - 2 * margin_x
    strip_y0 = height - margin_y - strip_h
    pad = max(4, int(strip_w * 0.004))
    patch_w = (strip_w - pad * (n_patches + 1)) // n_patches
    patch_h = strip_h - 2 * pad

    # Dark neutral frame around color patches for crisp boundary detection
    cv2.rectangle(canvas, (strip_x0, strip_y0), (strip_x0 + strip_w, strip_y0 + strip_h), (30, 30, 30), -1)
    for idx, (_name, rgb) in enumerate(REFERENCE_PATCHES):
        px0 = strip_x0 + pad + idx * (patch_w + pad)
        py0 = strip_y0 + pad
        cv2.rectangle(canvas, (px0, py0), (px0 + patch_w, py0 + patch_h), rgb, -1)

    # Header text
    title = f"VAPORWAVE LENS LAB CALIBRATION TARGET  |  ChArUco {CHARUCO_COLS}x{CHARUCO_ROWS} (4x4_250)  |  {width}x{height}"
    font_scale = max(0.5, width / 2600.0)
    thickness = max(1, int(round(width / 1600.0)))
    (tw, th), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    tx = (width - tw) // 2
    ty = margin_y + max(th, int(header_h * 0.72))
    cv2.putText(canvas, title, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (20, 20, 20), thickness, cv2.LINE_AA)

    spec = TargetSpec(
        width=width,
        height=height,
        board_rect=(bx, by, board_w, board_h),
        strip_rect=(strip_x0, strip_y0, strip_w, strip_h),
    )
    return canvas, spec


def save_calibration_target_png(output_path: str | Path, width: int = 3840, height: int = 2160) -> Tuple[Path, TargetSpec]:
    """Generate and save the calibration target as a crisp PNG."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    rgb, spec = generate_calibration_target(width=width, height=height)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if not cv2.imwrite(str(out), bgr):
        raise IOError(f"Failed to write calibration target PNG to {out}")
    return out, spec


def save_calibration_target_svg(output_path: str | Path, width: int = 3840, height: int = 2160) -> Path:
    """Save a print-ready SVG wrapper embedding the lossless calibration target at exact dimensions."""
    import base64

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    rgb, _ = generate_calibration_target(width=width, height=height)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise IOError("Failed to encode PNG for SVG embedding")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    svg = (
        f'<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">\n'
        f'  <image width="{width}" height="{height}" href="data:image/png;base64,{b64}" image-rendering="pixelated"/>\n'
        f'</svg>\n'
    )
    out.write_text(svg, encoding="utf-8")
    return out
