"""Sony ARW / Bayer RAW loader and 1-pixel shift auto-detector."""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np
import rawpy


@dataclass
class RawFrameSet:
    """Loaded set of 4 raw Bayer frames and shared camera metadata."""
    paths: List[Path]
    frames: List[np.ndarray]  # list of 2D uint16 raw_image_visible arrays
    raw_pattern: np.ndarray   # 2x2 array mapping (y%2, x%2) -> color index (0..3)
    color_desc: str           # e.g. "RGBG"
    black_levels: np.ndarray  # length-4 float32
    white_levels: np.ndarray  # length-4 float32
    camera_wb: np.ndarray     # length-4 float32
    daylight_wb: np.ndarray   # length-4 float32
    rgb_xyz_matrix: np.ndarray  # 3x3 float32 (XYZ D65 -> CamRGB)
    flip: int                 # LibRaw orientation code (0, 3, 5, 6)
    shifts: List[Tuple[int, int]]  # (dy, dx) of each frame relative to frame 0


def _extract_white_levels(raw: rawpy.RawPy) -> np.ndarray:
    cam_wl = np.array(raw.camera_white_level_per_channel, dtype=np.float32)
    if cam_wl.size == 4 and np.all(cam_wl > 0):
        return cam_wl
    return np.full(4, float(raw.white_level), dtype=np.float32)


def _box2x2(arr: np.ndarray) -> np.ndarray:
    """Phase-invariant 2x2 sum across Bayer mosaic (contains 1R, 2G, 1B at every pixel)."""
    return arr[:-1, :-1] + arr[:-1, 1:] + arr[1:, :-1] + arr[1:, 1:]


def detect_shifts(
    frames: Sequence[np.ndarray],
    crop_radius: int = 512,
) -> List[Tuple[int, int]]:
    """
    Auto-detect the 1-pixel (dy, dx) shift of each frame relative to frame 0.

    Returns a list of (dy, dx) tuples such that `frames[k][y + dy, x + dx]`
    samples the same scene point as `frames[0][y, x]`.
    """
    if len(frames) != 4:
        raise ValueError(f"Expected 4 frames for 4-shot pixel-shift, got {len(frames)}")

    h, w = frames[0].shape
    cy, cx = h // 2, w // 2
    r = min(crop_radius, cy - 2, cx - 2)
    if r < 16:
        raise ValueError(f"Image dimensions ({w}x{h}) are too small for shift detection")

    def crop(img: np.ndarray, dy: int = 0, dx: int = 0) -> np.ndarray:
        return img[cy - r + dy : cy + r + dy, cx - r + dx : cx + r + dx].astype(np.float32)

    ref = _box2x2(crop(frames[0]))
    shifts: List[Tuple[int, int]] = [(0, 0)]

    for k in range(1, 4):
        best_shift = (0, 0)
        best_mae = float("inf")
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                cand = _box2x2(crop(frames[k], dy, dx))
                mae = float(np.mean(np.abs(cand - ref)))
                if mae < best_mae:
                    best_mae = mae
                    best_shift = (dy, dx)
        shifts.append(best_shift)

    # Verify all 4 Bayer parities (dy % 2, dx % 2) are uniquely covered
    parities = {(dy % 2, dx % 2) for dy, dx in shifts}
    if len(parities) != 4:
        raise ValueError(
            f"Detected shifts {shifts} do not cover all 4 unique Bayer phases "
            f"(parities found: {parities}). Are these a valid 4-shot pixel-shift set?"
        )

    return shifts


def load_arw_set(paths: Sequence[str | Path]) -> RawFrameSet:
    """Load 4 Sony ARW (or Bayer RAW) files and auto-detect their 1-pixel shift pattern."""
    if len(paths) != 4:
        raise ValueError(f"4-shot pixel-shift requires exactly 4 RAW files, got {len(paths)}")

    resolved = [Path(p) for p in paths]
    frames: List[np.ndarray] = []
    meta = {}

    for idx, path in enumerate(resolved):
        if not path.exists():
            raise FileNotFoundError(f"RAW file not found: {path}")

        with rawpy.imread(str(path)) as raw:
            vis = raw.raw_image_visible.copy()
            pattern = raw.raw_pattern.copy()

            if idx == 0:
                if pattern.shape != (2, 2):
                    raise ValueError(f"Unsupported Bayer pattern shape {pattern.shape}; expected 2x2")
                meta["raw_pattern"] = pattern
                meta["color_desc"] = raw.color_desc.decode("ascii", errors="ignore")
                meta["black_levels"] = np.array(raw.black_level_per_channel, dtype=np.float32)
                meta["white_levels"] = _extract_white_levels(raw)
                meta["camera_wb"] = np.array(raw.camera_whitebalance, dtype=np.float32)
                meta["daylight_wb"] = np.array(raw.daylight_whitebalance, dtype=np.float32)
                meta["rgb_xyz_matrix"] = np.array(raw.rgb_xyz_matrix[:3, :3], dtype=np.float32)
                meta["flip"] = int(raw.sizes.flip)
            else:
                if vis.shape != frames[0].shape:
                    raise ValueError(
                        f"Frame {path.name} shape {vis.shape} does not match {resolved[0].name} {frames[0].shape}"
                    )
                if not np.array_equal(pattern, meta["raw_pattern"]):
                    raise ValueError(f"Frame {path.name} has a different Bayer pattern than frame 0")

            frames.append(vis)

    shifts = detect_shifts(frames)

    return RawFrameSet(
        paths=resolved,
        frames=frames,
        raw_pattern=meta["raw_pattern"],
        color_desc=meta["color_desc"],
        black_levels=meta["black_levels"],
        white_levels=meta["white_levels"],
        camera_wb=meta["camera_wb"],
        daylight_wb=meta["daylight_wb"],
        rgb_xyz_matrix=meta["rgb_xyz_matrix"],
        flip=meta["flip"],
        shifts=shifts,
    )
