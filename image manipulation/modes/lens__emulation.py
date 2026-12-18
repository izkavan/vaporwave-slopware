"""Standalone Lens Emulation / Correction compositor mode plugin."""

from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

from core.lens import (
    LensProfile,
    apply_lens_profile,
    interpolate_lens_sample,
    list_profiles,
)

PROFILES_DIR = Path(__file__).resolve().parent.parent / "lens_profiles"
_PROFILE_CACHE: Dict[str, tuple[float, LensProfile]] = {}


def get_profile_choices() -> List[str]:
    files = list_profiles(PROFILES_DIR)
    if not files:
        return ["(No profiles in lens_profiles/)"]
    return [p.name for p in files]


def _load_cached_profile(filename: str) -> LensProfile:
    path = PROFILES_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Lens profile not found: {filename}")
    mtime = path.stat().st_mtime
    cached = _PROFILE_CACHE.get(filename)
    if cached is not None and cached[0] == mtime:
        return cached[1]
    prof = LensProfile.load(path)
    _PROFILE_CACHE[filename] = (mtime, prof)
    return prof


NAME = "Lens Emulation"
REQUIRED_CHANNELS = ["dynamic"]
PARAMETERS = [
    ("input_source", "source", "R", "Source channel to process through the selected lens profile"),
    ("profile", "combo", get_profile_choices(), "Saved .vplens.json profile from lens_profiles/"),
    ("mode", "combo", ["emulate", "correct"], "Emulate (apply lens character) or Correct (remove lens character)"),
    ("focal_mm", "spin", (10, 400, 35), "Target focal length (mm) for zoom interpolation"),
    ("aperture_x10", "spin", (10, 220, 14), "Target aperture x10 (e.g. 14 = f/1.4, 28 = f/2.8, 160 = f/16)"),
    ("focus_pct", "spin", (0, 100, 100), "Focus blend (0 = near, 100 = far)"),
    ("distortion_pct", "spin", (-300, 300, 100), "Geometric distortion multiplier (-300% to +300%)"),
    ("ca_pct", "spin", (-300, 300, 100), "Lateral chromatic aberration multiplier (-300% to +300%)"),
    ("vignette_pct", "spin", (-300, 300, 100), "Vignetting multiplier (-300% anti-vignette to +300%)"),
    ("color_pct", "spin", (0, 200, 100), "Color cast & contrast multiplier (0% to 200%)"),
    ("softness_pct", "spin", (0, 200, 0), "Corner softness multiplier (0% to 200%)"),
]


def refresh_parameters():
    """Refresh available .vplens.json profiles dynamically for the UI."""
    choices = get_profile_choices()
    for idx, p in enumerate(PARAMETERS):
        if p[0] == "profile":
            PARAMETERS[idx] = (p[0], p[1], choices, p[3])
            break


def process(
    img,
    profile="",
    mode="emulate",
    focal_mm=35,
    aperture_x10=14,
    focus_pct=100,
    distortion_pct=100,
    ca_pct=100,
    vignette_pct=100,
    color_pct=100,
    softness_pct=0,
):
    if not profile or profile.startswith("("):
        return img

    lens_profile = _load_cached_profile(profile)
    sample = interpolate_lens_sample(
        lens_profile,
        focal_mm=float(focal_mm),
        aperture_fstop=max(0.7, float(aperture_x10) / 10.0),
        focus_blend=float(focus_pct) / 100.0,
    )

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    out_rgb = apply_lens_profile(
        rgb,
        sample,
        lens_profile.metadata,
        mode=mode if mode in ("emulate", "correct") else "emulate",
        distortion_strength=float(distortion_pct) / 100.0,
        ca_strength=float(ca_pct) / 100.0,
        vignette_strength=float(vignette_pct) / 100.0,
        color_strength=float(color_pct) / 100.0,
        softness_strength=float(softness_pct) / 100.0,
    )
    return cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)
