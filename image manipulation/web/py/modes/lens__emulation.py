"""Standalone Lens Emulation / Correction & Creative Optics compositor mode plugin."""

from pathlib import Path
from typing import Dict, List

import cv2

from core.lens import (
    ISOLATE_MODES,
    LensProfile,
    apply_lens_profile,
    blend_lens_samples,
    interpolate_lens_sample,
    list_profiles,
)

PROFILES_DIR = Path(__file__).resolve().parent.parent / "lens_profiles"
_PROFILE_CACHE: Dict[str, tuple[float, LensProfile]] = {}


def get_profile_choices(include_none: bool = False) -> List[str]:
    files = list_profiles(PROFILES_DIR)
    names = [p.name for p in files]
    if include_none:
        return ["(None)"] + names
    return names if names else ["(No profiles in lens_profiles/)"]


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
    ("profile", "combo", get_profile_choices(False), "Primary saved .vplens.json profile"),
    ("profile_b", "combo", get_profile_choices(True), "Optional second profile for Franken-Lens morphing"),
    ("morph_pct", "spin", (0, 100, 0), "Franken-Lens morph A (0%) -> B (100%)"),
    ("mode", "combo", ["emulate", "correct"], "Emulate (apply lens) or Correct (remove lens)"),
    ("isolate", "combo", list(ISOLATE_MODES), "Isolate/solo a single optical characteristic"),
    ("difference_view", "check", False, "Show amplified optical difference / ghost map"),
    ("focal_mm", "spin", (10, 400, 35), "Target focal length (mm) for zoom interpolation"),
    ("aperture_x10", "spin", (10, 220, 14), "Target aperture x10 (e.g. 14 = f/1.4, 28 = f/2.8)"),
    ("focus_pct", "spin", (0, 100, 100), "Focus blend (0 = near, 100 = far)"),
    ("distortion_pct", "spin", (-300, 300, 100), "Geometric distortion multiplier (-300% to +300%)"),
    ("ca_pct", "spin", (-300, 300, 100), "Lateral chromatic aberration multiplier (-300% to +300%)"),
    ("vignette_pct", "spin", (-300, 300, 100), "Vignetting multiplier (-300% anti-vignette to +300%)"),
    ("color_pct", "spin", (0, 200, 100), "Color cast & contrast multiplier (0% to 200%)"),
    ("softness_pct", "spin", (0, 200, 0), "Corner softness multiplier (0% to 200%)"),
    ("halation_pct", "spin", (0, 200, 0), "Vintage uncoated-glass halation & veiling glare (0% to 200%)"),
    ("swirl_pct", "spin", (-200, 200, 0), "Petzval / Helios outer-frame bokeh swirl (-200% to +200%)"),
]


def refresh_parameters():
    """Refresh available .vplens.json profiles dynamically for the UI."""
    choices_a = get_profile_choices(False)
    choices_b = get_profile_choices(True)
    for idx, p in enumerate(PARAMETERS):
        if p[0] == "profile":
            PARAMETERS[idx] = (p[0], p[1], choices_a, p[3])
        elif p[0] == "profile_b":
            PARAMETERS[idx] = (p[0], p[1], choices_b, p[3])


def process(
    img,
    profile="",
    profile_b="(None)",
    morph_pct=0,
    mode="emulate",
    isolate="all",
    difference_view=False,
    focal_mm=35,
    aperture_x10=14,
    focus_pct=100,
    distortion_pct=100,
    ca_pct=100,
    vignette_pct=100,
    color_pct=100,
    softness_pct=0,
    halation_pct=0,
    swirl_pct=0,
):
    if not profile or profile.startswith("("):
        return img

    f_mm = float(focal_mm)
    f_stop = max(0.7, float(aperture_x10) / 10.0)
    f_blend = float(focus_pct) / 100.0

    lens_a = _load_cached_profile(profile)
    sample = interpolate_lens_sample(lens_a, focal_mm=f_mm, aperture_fstop=f_stop, focus_blend=f_blend)

    if profile_b and not profile_b.startswith("(") and int(morph_pct) > 0:
        lens_b = _load_cached_profile(profile_b)
        sample_b = interpolate_lens_sample(lens_b, focal_mm=f_mm, aperture_fstop=f_stop, focus_blend=f_blend)
        sample = blend_lens_samples(sample, sample_b, morph=float(morph_pct) / 100.0)

    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    out_rgb = apply_lens_profile(
        rgb,
        sample,
        lens_a.metadata,
        mode=mode if mode in ("emulate", "correct") else "emulate",
        distortion_strength=float(distortion_pct) / 100.0,
        ca_strength=float(ca_pct) / 100.0,
        vignette_strength=float(vignette_pct) / 100.0,
        color_strength=float(color_pct) / 100.0,
        softness_strength=float(softness_pct) / 100.0,
        halation_strength=float(halation_pct) / 100.0,
        swirl_strength=float(swirl_pct) / 100.0,
        isolate=str(isolate),
        difference_view=bool(difference_view),
    )
    return cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)
