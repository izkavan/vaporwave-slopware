"""Lens parameter interpolation, Franken-Lens blending, and creative emulation/correction engine (Phases 1C & 1E)."""

from typing import Literal, Optional

import cv2
import numpy as np

from .profile import (
    ChromaticAberrationCoeffs,
    ColorProfile,
    DistortionCoeffs,
    LensMetadata,
    LensProfile,
    LensSample,
    SharpnessProfile,
    VignettingCoeffs,
)

_FOCUS_TIER_POS = {"near": 0.0, "mid": 0.5, "far": 1.0}

ISOLATE_MODES = (
    "all",
    "distortion",
    "ca",
    "vignette",
    "color",
    "softness",
    "halation",
    "swirl",
)


def _srgb_to_linear(srgb_01: np.ndarray) -> np.ndarray:
    x = np.clip(srgb_01, 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, np.power((x + 0.055) / 1.055, 2.4))


def _linear_to_srgb(linear_01: np.ndarray) -> np.ndarray:
    x = np.clip(linear_01, 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1.0 / 2.4) - 0.055)


def interpolate_lens_sample(
    profile: LensProfile,
    focal_mm: float,
    aperture_fstop: float,
    focus_blend: float = 1.0,
) -> LensSample:
    """
    Smoothly interpolate optical parameters for any arbitrary `(focal_mm, aperture_fstop, focus_blend)`
    from all `analyzed=True` samples in a `LensProfile` using log-space inverse-distance weighting.
    """
    analyzed = [s for s in profile.samples if s.analyzed]
    if not analyzed:
        raise ValueError(f"Lens profile '{profile.metadata.name}' has no analyzed samples yet.")

    if len(analyzed) == 1:
        return analyzed[0]

    target_lf = float(np.log2(max(focal_mm, 1.0)))
    target_la = float(np.log2(max(aperture_fstop, 0.5)))
    target_fb = float(np.clip(focus_blend, 0.0, 1.0))

    weights = []
    for s in analyzed:
        lf = float(np.log2(max(s.focal_length_mm, 1.0)))
        la = float(np.log2(max(s.aperture_fstop, 0.5)))
        fb = _FOCUS_TIER_POS.get(s.focus_tier, 1.0)

        d2 = ((lf - target_lf) * 2.5) ** 2 + ((la - target_la) * 0.8) ** 2 + ((fb - target_fb) * 1.2) ** 2
        if d2 < 1e-9:
            return s
        weights.append(1.0 / (d2 + 1e-6))

    w = np.array(weights, dtype=np.float64)
    w /= np.sum(w)

    def _blend(vals) -> float:
        return float(np.dot(w, vals))

    dist = DistortionCoeffs(
        k1=round(_blend([s.distortion.k1 for s in analyzed]), 6),
        k2=round(_blend([s.distortion.k2 for s in analyzed]), 6),
        k3=round(_blend([s.distortion.k3 for s in analyzed]), 6),
        p1=round(_blend([s.distortion.p1 for s in analyzed]), 6),
        p2=round(_blend([s.distortion.p2 for s in analyzed]), 6),
        fx=round(_blend([s.distortion.fx for s in analyzed]), 2),
        fy=round(_blend([s.distortion.fy for s in analyzed]), 2),
        cx=round(_blend([s.distortion.cx for s in analyzed]), 5),
        cy=round(_blend([s.distortion.cy for s in analyzed]), 5),
        reprojection_error_px=round(_blend([s.distortion.reprojection_error_px for s in analyzed]), 4),
    )

    ca = ChromaticAberrationCoeffs(
        r_scale=round(_blend([s.chromatic_aberration.r_scale for s in analyzed]), 6),
        b_scale=round(_blend([s.chromatic_aberration.b_scale for s in analyzed]), 6),
        r_k1=round(_blend([s.chromatic_aberration.r_k1 for s in analyzed]), 6),
        b_k1=round(_blend([s.chromatic_aberration.b_k1 for s in analyzed]), 6),
        max_corner_shift_px=round(_blend([s.chromatic_aberration.max_corner_shift_px for s in analyzed]), 3),
    )

    vig = VignettingCoeffs(
        v1=round(_blend([s.vignetting.v1 for s in analyzed]), 5),
        v2=round(_blend([s.vignetting.v2 for s in analyzed]), 5),
        v3=round(_blend([s.vignetting.v3 for s in analyzed]), 5),
        corner_falloff_ev=round(_blend([s.vignetting.corner_falloff_ev for s in analyzed]), 3),
    )

    mats = np.array([s.color.matrix_3x3 for s in analyzed], dtype=np.float64)
    blended_mat = np.tensordot(w, mats, axes=1)
    wbs = np.array([s.color.wb_shift_rgb for s in analyzed], dtype=np.float64)
    blended_wb = np.tensordot(w, wbs, axes=1)
    color = ColorProfile(
        matrix_3x3=[[round(float(v), 5) for v in row] for row in blended_mat],
        wb_shift_rgb=[round(float(v), 4) for v in blended_wb],
        contrast_gamma=round(_blend([s.color.contrast_gamma for s in analyzed]), 3),
    )

    sharp = SharpnessProfile(
        center_acutance=round(_blend([s.sharpness.center_acutance for s in analyzed]), 4),
        midframe_acutance=round(_blend([s.sharpness.midframe_acutance for s in analyzed]), 4),
        corner_acutance=round(_blend([s.sharpness.corner_acutance for s in analyzed]), 4),
        effective_fov_deg=round(_blend([s.sharpness.effective_fov_deg for s in analyzed]), 2),
    )

    tier: Literal["near", "mid", "far"] = "near" if target_fb < 0.33 else ("far" if target_fb > 0.67 else "mid")
    return LensSample(
        focal_length_mm=round(float(focal_mm), 2),
        aperture_fstop=round(float(aperture_fstop), 2),
        focus_tier=tier,
        analyzed=True,
        distortion=dist,
        chromatic_aberration=ca,
        vignetting=vig,
        color=color,
        sharpness=sharp,
    )


def blend_lens_samples(
    sample_a: LensSample,
    sample_b: LensSample,
    morph: float = 0.5,
    distortion_src: Literal["blend", "a", "b"] = "blend",
    ca_src: Literal["blend", "a", "b"] = "blend",
    vignette_src: Literal["blend", "a", "b"] = "blend",
    color_src: Literal["blend", "a", "b"] = "blend",
) -> LensSample:
    """
    Franken-Lens blender: morph smoothly between two LensSamples (`morph` in `[0.0, 1.0]`),
    or cherry-pick individual optical subsystems from Lens A or Lens B.
    """
    t = float(np.clip(morph, 0.0, 1.0))

    def _w(src: str) -> float:
        if src == "a":
            return 0.0
        if src == "b":
            return 1.0
        return t

    def _lerp(a: float, b: float, w: float) -> float:
        return (1.0 - w) * a + w * b

    wd = _w(distortion_src)
    dist = DistortionCoeffs(
        k1=round(_lerp(sample_a.distortion.k1, sample_b.distortion.k1, wd), 6),
        k2=round(_lerp(sample_a.distortion.k2, sample_b.distortion.k2, wd), 6),
        k3=round(_lerp(sample_a.distortion.k3, sample_b.distortion.k3, wd), 6),
        p1=round(_lerp(sample_a.distortion.p1, sample_b.distortion.p1, wd), 6),
        p2=round(_lerp(sample_a.distortion.p2, sample_b.distortion.p2, wd), 6),
        fx=round(_lerp(sample_a.distortion.fx, sample_b.distortion.fx, wd), 2),
        fy=round(_lerp(sample_a.distortion.fy, sample_b.distortion.fy, wd), 2),
        cx=round(_lerp(sample_a.distortion.cx, sample_b.distortion.cx, wd), 5),
        cy=round(_lerp(sample_a.distortion.cy, sample_b.distortion.cy, wd), 5),
        reprojection_error_px=round(_lerp(sample_a.distortion.reprojection_error_px, sample_b.distortion.reprojection_error_px, wd), 4),
    )

    wc = _w(ca_src)
    ca = ChromaticAberrationCoeffs(
        r_scale=round(_lerp(sample_a.chromatic_aberration.r_scale, sample_b.chromatic_aberration.r_scale, wc), 6),
        b_scale=round(_lerp(sample_a.chromatic_aberration.b_scale, sample_b.chromatic_aberration.b_scale, wc), 6),
        r_k1=round(_lerp(sample_a.chromatic_aberration.r_k1, sample_b.chromatic_aberration.r_k1, wc), 6),
        b_k1=round(_lerp(sample_a.chromatic_aberration.b_k1, sample_b.chromatic_aberration.b_k1, wc), 6),
        max_corner_shift_px=round(_lerp(sample_a.chromatic_aberration.max_corner_shift_px, sample_b.chromatic_aberration.max_corner_shift_px, wc), 3),
    )

    wv = _w(vignette_src)
    vig = VignettingCoeffs(
        v1=round(_lerp(sample_a.vignetting.v1, sample_b.vignetting.v1, wv), 5),
        v2=round(_lerp(sample_a.vignetting.v2, sample_b.vignetting.v2, wv), 5),
        v3=round(_lerp(sample_a.vignetting.v3, sample_b.vignetting.v3, wv), 5),
        corner_falloff_ev=round(_lerp(sample_a.vignetting.corner_falloff_ev, sample_b.vignetting.corner_falloff_ev, wv), 3),
    )

    wcol = _w(color_src)
    mat_a = np.array(sample_a.color.matrix_3x3, dtype=np.float64)
    mat_b = np.array(sample_b.color.matrix_3x3, dtype=np.float64)
    mat = (1.0 - wcol) * mat_a + wcol * mat_b
    wb_a = np.array(sample_a.color.wb_shift_rgb, dtype=np.float64)
    wb_b = np.array(sample_b.color.wb_shift_rgb, dtype=np.float64)
    wb = (1.0 - wcol) * wb_a + wcol * wb_b
    color = ColorProfile(
        matrix_3x3=[[round(float(v), 5) for v in row] for row in mat],
        wb_shift_rgb=[round(float(v), 4) for v in wb],
        contrast_gamma=round(_lerp(sample_a.color.contrast_gamma, sample_b.color.contrast_gamma, wcol), 3),
    )

    sharp = SharpnessProfile(
        center_acutance=round(_lerp(sample_a.sharpness.center_acutance, sample_b.sharpness.center_acutance, t), 4),
        midframe_acutance=round(_lerp(sample_a.sharpness.midframe_acutance, sample_b.sharpness.midframe_acutance, t), 4),
        corner_acutance=round(_lerp(sample_a.sharpness.corner_acutance, sample_b.sharpness.corner_acutance, t), 4),
        effective_fov_deg=round(_lerp(sample_a.sharpness.effective_fov_deg, sample_b.sharpness.effective_fov_deg, t), 2),
    )

    return LensSample(
        focal_length_mm=round(_lerp(sample_a.focal_length_mm, sample_b.focal_length_mm, t), 2),
        aperture_fstop=round(_lerp(sample_a.aperture_fstop, sample_b.aperture_fstop, t), 2),
        focus_tier=sample_a.focus_tier if t < 0.5 else sample_b.focus_tier,
        analyzed=True,
        distortion=dist,
        chromatic_aberration=ca,
        vignetting=vig,
        color=color,
        sharpness=sharp,
    )


def apply_lens_profile(
    rgb: np.ndarray,
    sample: LensSample,
    metadata: LensMetadata,
    mode: Literal["emulate", "correct"] = "emulate",
    distortion_strength: float = 1.0,
    ca_strength: float = 1.0,
    vignette_strength: float = 1.0,
    color_strength: float = 1.0,
    softness_strength: float = 0.0,
    halation_strength: float = 0.0,
    swirl_strength: float = 0.0,
    isolate: str = "all",
    difference_view: bool = False,
    difference_gain: float = 4.0,
) -> np.ndarray:
    """
    Either **emulate** (apply / over-exaggerate) or **correct** (remove) a lens sample's
    optical characteristics on an RGB uint8 image.

    Phase 1E creative controls:
      - Bipolar multipliers (`-3.0` to `+3.0`) for distortion, CA, and vignetting.
      - `isolate`: `"all"`, `"distortion"`, `"ca"`, `"vignette"`, `"color"`, `"softness"`, `"halation"`, `"swirl"`.
      - `halation_strength`: vintage uncoated-glass highlight bloom & veiling glare (`0.0` to `2.0`).
      - `swirl_strength`: Petzval / Helios tangential outer-frame bokeh swirl (`-2.0` to `+2.0`).
      - `difference_view`: outputs `|processed - original| * difference_gain` to isolate optical artifacts.
    """
    iso = (isolate or "all").lower()
    if iso != "all":
        distortion_strength = distortion_strength if iso == "distortion" else 0.0
        ca_strength = ca_strength if iso == "ca" else 0.0
        vignette_strength = vignette_strength if iso == "vignette" else 0.0
        color_strength = color_strength if iso == "color" else 0.0
        softness_strength = softness_strength if iso == "softness" else 0.0
        halation_strength = halation_strength if iso == "halation" else 0.0
        swirl_strength = swirl_strength if iso == "swirl" else 0.0

    h, w = rgb.shape[:2]
    cx = float(sample.distortion.cx * w)
    cy = float(sample.distortion.cy * h)
    r_max = float(np.hypot(cx, cy))

    if sample.distortion.fx > 0 and metadata.sensor_width_mm > 0:
        fx = float(w) * (sample.focal_length_mm / max(metadata.sensor_width_mm, 1.0))
    else:
        fx = float(w)
    fx = max(fx, 0.25 * w)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xn = (xx - cx) / fx
    yn = (yy - cy) / fx
    r2 = xn * xn + yn * yn
    r_norm = np.hypot(xx - cx, yy - cy) / max(r_max, 1.0)
    r_norm2 = r_norm * r_norm

    sign = 1.0 if mode == "emulate" else -1.0

    # --- 1. Combined Geometric Distortion + Lateral CA + Petzval Swirl in a single remap pass ---
    k1 = float(sample.distortion.k1) * distortion_strength
    k2 = float(sample.distortion.k2) * distortion_strength
    k3 = float(sample.distortion.k3) * distortion_strength
    p1 = float(sample.distortion.p1) * distortion_strength
    p2 = float(sample.distortion.p2) * distortion_strength

    radial_poly = 1.0 + k1 * r2 + k2 * (r2 * r2) + k3 * (r2 * r2 * r2)
    radial_poly = np.clip(radial_poly, 0.25, 4.0)

    if mode == "emulate":
        base_scale = 1.0 / radial_poly
        tan_x = -(2.0 * p1 * xn * yn + p2 * (r2 + 2.0 * xn * xn))
        tan_y = -(p1 * (r2 + 2.0 * yn * yn) + 2.0 * p2 * xn * yn)
    else:
        base_scale = radial_poly
        tan_x = 2.0 * p1 * xn * yn + p2 * (r2 + 2.0 * xn * xn)
        tan_y = p1 * (r2 + 2.0 * yn * yn) + 2.0 * p2 * xn * yn

    # Optional Petzval / Helios tangential swirl (rotates outer frame smoothly by r^2)
    if abs(swirl_strength) > 1e-4:
        swirl_weight = np.clip((r_norm - 0.18) / 0.82, 0.0, 1.0) ** 2
        theta = swirl_weight * float(swirl_strength) * 0.35
        cos_t = np.cos(theta)
        sin_t = np.sin(theta)
        xn_rot = xn * cos_t - yn * sin_t
        yn_rot = xn * sin_t + yn * cos_t
    else:
        xn_rot, yn_rot = xn, yn

    dr_r = ((sample.chromatic_aberration.r_scale - 1.0) + sample.chromatic_aberration.r_k1 * r_norm2) * ca_strength
    dr_b = ((sample.chromatic_aberration.b_scale - 1.0) + sample.chromatic_aberration.b_k1 * r_norm2) * ca_strength

    ca_lookup_factors = [
        1.0 / np.clip(1.0 + sign * dr_r, 0.80, 1.25),
        np.ones_like(r_norm2),
        1.0 / np.clip(1.0 + sign * dr_b, 0.80, 1.25),
    ]

    needs_remap = (
        abs(distortion_strength) > 1e-4
        or abs(ca_strength) > 1e-4
        or abs(swirl_strength) > 1e-4
    )
    if needs_remap:
        warped = np.empty_like(rgb)
        for ch in range(3):
            ch_scale = base_scale * ca_lookup_factors[ch]
            map_x = (cx + (xn_rot * ch_scale + tan_x) * fx).astype(np.float32)
            map_y = (cy + (yn_rot * ch_scale + tan_y) * fx).astype(np.float32)
            warped[:, :, ch] = cv2.remap(
                rgb[:, :, ch],
                map_x,
                map_y,
                interpolation=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_REFLECT101,
            )
    else:
        warped = rgb.copy()

    # Subtle tangential blur streaks in outer frame when Petzval swirl is strong
    if abs(swirl_strength) > 0.15:
        swirl_blur = cv2.GaussianBlur(warped, (0, 0), sigmaX=max(1.0, abs(swirl_strength) * min(h, w) / 260.0))
        sw_mask = (np.clip((r_norm - 0.35) / 0.65, 0.0, 1.0) ** 2 * min(abs(swirl_strength) * 0.45, 0.75))[..., None]
        warped = np.clip(
            np.round(warped.astype(np.float32) * (1.0 - sw_mask) + swirl_blur.astype(np.float32) * sw_mask),
            0,
            255,
        ).astype(np.uint8)

    # --- 2. Optional Corner Softness Emulation (emulate mode only) ---
    if mode == "emulate" and softness_strength > 0.0:
        c_ac = sample.sharpness.center_acutance
        e_ac = sample.sharpness.corner_acutance
        drop_ratio = max(0.25, (c_ac - e_ac) / max(c_ac, 1e-4)) if (c_ac > 0 and e_ac > 0) else 0.35
        sigma = max(0.8, min(12.0, (min(h, w) / 400.0) * drop_ratio * softness_strength * 2.5))
        blurred = cv2.GaussianBlur(warped, (0, 0), sigmaX=sigma)
        blend_w = np.clip((r_norm - 0.25) / 0.75, 0.0, 1.0) ** 2
        blend_w = np.clip(blend_w * min(softness_strength, 1.5), 0.0, 1.0)[..., None]
        warped = np.clip(
            np.round(warped.astype(np.float32) * (1.0 - blend_w) + blurred.astype(np.float32) * blend_w),
            0,
            255,
        ).astype(np.uint8)

    # --- 3. Linear-Light Vignetting, Color Character & Vintage Halation ---
    lin = _srgb_to_linear(warped.astype(np.float32) / 255.0)

    if abs(vignette_strength) > 1e-4:
        v1 = float(sample.vignetting.v1)
        v2 = float(sample.vignetting.v2)
        v3 = float(sample.vignetting.v3)
        vig_curve = 1.0 + v1 * r_norm2 + v2 * (r_norm2 ** 2) + v3 * (r_norm2 ** 3)
        vig_curve = np.clip(vig_curve, 0.12, 2.0)
        if mode == "emulate":
            gain = np.power(vig_curve, float(vignette_strength))
        else:
            gain = np.power(vig_curve, -float(vignette_strength))
        lin *= gain[:, :, None]

    if abs(color_strength) > 1e-4:
        mat = np.array(sample.color.matrix_3x3, dtype=np.float32)
        if mode == "correct":
            try:
                mat = np.linalg.inv(mat.astype(np.float64)).astype(np.float32)
            except np.linalg.LinAlgError:
                mat = np.eye(3, dtype=np.float32)
        blended_mat = np.eye(3, dtype=np.float32) * (1.0 - color_strength) + mat * color_strength
        lin = np.tensordot(lin, blended_mat.T, axes=1)
        np.maximum(lin, 0.0, out=lin)

        g = float(sample.color.contrast_gamma)
        if abs(g - 1.0) > 1e-3:
            eff_gamma = (
                1.0 + (g - 1.0) * color_strength
                if mode == "emulate"
                else 1.0 / max(1.0 + (g - 1.0) * color_strength, 0.3)
            )
            lin = np.power(np.clip(lin, 0.0, 1.0), eff_gamma)

    if halation_strength > 1e-4:
        # Highlight extraction + warm red-orange film/uncoated-glass halation bloom + subtle veiling glare
        hl = np.maximum(lin - 0.55, 0.0)
        s1 = max(2.0, min(h, w) * 0.012)
        s2 = max(6.0, min(h, w) * 0.045)
        bloom = 0.6 * cv2.GaussianBlur(hl, (0, 0), sigmaX=s1) + 0.4 * cv2.GaussianBlur(hl, (0, 0), sigmaX=s2)
        hal_tint = np.array([1.0, 0.42, 0.18], dtype=np.float32)[None, None, :]
        veiling = 0.018 * float(halation_strength) * float(np.mean(lin))
        lin = lin + bloom * hal_tint * (1.6 * float(halation_strength)) + veiling

    srgb_out = _linear_to_srgb(lin)
    out_u8 = np.clip(np.round(srgb_out * 255.0), 0, 255).astype(np.uint8)

    if difference_view:
        diff = np.abs(out_u8.astype(np.float32) - rgb.astype(np.float32)) * float(max(difference_gain, 0.5))
        return np.clip(np.round(diff), 0, 255).astype(np.uint8)

    return out_u8
