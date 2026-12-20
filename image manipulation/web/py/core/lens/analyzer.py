"""Optical characteristic detection engine for Lens Lab (Phase 1B)."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .profile import (
    ChromaticAberrationCoeffs,
    ColorProfile,
    DistortionCoeffs,
    LensMetadata,
    LensSample,
    SharpnessProfile,
    VignettingCoeffs,
)
from .target_gen import (
    CHARUCO_COLS,
    CHARUCO_DICT_ID,
    CHARUCO_MARKER_LEN,
    CHARUCO_ROWS,
    CHARUCO_SQUARE_LEN,
    REFERENCE_PATCHES,
    generate_calibration_target,
)

RAW_EXTS = {".arw", ".dng", ".nef", ".cr2", ".cr3", ".raf", ".orf", ".rw2"}


@dataclass
class AnalysisDiagnostics:
    corners_detected: int
    corners_xy: np.ndarray               # (N, 2) float32
    ca_r_vectors: Optional[np.ndarray]   # (N, 2) float32 (r - g)
    ca_b_vectors: Optional[np.ndarray]   # (N, 2) float32 (b - g)
    patch_quads: Optional[List[np.ndarray]]  # list of 4x2 float32 quads in image coords
    homography_ref_to_img: Optional[np.ndarray]  # 3x3 float64


def load_calibration_image(path: str | Path) -> np.ndarray:
    """Load a calibration image (PNG/JPEG/TIFF or RAW .ARW/.DNG) as an RGB uint8 array."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Calibration image not found: {p}")

    if p.suffix.lower() in RAW_EXTS:
        import rawpy

        with rawpy.imread(str(p)) as raw:
            return raw.postprocess(use_camera_wb=True, no_auto_bright=True, output_bps=8)

    bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
    if bgr is None:
        raise IOError(f"Failed to decode image: {p}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _srgb_to_linear(srgb_01: np.ndarray) -> np.ndarray:
    x = np.clip(srgb_01, 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, np.power((x + 0.055) / 1.055, 2.4))


def _build_charuco_board():
    aruco_dict = cv2.aruco.getPredefinedDictionary(CHARUCO_DICT_ID)
    return cv2.aruco.CharucoBoard(
        (CHARUCO_COLS, CHARUCO_ROWS),
        CHARUCO_SQUARE_LEN,
        CHARUCO_MARKER_LEN,
        aruco_dict,
    )


def _detect_charuco_corners(gray: np.ndarray):
    board = _build_charuco_board()
    detector = cv2.aruco.CharucoDetector(board)
    corners, ids, _, _ = detector.detectBoard(gray)
    if corners is None or ids is None or len(ids) < 8:
        return board, None, None

    # Refine sub-pixel accuracy on grayscale/green channel
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-4)
    win = max(3, min(11, int(min(gray.shape[:2]) * 0.008)))
    corners_ref = cv2.cornerSubPix(gray, corners.astype(np.float32).copy(), (win, win), (-1, -1), criteria)
    return board, corners_ref, ids


def analyze_distortion(
    img_shape: Tuple[int, int],
    board,
    corners: np.ndarray,
    ids: np.ndarray,
    focal_length_mm: float,
    sensor_width_mm: float,
) -> Tuple[DistortionCoeffs, float]:
    """Solve Brown-Conrady radial/tangential distortion (k1, k2, k3, p1, p2) & effective FOV."""
    h, w = img_shape[:2]
    all_obj = board.getChessboardCorners()
    obj_pts = all_obj[ids.flatten()].astype(np.float32)
    img_pts = corners.reshape(-1, 1, 2).astype(np.float32)

    # Initial camera matrix guess from focal length & sensor width
    fx_guess = float(w) * (focal_length_mm / max(sensor_width_mm, 1.0)) if focal_length_mm > 0 else float(w)
    fx_guess = float(np.clip(fx_guess, 0.25 * w, 20.0 * w))
    K_init = np.array(
        [
            [fx_guess, 0.0, w / 2.0],
            [0.0, fx_guess, h / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    dist_init = np.zeros((5, 1), dtype=np.float64)

    flags = (
        cv2.CALIB_USE_INTRINSIC_GUESS
        | cv2.CALIB_FIX_ASPECT_RATIO
        | cv2.CALIB_FIX_PRINCIPAL_POINT
    )
    rms, K, dist, _, _ = cv2.calibrateCamera(
        [obj_pts],
        [img_pts],
        (w, h),
        K_init,
        dist_init,
        flags=flags,
    )
    d = dist.flatten()
    fx = float(K[0, 0])
    fy = float(K[1, 1])
    cx_norm = float(K[0, 2]) / float(w)
    cy_norm = float(K[1, 2]) / float(h)
    fov_deg = float(2.0 * np.degrees(np.arctan(w / (2.0 * max(fx, 1.0)))))

    coeffs = DistortionCoeffs(
        k1=round(float(d[0]), 6),
        k2=round(float(d[1]), 6),
        p1=round(float(d[2]), 6),
        p2=round(float(d[3]), 6),
        k3=round(float(d[4]), 6) if len(d) > 4 else 0.0,
        fx=round(fx, 2),
        fy=round(fy, 2),
        cx=round(cx_norm, 5),
        cy=round(cy_norm, 5),
        reprojection_error_px=round(float(rms), 4),
    )
    return coeffs, round(fov_deg, 2)


def analyze_chromatic_aberration(
    rgb: np.ndarray,
    corners_g: np.ndarray,
) -> Tuple[ChromaticAberrationCoeffs, np.ndarray, np.ndarray]:
    """
    Measure lateral chromatic aberration by refining ChArUco corners independently
    in R, G, and B channels and fitting radial scale + k1 shifts relative to Green.
    """
    h, w = rgb.shape[:2]
    cx, cy = w / 2.0, h / 2.0
    r_max = float(np.hypot(cx, cy))

    r_ch = rgb[:, :, 0]
    b_ch = rgb[:, :, 2]

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-4)
    win = max(3, min(11, int(min(h, w) * 0.008)))

    pts_g = corners_g.reshape(-1, 2).astype(np.float32)
    pts_r = cv2.cornerSubPix(r_ch, corners_g.astype(np.float32).copy(), (win, win), (-1, -1), criteria).reshape(-1, 2)
    pts_b = cv2.cornerSubPix(b_ch, corners_g.astype(np.float32).copy(), (win, win), (-1, -1), criteria).reshape(-1, 2)

    vec_r = pts_r - pts_g
    vec_b = pts_b - pts_g

    dx = pts_g[:, 0] - cx
    dy = pts_g[:, 1] - cy
    r = np.hypot(dx, dy)
    valid = r > (0.08 * r_max)

    def _fit_radial(vec: np.ndarray) -> Tuple[float, float]:
        if np.count_nonzero(valid) < 6:
            return 1.0, 0.0
        rv = r[valid]
        rn = rv / r_max
        # Radial projection of (ch - g) normalized by radius r
        dr_over_r = (vec[valid, 0] * dx[valid] + vec[valid, 1] * dy[valid]) / (rv * rv)
        # Reject extreme outliers (> 3% radial shift)
        inliers = np.abs(dr_over_r) < 0.03
        if np.count_nonzero(inliers) < 4:
            return 1.0, 0.0
        rn_in = rn[inliers]
        y_in = dr_over_r[inliers]
        A = np.column_stack([np.ones_like(rn_in), rn_in * rn_in])
        sol, _, _, _ = np.linalg.lstsq(A, y_in, rcond=None)
        return float(1.0 + sol[0]), float(sol[1])

    r_scale, r_k1 = _fit_radial(vec_r)
    b_scale, b_k1 = _fit_radial(vec_b)

    # Corner radial shift in pixels at r_norm = 1.0
    corner_shift_r = abs((r_scale - 1.0) + r_k1) * r_max
    corner_shift_b = abs((b_scale - 1.0) + b_k1) * r_max
    max_corner_shift = max(corner_shift_r, corner_shift_b)

    coeffs = ChromaticAberrationCoeffs(
        r_scale=round(r_scale, 6),
        b_scale=round(b_scale, 6),
        r_k1=round(r_k1, 6),
        b_k1=round(b_k1, 6),
        max_corner_shift_px=round(float(max_corner_shift), 3),
    )
    return coeffs, vec_r, vec_b


def _fit_vignette_polynomial(r_norm: np.ndarray, rel_brightness: np.ndarray, degree: int = 3) -> VignettingCoeffs:
    """Fit 1 + v1*r^2 + v2*r^4 (+ v3*r^6) to relative radial luminance."""
    valid = (r_norm >= 0.0) & (r_norm <= 1.2) & (rel_brightness > 0.05) & (rel_brightness < 1.5)
    if np.count_nonzero(valid) < 20:
        return VignettingCoeffs()

    rv = r_norm[valid]
    yv = rel_brightness[valid] - 1.0
    r2 = rv * rv
    if degree == 2:
        A = np.column_stack([r2, r2 * r2])
        reg = 1e-2 * np.eye(2)
        sol = np.linalg.solve(A.T @ A + reg, A.T @ yv)
        v1, v2, v3 = float(sol[0]), float(sol[1]), 0.0
    else:
        A = np.column_stack([r2, r2 * r2, r2 * r2 * r2])
        reg = 1e-3 * np.eye(3)
        sol = np.linalg.solve(A.T @ A + reg, A.T @ yv)
        v1, v2, v3 = float(sol[0]), float(sol[1]), float(sol[2])

    corner_val = float(np.clip(1.0 + v1 + v2 + v3, 0.05, 1.5))
    corner_ev = float(np.log2(corner_val))
    return VignettingCoeffs(
        v1=round(v1, 5),
        v2=round(v2, 5),
        v3=round(v3, 5),
        corner_falloff_ev=round(corner_ev, 3),
    )


def analyze_vignetting(
    chart_rgb: np.ndarray,
    flat_field_rgb: Optional[np.ndarray] = None,
) -> VignettingCoeffs:
    """
    Estimate radial light falloff (vignetting).
    Uses the dedicated flat-field image when provided; otherwise samples bright
    white-background pixels across the calibration chart.
    """
    if flat_field_rgb is not None:
        small = cv2.resize(flat_field_rgb, (256, int(256 * flat_field_rgb.shape[0] / flat_field_rgb.shape[1])), interpolation=cv2.INTER_AREA)
        lin = _srgb_to_linear(small.astype(np.float32) / 255.0)
        lum = 0.2126 * lin[:, :, 0] + 0.7152 * lin[:, :, 1] + 0.0722 * lin[:, :, 2]
        h, w = lum.shape
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cx, cy = w / 2.0, h / 2.0
        r_norm = np.hypot(xx - cx, yy - cy) / float(np.hypot(cx, cy))
        center_val = float(np.median(lum[r_norm < 0.12]))
        if center_val <= 1e-4:
            return VignettingCoeffs()
        return _fit_vignette_polynomial(r_norm.ravel(), (lum / center_val).ravel())

    # Chart-only fallback: use bright neutral white background pixels (above 85th percentile locally)
    small = cv2.resize(chart_rgb, (320, int(320 * chart_rgb.shape[0] / chart_rgb.shape[1])), interpolation=cv2.INTER_AREA)
    lin = _srgb_to_linear(small.astype(np.float32) / 255.0)
    lum = 0.2126 * lin[:, :, 0] + 0.7152 * lin[:, :, 1] + 0.0722 * lin[:, :, 2]
    sat = np.max(lin, axis=-1) - np.min(lin, axis=-1)
    h, w = lum.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = w / 2.0, h / 2.0
    r_norm = np.hypot(xx - cx, yy - cy) / float(np.hypot(cx, cy))

    # Select bright neutral pixels (white paper/screen regions)
    white_thr = float(np.percentile(lum, 70)) * 0.75
    white_mask = (lum > white_thr) & (sat < 0.12)
    center_white = white_mask & (r_norm < 0.25)
    if np.count_nonzero(center_white) < 10 or np.count_nonzero(white_mask) < 40:
        return VignettingCoeffs()

    center_val = float(np.percentile(lum[center_white], 85))
    if center_val <= 1e-4:
        return VignettingCoeffs()

    return _fit_vignette_polynomial(r_norm[white_mask], lum[white_mask] / center_val, degree=2)


def _compute_ref_to_img_homography(
    board,
    corners: np.ndarray,
    ids: np.ndarray,
) -> Tuple[Optional[np.ndarray], Tuple[int, int, int, int], Tuple[int, int, int, int]]:
    """Compute homography from the canonical 1920x1080 target coordinates into the captured image."""
    _, spec = generate_calibration_target(1920, 1080)
    bx, by, bw, bh = spec.board_rect
    sq_px = bw / float(CHARUCO_COLS)

    # Canonical target pixel coords for every detected ChArUco corner ID
    all_obj = board.getChessboardCorners()
    # In board coords, corner (col, row) is at ((col+1)*sq_len, (row+1)*sq_len)
    ref_pts = []
    for cid in ids.flatten():
        ox, oy, _ = all_obj[int(cid)]
        col = ox / CHARUCO_SQUARE_LEN
        row = oy / CHARUCO_SQUARE_LEN
        ref_pts.append([bx + col * sq_px, by + row * sq_px])

    ref_arr = np.array(ref_pts, dtype=np.float32)
    img_arr = corners.reshape(-1, 2).astype(np.float32)
    if len(ref_arr) < 4:
        return None, spec.board_rect, spec.strip_rect

    H, _ = cv2.findHomography(ref_arr, img_arr, cv2.RANSAC, 5.0)
    return H, spec.board_rect, spec.strip_rect


def analyze_color(
    rgb: np.ndarray,
    homography_ref_to_img: Optional[np.ndarray],
    strip_rect: Tuple[int, int, int, int],
) -> Tuple[ColorProfile, Optional[List[np.ndarray]]]:
    """Sample the 18 standardized sRGB patches via chart homography and fit color cast & contrast."""
    if homography_ref_to_img is None:
        return ColorProfile(), None

    h_img, w_img = rgb.shape[:2]
    strip_x0, strip_y0, strip_w, strip_h = strip_rect
    n_patches = len(REFERENCE_PATCHES)
    pad = max(4, int(strip_w * 0.004))
    patch_w = (strip_w - pad * (n_patches + 1)) // n_patches
    patch_h = strip_h - 2 * pad

    measured_lin = []
    ref_lin = []
    quads: List[np.ndarray] = []

    for idx, (_name, ref_rgb_u8) in enumerate(REFERENCE_PATCHES):
        px0 = strip_x0 + pad + idx * (patch_w + pad)
        py0 = strip_y0 + pad
        # Inner 50% of patch to avoid border bleed
        ix0 = px0 + patch_w * 0.25
        ix1 = px0 + patch_w * 0.75
        iy0 = py0 + patch_h * 0.25
        iy1 = py0 + patch_h * 0.75

        ref_quad = np.array([[[ix0, iy0], [ix1, iy0], [ix1, iy1], [ix0, iy1]]], dtype=np.float32)
        img_quad = cv2.perspectiveTransform(ref_quad, homography_ref_to_img)[0]
        quads.append(img_quad)

        # Sample pixels inside projected quad
        x_min = max(0, int(np.floor(img_quad[:, 0].min())))
        x_max = min(w_img, int(np.ceil(img_quad[:, 0].max())))
        y_min = max(0, int(np.floor(img_quad[:, 1].min())))
        y_max = min(h_img, int(np.ceil(img_quad[:, 1].max())))
        if x_max - x_min < 2 or y_max - y_min < 2:
            continue

        patch_roi = rgb[y_min:y_max, x_min:x_max].astype(np.float32) / 255.0
        med_srgb = np.median(patch_roi.reshape(-1, 3), axis=0)
        measured_lin.append(_srgb_to_linear(med_srgb))
        ref_lin.append(_srgb_to_linear(np.array(ref_rgb_u8, dtype=np.float32) / 255.0))

    if len(measured_lin) < 12:
        return ColorProfile(), quads

    M_meas = np.array(measured_lin, dtype=np.float64)  # (N, 3)
    M_ref = np.array(ref_lin, dtype=np.float64)        # (N, 3)

    # Fit 3x3 matrix mapping reference linear RGB -> lens-captured linear RGB (regularized toward identity)
    lam = 0.02
    A = M_ref.T @ M_ref + lam * np.eye(3)
    B = M_ref.T @ M_meas + lam * np.eye(3)
    C_T = np.linalg.solve(A, B)
    matrix_3x3 = C_T.T  # so measured ~= ref @ matrix_3x3.T

    # Estimate neutral WB shift from the last 6 gray patches (if all 18 sampled)
    wb_shift = [1.0, 1.0, 1.0]
    contrast_gamma = 1.0
    if len(measured_lin) == 18:
        grays_meas = M_meas[12:18]
        grays_ref = M_ref[12:18]
        mid_grays = grays_meas[1:5]
        mean_rgb = np.mean(mid_grays, axis=0)
        if mean_rgb[1] > 1e-4:
            wb_shift = [round(float(mean_rgb[c] / mean_rgb[1]), 4) for c in range(3)]

        # Contrast gamma from log-luminance slope of gray ramp
        lum_m = 0.2126 * grays_meas[:, 0] + 0.7152 * grays_meas[:, 1] + 0.0722 * grays_meas[:, 2]
        lum_r = 0.2126 * grays_ref[:, 0] + 0.7152 * grays_ref[:, 1] + 0.0722 * grays_ref[:, 2]
        valid = (lum_m > 0.01) & (lum_r > 0.01)
        if np.count_nonzero(valid) >= 4:
            slope, _ = np.polyfit(np.log(lum_r[valid]), np.log(lum_m[valid]), 1)
            contrast_gamma = round(float(np.clip(slope, 0.3, 3.0)), 3)

    return (
        ColorProfile(
            matrix_3x3=[[round(float(v), 5) for v in row] for row in matrix_3x3],
            wb_shift_rgb=wb_shift,
            contrast_gamma=contrast_gamma,
        ),
        quads,
    )


def analyze_sharpness(
    gray: np.ndarray,
    corners: np.ndarray,
    effective_fov_deg: float,
) -> SharpnessProfile:
    """Estimate center, midframe, and corner acutance around detected ChArUco corners."""
    h, w = gray.shape[:2]
    cx, cy = w / 2.0, h / 2.0
    r_max = float(np.hypot(cx, cy))
    half = max(6, min(20, int(min(h, w) * 0.012)))

    g_f = gray.astype(np.float32) / 255.0
    zones: Dict[str, List[float]] = {"center": [], "mid": [], "corner": []}

    for pt in corners.reshape(-1, 2):
        x, y = int(round(pt[0])), int(round(pt[1]))
        if x - half < 1 or x + half >= w - 1 or y - half < 1 or y + half >= h - 1:
            continue
        patch = g_f[y - half : y + half + 1, x - half : x + half + 1]
        contrast = float(np.percentile(patch, 95) - np.percentile(patch, 5))
        if contrast < 0.15:
            continue
        gx = cv2.Sobel(patch, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(patch, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = np.hypot(gx, gy)
        # Contrast-normalized 95th-percentile gradient as acutance metric
        acutance = float(np.percentile(grad_mag, 95) / contrast)

        rn = float(np.hypot(x - cx, y - cy) / r_max)
        if rn < 0.30:
            zones["center"].append(acutance)
        elif rn < 0.55:
            zones["mid"].append(acutance)
        else:
            zones["corner"].append(acutance)

    def _mean(vals: List[float]) -> float:
        return round(float(np.mean(vals)), 4) if vals else 0.0

    return SharpnessProfile(
        center_acutance=_mean(zones["center"]),
        midframe_acutance=_mean(zones["mid"]),
        corner_acutance=_mean(zones["corner"]),
        effective_fov_deg=effective_fov_deg,
    )


def analyze_lens_sample(
    sample: LensSample,
    metadata: LensMetadata,
) -> Tuple[LensSample, AnalysisDiagnostics]:
    """
    Run the full Phase 1B optical analysis pipeline on a single LensSample.

    Updates and returns `sample` (with `analyzed=True`) along with `AnalysisDiagnostics`
    for visual overlay inspection.
    """
    if not sample.chart_image_path:
        raise ValueError("Sample has no chart_image_path attached.")

    rgb = load_calibration_image(sample.chart_image_path)
    green = rgb[:, :, 1]

    board, corners, ids = _detect_charuco_corners(green)
    if corners is None or ids is None:
        raise RuntimeError(
            f"Could not detect enough ChArUco corners in {Path(sample.chart_image_path).name}. "
            "Ensure the Vaporwave calibration chart is clearly visible and in focus."
        )

    distortion, fov_deg = analyze_distortion(
        rgb.shape[:2],
        board,
        corners,
        ids,
        focal_length_mm=sample.focal_length_mm,
        sensor_width_mm=metadata.sensor_width_mm,
    )
    ca, vec_r, vec_b = analyze_chromatic_aberration(rgb, corners)

    flat_rgb = load_calibration_image(sample.flat_field_image_path) if sample.flat_field_image_path else None
    vignetting = analyze_vignetting(rgb, flat_field_rgb=flat_rgb)

    H, _board_rect, strip_rect = _compute_ref_to_img_homography(board, corners, ids)
    color, patch_quads = analyze_color(rgb, H, strip_rect)
    sharpness = analyze_sharpness(green, corners, effective_fov_deg=fov_deg)

    sample.distortion = distortion
    sample.chromatic_aberration = ca
    sample.vignetting = vignetting
    sample.color = color
    sample.sharpness = sharpness
    sample.analyzed = True

    diag = AnalysisDiagnostics(
        corners_detected=len(ids),
        corners_xy=corners.reshape(-1, 2),
        ca_r_vectors=vec_r,
        ca_b_vectors=vec_b,
        patch_quads=patch_quads,
        homography_ref_to_img=H,
    )
    return sample, diag


def render_diagnostic_overlay(
    rgb: np.ndarray,
    sample: LensSample,
    diag: AnalysisDiagnostics,
    ca_vector_scale: float = 25.0,
) -> np.ndarray:
    """Render visual diagnostic overlay showing detected corners, magnified CA vectors, and color patches."""
    vis = rgb.copy()
    h, w = vis.shape[:2]
    rad = max(3, int(min(h, w) * 0.003))
    thick = max(1, int(min(h, w) * 0.0018))

    # Draw sampled color patch quads
    if diag.patch_quads:
        for quad in diag.patch_quads:
            pts = np.round(quad).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(vis, [pts], True, (0, 255, 180), thick, cv2.LINE_AA)

    # Draw ChArUco corners and magnified CA vectors
    for i, (x, y) in enumerate(diag.corners_xy):
        pt = (int(round(x)), int(round(y)))
        cv2.circle(vis, pt, rad, (0, 255, 255), -1, cv2.LINE_AA)
        if diag.ca_r_vectors is not None:
            rx, ry = diag.ca_r_vectors[i] * ca_vector_scale
            cv2.arrowedLine(vis, pt, (int(round(x + rx)), int(round(y + ry))), (255, 60, 60), thick, cv2.LINE_AA, tipLength=0.25)
        if diag.ca_b_vectors is not None:
            bx, by = diag.ca_b_vectors[i] * ca_vector_scale
            cv2.arrowedLine(vis, pt, (int(round(x + bx)), int(round(y + by))), (120, 120, 255), thick, cv2.LINE_AA, tipLength=0.25)

    # Top-left Vaporwave HUD summary
    hud_lines = [
        f"Corners: {diag.corners_detected} | RMS: {sample.distortion.reprojection_error_px:.3f}px",
        f"Distortion: k1={sample.distortion.k1:+.4f}, k2={sample.distortion.k2:+.4f}, FOV={sample.sharpness.effective_fov_deg:.1f}deg",
        f"Lateral CA: R={sample.chromatic_aberration.r_scale:.5f}, B={sample.chromatic_aberration.b_scale:.5f} (corner={sample.chromatic_aberration.max_corner_shift_px:.2f}px)",
        f"Vignette: {sample.vignetting.corner_falloff_ev:+.2f} EV | Acutance C/M/E: {sample.sharpness.center_acutance:.2f}/{sample.sharpness.midframe_acutance:.2f}/{sample.sharpness.corner_acutance:.2f}",
    ]
    font_scale = max(0.55, w / 2200.0)
    line_h = int(32 * font_scale / 0.7)
    box_h = line_h * len(hud_lines) + 20
    box_w = min(w - 20, int(w * 0.65))
    overlay = vis.copy()
    cv2.rectangle(overlay, (10, 10), (10 + box_w, 10 + box_h), (18, 6, 36), -1)
    cv2.addWeighted(overlay, 0.78, vis, 0.22, 0.0, vis)
    cv2.rectangle(vis, (10, 10), (10 + box_w, 10 + box_h), (255, 0, 255), max(1, thick))

    for idx, text in enumerate(hud_lines):
        cv2.putText(
            vis,
            text,
            (22, 10 + (idx + 1) * line_h - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (0, 255, 255),
            max(1, thick),
            cv2.LINE_AA,
        )

    return vis
