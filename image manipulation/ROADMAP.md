# Vaporwave Image Generator — Feature Roadmap & Checklist

This document tracks the phased design and implementation of three major additions to the Vaporwave Image Processing Suite:

1. **Lens Characterization, Archiving & Emulation System**
2. **Sony Multi-Image Pixel-Shift Combiner**
3. **Local-First Web Application (Desktop & Mobile Control)**

> **Current Baseline:** PyQt6 desktop UI ([vapor_ui.py](vapor_ui.py)) + dynamic plugin loader ([compositor.py](compositor.py)) + 20+ OpenCV/NumPy processing plugins in `modes/`.

---

## Cross-Cutting Foundation (Phase 0 — Complete)

Before adding large subsystems, light decoupling ensures all new features work across **PyQt6 Desktop**, **CLI**, and the future **Web App** without duplicating logic.

- [x] Create a `core/` package to hold headless processing engines (separate from PyQt6 widgets):
  - `core/lens/` — calibration target generator, analyzer, profile I/O, applicator, Blender exporter
  - `core/pixelshift/` — RAW loader, Bayer/shift alignment, combiner, motion masking, exporter
  - `core/pipeline.py` — headless runner for `modes/` plugins + channel transforms
- [x] Add a `requirements.txt` to track dependencies (`numpy`, `opencv-python-headless`, `PyQt6`, `rawpy`).
- [x] Update `vapor_ui.py` to support **multi-tool navigation** (top-level tabs: *COMPOSITOR*, *PIXEL-SHIFT*, *LENS LAB*) so new workflows don't clutter the 3-channel RGB UI.

---

## Initiative 1: Lens Characterization, Archiving & Emulation System

Detect, archive, visualize, recreate, exaggerate, and export optical characteristics of both **prime** and **zoom** lenses.

### Phase 1A — Calibration Target & Profile Schema *(Complete)*
- [x] **Calibration Target Generator** (`core/lens/target_gen.py`):
  - [x] Generate printable/displayable high-res calibration charts (PNG + SVG, presets for 4K/1080p monitors & A4/US Letter 300 DPI):
    - 13×8 ChArUco board (84 sub-pixel corners, `DICT_4X4_250`) for geometric distortion & camera intrinsics.
    - 4 outer corner 36-spoke Siemens stars for lateral chromatic aberration (CA) & center-to-corner sharpness falloff.
    - Standardized 18-patch sRGB color & neutral gray strip for color cast & contrast profiling.
  - [x] In-app "Shooting Guide" explaining flat-field (vignette) and chart capture distance/lighting.
- [x] **Lens Profile Archive Format** (`.vplens.json`, `core/lens/profile.py`):
  - [x] Versioned JSON schema storing lens metadata, prime (4 anchor points) / zoom (8 anchor points + arbitrary intermediate focal lengths) sample matrices, and measured optical coefficients.
  - [x] Zero-dependency EXIF metadata auto-reader (`core/lens/exif.py`) supporting JPEG, TIFF, and RAW (`.ARW`/`.DNG`), verified on Sony `ILCE-7RM3A` `.ARW`.
  - [x] Initial **LENS LAB** tab (`ui_lens.py`) wired into `vapor_ui.py` for generating/exporting targets, building capture matrices, attaching shots with EXIF auto-fill, and saving/loading `.vplens.json` profiles.

### Phase 1B — Optical Characteristic Detection Engine *(Complete)*
- [x] **Geometric Distortion** (`k1, k2, k3, p1, p2` Brown-Conrady model + focal/principal point) in `core/lens/analyzer.py`:
  - [x] Detect & sub-pixel refine ChArUco corners via OpenCV (`cv2.aruco.CharucoDetector` + `cornerSubPix`).
  - [x] Solve radial (barrel / pincushion / mustache) and tangential distortion per sample point + effective FOV.
- [x] **Lateral Chromatic Aberration (CA)**:
  - [x] Measure sub-pixel corner offsets independently across R, G, and B channels.
  - [x] Fit per-channel radial scaling & `k1` deltas relative to Green + corner shift in pixels.
- [x] **Vignetting (Light Falloff)**:
  - [x] Fit radial luminance falloff curve ($1 + v_1 r^2 + v_2 r^4 + v_3 r^6$) from dedicated flat-field shots or chart white-background fallback.
- [x] **Color Cast & Contrast**:
  - [x] Project the 18 reference color/gray patches via ChArUco homography and fit a regularized 3×3 color character matrix, neutral WB shift, and gray-ramp contrast gamma.
- [x] **Sharpness / Edge Falloff & Visual Diagnostics**:
  - [x] Measure center, midframe, and edge/corner contrast-normalized acutance + effective FOV (for near vs. far focus-breathing tracking).
  - [x] Render visual diagnostic overlay (detected corners, 25× magnified R/B CA vectors, sampled color patch boxes, and Vaporwave HUD) wired into **LENS LAB** (`ANALYZE ROW` / `ANALYZE ALL`).

### Phase 1C — Interpolation, Emulation & Exaggeration *(Complete)*
- [x] **Parameter Interpolation Engine** (`core/lens/apply.py`):
  - [x] Smoothly interpolate optical parameters in log-focal / log-aperture / focus space for any arbitrary `(focal_length, aperture, focus_blend)` between archived anchor points.
- [x] **Lens Applicator Engine** (`core/lens/apply.py`):
  - [x] **Undistort / Correct mode:** Remove a lens's distortion, lateral CA, vignetting, and color cast from a photo.
  - [x] **Recreate / Emulate mode:** Apply an archived lens's optical fingerprint onto *any* target image in a single distortion+CA remap pass.
  - [x] **Creative Exaggeration controls:** Independent multipliers (`0%`–`300%` for distortion, CA, vignetting; `0%`–`200%` for color cast & corner softness).
- [x] **Vaporwave UI Integration** (`ui_lens.py`):
  - [x] *Lens Lab* tab supports guided image-set ingestion, analysis with visual diagnostic overlays, live lens emulation/correction with exaggeration sliders, PNG export, and `.vplens.json` library I/O.

### Phase 1D — External Export (Blender & Beyond) *(Complete)*
- [x] **Blender Exporter** (`core/lens/export_blender.py`):
  - [x] Export standalone Blender 3.x / 4.x Python scripts (`.py`) creating a matching physical Camera (focal length, sensor width, f-stop, Brown-Conrady `k1/k2/k3/p1/p2` custom properties) and a reusable Compositor Node Group (`Lens Distortion`, `Dispersion`, radial `Vignette`, and `Color Balance`).
  - [x] Export flat CSV parameter tables (`export_profile_csv`) for external tools & spreadsheets.
- [x] **Standalone Compositor Mode (`modes/lens__emulation.py`) & UI Layout Polish**:
  - [x] Added `Lens Emulation` mode in the **COMPOSITOR** tab that dynamically loads saved `.vplens.json` profiles from `lens_profiles/` (with starter `demo_vintage_35mm.vplens.json`).
  - [x] Replaced fixed-width sidebars with draggable `QSplitter`s, disabled horizontal scrollbars on control panels, and split **LENS LAB** controls into 3 clean sub-tabs (`TARGET` | `PROFILE` | `EMULATE`).

### Phase 1E — Artistic Lens Isolation & Creative Optics *(Complete)*
- [x] **Isolate / Solo & Difference Map**:
  - [x] One-click solo selector (`all`, `distortion`, `ca`, `vignette`, `color`, `softness`, `halation`, `swirl`) in both **LENS LAB** and **Lens Emulation** compositor mode.
  - [x] **Optical Difference / Ghost View** (`|emulated - original| × gain`) with adjustable gain (`1.0x`–`12.0x`) to extract pure lens residual artifacts as glitch art.
- [x] **Bipolar Sliders (`-300%` to `+300%`)**:
  - [x] Upgraded **LENS LAB** and **Lens Emulation** sliders to support negative inversion (barrel ↔ pincushion, flipped R/B CA, glowing anti-vignette).
- [x] **Franken-Lens Blending** (`blend_lens_samples` in `core/lens/apply.py`):
  - [x] Load two `.vplens.json` profiles (`profile` + `profile_b`) and morph smoothly (`0%`–`100%`) or cherry-pick subsystems; added contrasting `demo_tele_85mm_swirl.vplens.json` starter profile.
- [x] **Vintage Halation / Veiling Glare & Petzval Swirl**:
  - [x] Warm red-orange uncoated-glass highlight halation bloom + veiling glare (`0%`–`200%`) and radial-squared Petzval/Helios outer-frame bokeh swirl (`-200%`–`+200%`).

---

## Initiative 2: Sony Multi-Image Pixel-Shift Combiner

Cross-platform (Linux/macOS/Windows) reconstruction of Sony Pixel-Shift Multi-Shooting image sets into clean, high-bit-depth PNG/TIFF exports—no Windows-only Sony Imaging Edge required.

### Phase 2A — Core 4-Shot RAW Pixel-Shift Engine *(Complete)*
- [x] Add `rawpy` (LibRaw Python bindings) to the virtual environment for reading Sony `.ARW` raw Bayer sensor data.
- [x] **Input & Sequence Detection** (`core/pixelshift/loader.py`):
  - [x] Load 4 `.ARW` files (extract raw Bayer CFA mosaic, black levels, white balance multipliers, color matrix, and Bayer pattern e.g. RGGB).
  - [x] Auto-detect and verify the 1-pixel sensor shift order across the 4 frames using phase-invariant 2×2 box-filter MAE (verified on `_DSC8156.ARW`–`_DSC8159.ARW`: `[(0, 0), (-1, 0), (-1, 1), (0, 1)]`).
- [x] **True-Color 4-Shot Reconstruction** (`core/pixelshift/combine.py`):
  - [x] Combine the 4 shifted Bayer frames so every pixel site receives direct, un-interpolated R, G1, G2, and B measurements (eliminating Bayer demosaicing artifacts, color moiré, and false color).
  - [x] Apply black-level subtraction, camera/daylight/auto white balance, camera-to-sRGB color matrix, exposure/auto-brightness, sRGB gamma, and orientation flip.
- [x] **Export Pipeline & Basic UI**:
  - [x] Export as **32-bit float linear OpenEXR (`.exr`)**, **32-bit float linear TIFF**, **16-bit linear/sRGB TIFF**, **16-bit PNG**, or **8-bit PNG**.
  - [x] CLI runner (`python -m core.pixelshift ...`) verified end-to-end (~4.7s for 18MP 16-bit PNG, plus 32-bit float linear EXR/TIFF).
  - [x] Basic `PIXEL-SHIFT` tab in `vapor_ui.py` (`ui_pixelshift.py`) with 4-file picker, background worker thread, WB/EV/output-mode controls, pan/zoom preview, and EXR/TIFF/PNG export.

### Phase 2B — Motion Compensation & Quality Controls *(Complete)*
- [x] **Motion / Artifact Masking** (`core/pixelshift/motion.py`):
  - [x] Detect inter-frame movement by combining direct `|G1 - G2|` green-channel disparity and 4-frame 2×2 luminance spread with shot-noise normalization and morphological feathering.
  - [x] Blend in single-frame linear Camera-RGB demosaiced pixels in motion-masked areas (zero color/exposure seams; works identically for 8-bit, 16-bit, and 32-bit float linear EXR/TIFF).
- [x] **Manual & Auto Controls**:
  - [x] Exposure EV trim, White Balance (`camera`, `daylight`, `auto`, and `manual` R/B gains), Motion Mask sensitivity slider (`0%`–`100%`), and neon magenta **Show Motion Mask Overlay** preview toggle.
  - [x] Fallback support for non-RAW 4-image sets (`core/pixelshift/non_raw.py` — PNG/TIFF/JPEG) using sub-pixel phase correlation alignment and motion-rejected stacking.

### Phase 2C — UI Integration & 16-Shot Support *(Stretch)*
- [ ] Add **Pixel-Shift** tab to `vapor_ui.py` with 4-slot file picker (or multi-select drag-and-drop), 1:1 loupe zoom preview (comparing single-frame demosaic vs. pixel-shift result), motion-mask overlay preview, and PNG/TIFF export button.
- [ ] **16-Shot Super-Resolution (2×2 Mega-Image)** *(Phase 2C stretch)*:
  - [ ] Combine 16 `.ARW` frames (4 full-pixel shifts × 4 half-pixel shifts) into a 4× pixel-count mega-image (e.g., 61MP → 240MP) with memory-efficient tiled processing.

---

## Initiative 3: Static Client-Side Web App (WASM / WebGL / Pyodide)

Run the Vaporwave Image Generator from any web browser (desktop or phone) as a **pure static website** with **zero server-side processing**—all computation executes locally on the user's device via WebAssembly (WASM) and WebGL/WebGPU.

> **Chosen Direction:** Static Client-Side Web App (Option B).
> - **Pyodide (Python-in-WASM)** actually *does* allow running real Python + NumPy + OpenCV directly inside a web browser on both desktop and phones, reusing `modes/*.py` with minimal changes!
> - **WebGL / WebGPU shaders** can accelerate real-time preview sliders and distortion/CA effects on mobile GPUs.
> - **Mobile RAM guardrail:** Heavy 4× RAW pixel-shift sets can exceed mobile browser tab memory limits, so the web app will stream/tile where possible and warn cleanly on oversized RAW inputs.

### Phase 3A — Static Web Shell & Mobile-First Vaporwave UI *(Complete)*
- [x] Created `web/` pure static app (`index.html`, `styles.css`, `app.js`, `serve.py`) — zero build step, hostable on GitHub Pages / Netlify / any static host, matching the Vaporwave palette (`#1a0b2e`, `#00ffff`, `#ff00ff`).
- [x] Responsive layout: 3-column desktop view + mobile bottom navigation bar (*MODES*, *INPUTS*, *CANVAS*, *PARAMS*) with Pointer-Event pinch-to-zoom/pan canvas and direct phone photo-library upload.
- [x] Progressive Web App (PWA) support: `manifest.webmanifest`, `icon.svg`, and offline-caching `sw.js` service worker.

### Phase 3B — Client-Side WASM / Pyodide Processing Engine (Web Worker) *(Complete)*
- [x] Dedicated **Pyodide Web Worker** (`web/worker.js`) loading Python + NumPy + OpenCV-Python in WebAssembly so the browser UI stays responsive.
- [x] Single-source-of-truth asset sync (`web/sync_assets.py` → `web/py/` + `manifest.json`) loading all 24 existing `modes/*.py` plugins and `lens_profiles/*.vplens.json` directly into the browser worker.
- [x] Fast downscaled preview mode (`960px` / `1440px` / `Full`) for snappy mobile slider scrubbing, plus 100% native full-resolution local PNG export.

### Phase 3C — WebGL2 Acceleration & Browser RAW/Lens Support *(Complete)*
- [x] Real-time 60fps **WebGL2 Fragment Shader** (`web/webgl_lens.js`) implementing Brown-Conrady distortion, bipolar lateral CA, radial vignetting, 3×3 color cast/gamma, vintage halation bloom, Petzval swirl, Isolate/Solo, Optical Diff/Ghost view, and Franken-Lens A/B morphing directly on the phone/desktop GPU (works immediately with zero wait for Pyodide!).
- [x] Browser 4-shot sub-pixel alignment & motion-masked stacking (`web/pixelshift_browser.js` + OpenCV WASM worker) with automatic mobile RAM and Sony `.ARW` RAW guardrails.

---

## Suggested Execution Order

1. **Phase 0 (Light Foundation):** Set up `core/` structure and `requirements.txt` (quick, keeps codebase clean).
2. **Initiative 2 — Phase 2A (Sony 4-Shot Pixel-Shift):** Most self-contained end-to-end win; immediately useful on Linux if you have sample `.ARW` sets to test with.
3. **Initiative 1 — Phases 1A & 1B (Calibration Chart + Distortion/CA Detection):** Generate the target so you can start capturing real lens test shots while we build the analyzer & Blender exporter.
4. **Initiative 3 — Phases 3A & 3B (Local Companion Web App):** Expose everything (Compositor + Pixel-Shift + Lens Lab) to your phone and desktop browser over LAN, then optionally add Phase 3C (pure browser WASM).
