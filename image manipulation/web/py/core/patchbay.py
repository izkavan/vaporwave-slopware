"""Headless modular synth patchbay engine for Vaporwave Image Processing Suite.

Wraps all existing ``modes/*.py`` plugins automatically alongside built-in
utility, routing, feedback, and CRT monitor modules. Supports multi-resolution
evaluation (for snappy CRT previews & slider scrubbing), per-node caching,
bounded feedback loops, and ``.vppatch.json`` preset serialization.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np

import compositor
from core.pipeline import adjust_channel_tone, transform_channel


# Signal types and their Vaporwave color hex codes
SIGNAL_COLORS: Dict[str, str] = {
    "rgb": "#00ffff",        # Electric cyan — full RGB image
    "mask": "#ff00ff",       # Neon magenta — mask / luma / edge / CV
    "channel_r": "#ff3366",  # Neon red-pink — Red channel tap
    "channel_g": "#39ff14",  # Acid green — Green channel tap
    "channel_b": "#3399ff",  # Electric blue — Blue channel tap
    "aux": "#ffaa00",        # Synth amber — auxiliary / feedback / mosaic
}

# Resolution presets for CRT Monitor modules (max bounding box dimension)
CRT_RESOLUTION_PRESETS: Dict[str, Tuple[int, int]] = {
    "LO (120x90)": (120, 90),
    "MID (240x180)": (240, 180),
    "HI (480x360)": (480, 360),
}

SCRUB_MAX_DIM = 80


@dataclass(frozen=True)
class PortSpec:
    """Describes a single 3.5mm jack on a patchbay module."""

    name: str
    label: str
    direction: str  # "in" or "out"
    signal_type: str = "rgb"
    required: bool = True


@dataclass
class ModuleTypeSpec:
    """Metadata and execution hook for a module class (built-in or mode plugin)."""

    type_id: str
    name: str
    category: str  # "I/O", "Utility", "Mode"
    inputs: List[PortSpec]
    outputs: List[PortSpec]
    parameters: List[tuple]  # Same tuple format as modes/*.py PARAMETERS
    executor: Callable[..., Dict[str, np.ndarray]]
    plugin_module: Any = None


@dataclass
class PatchNode:
    """An instantiated module on the patchbay rack."""

    node_id: str
    type_id: str
    x: float = 0.0
    y: float = 0.0
    params: Dict[str, Any] = field(default_factory=dict)
    label: str = ""  # Optional custom title override


@dataclass(frozen=True)
class PatchEdge:
    """A patch cable connecting an output jack to an input jack."""

    src_node: str
    src_port: str
    dst_node: str
    dst_port: str


# ---------------------------------------------------------------------------
# Image Helpers
# ---------------------------------------------------------------------------

def ensure_bgr(img: np.ndarray) -> np.ndarray:
    """Ensure an image array is 3-channel uint8 BGR."""
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(img)


def ensure_gray(img: np.ndarray) -> np.ndarray:
    """Ensure an image array is single-channel uint8 grayscale."""
    if img.ndim == 3:
        if img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(img)


def align_image_list(imgs: List[np.ndarray]) -> List[np.ndarray]:
    """Center-crop a list of images to their shared minimum (height, width)."""
    if len(imgs) <= 1:
        return [ensure_bgr(im) for im in imgs]
    bgrs = [ensure_bgr(im) for im in imgs]
    min_h = min(im.shape[0] for im in bgrs)
    min_w = min(im.shape[1] for im in bgrs)
    aligned: List[np.ndarray] = []
    for im in bgrs:
        h, w = im.shape[:2]
        if h == min_h and w == min_w:
            aligned.append(im)
        else:
            sy = (h - min_h) // 2
            sx = (w - min_w) // 2
            aligned.append(np.ascontiguousarray(im[sy : sy + min_h, sx : sx + min_w]))
    return aligned


def resize_to_max_dim(img: np.ndarray, max_dim: Optional[int]) -> np.ndarray:
    """Downscale image so max(h, w) <= max_dim (preserving aspect ratio)."""
    if max_dim is None or max_dim <= 0:
        return img
    h, w = img.shape[:2]
    longest = max(h, w)
    if longest <= max_dim:
        return img
    scale = max_dim / float(longest)
    new_w = max(2, int(round(w * scale)))
    new_h = max(2, int(round(h * scale)))
    return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)


def blend_images(
    img_a: np.ndarray,
    img_b: np.ndarray,
    mix: float,
    mode: str = "Normal",
    mask: Optional[np.ndarray] = None,
    invert_mask: bool = False,
) -> np.ndarray:
    """Blend two BGR images with optional spatial mask and synth blend modes."""
    a, b = align_image_list([img_a, img_b])
    af = a.astype(np.float32) / 255.0
    bf = b.astype(np.float32) / 255.0

    if mode == "Add":
        blended = np.clip(af + bf, 0.0, 1.0)
    elif mode == "Screen":
        blended = 1.0 - (1.0 - af) * (1.0 - bf)
    elif mode == "Multiply":
        blended = af * bf
    elif mode == "Difference":
        blended = np.abs(af - bf)
    elif mode == "Lighten":
        blended = np.maximum(af, bf)
    elif mode == "Darken":
        blended = np.minimum(af, bf)
    elif mode == "Overlay":
        blended = np.where(af < 0.5, 2.0 * af * bf, 1.0 - 2.0 * (1.0 - af) * (1.0 - bf))
    else:  # Normal
        blended = bf

    alpha: Any = float(np.clip(mix, 0.0, 1.0))
    if mask is not None:
        m_gray = ensure_gray(mask)
        if m_gray.shape[:2] != a.shape[:2]:
            m_gray = cv2.resize(m_gray, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA)
        mf = m_gray.astype(np.float32) / 255.0
        if invert_mask:
            mf = 1.0 - mf
        alpha = (mf * alpha)[..., None]

    out = af * (1.0 - alpha) + blended * alpha
    return np.clip(out * 255.0, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Built-in Module Executors
# ---------------------------------------------------------------------------

def _exec_source(
    inputs: Dict[str, np.ndarray],
    params: Dict[str, Any],
    context: Dict[str, Any],
) -> Dict[str, np.ndarray]:
    node_id = context["node_id"]
    max_dim = context.get("max_dim")
    img = context.get("source_images", {}).get(node_id)
    if img is None:
        path = params.get("path", "")
        if path and Path(path).exists():
            loaded = cv2.imread(path)
            if loaded is not None:
                context.setdefault("source_images", {})[node_id] = loaded
                img = loaded
    if img is None:
        raise ValueError("No image loaded")
    img = ensure_bgr(img)
    return {"OUT": resize_to_max_dim(img, max_dim)}


def _exec_splitter(
    inputs: Dict[str, np.ndarray],
    params: Dict[str, Any],
    context: Dict[str, Any],
) -> Dict[str, np.ndarray]:
    src = ensure_bgr(inputs["IN"])
    b, g, r = cv2.split(src)
    colorize = bool(params.get("colorize", False))
    low_t = int(params.get("edge_low", 80))
    high_t = int(params.get("edge_high", 180))

    zeros = np.zeros_like(r)
    if colorize:
        r_out = cv2.merge([zeros, zeros, r])
        g_out = cv2.merge([zeros, g, zeros])
        b_out = cv2.merge([b, zeros, zeros])
    else:
        r_out = cv2.merge([r, r, r])
        g_out = cv2.merge([g, g, g])
        b_out = cv2.merge([b, b, b])

    luma = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)
    luma_bgr = cv2.cvtColor(luma, cv2.COLOR_GRAY2BGR)
    inv_bgr = cv2.cvtColor(255 - luma, cv2.COLOR_GRAY2BGR)
    edges = cv2.Canny(luma, low_t, max(low_t + 1, high_t))
    edges_bgr = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)

    return {
        "OUT": src,
        "R": r_out,
        "G": g_out,
        "B": b_out,
        "LUMA": luma_bgr,
        "EDGES": edges_bgr,
        "INV": inv_bgr,
    }


def _exec_crossfader(
    inputs: Dict[str, np.ndarray],
    params: Dict[str, Any],
    context: Dict[str, Any],
) -> Dict[str, np.ndarray]:
    img_a = inputs["A"]
    img_b = inputs["B"]
    mask = inputs.get("MASK")
    mix = float(params.get("mix", 50)) / 100.0
    mode = str(params.get("blend_mode", "Normal"))
    invert_mask = bool(params.get("invert_mask", False))
    return {"OUT": blend_images(img_a, img_b, mix=mix, mode=mode, mask=mask, invert_mask=invert_mask)}


def _exec_transform(
    inputs: Dict[str, np.ndarray],
    params: Dict[str, Any],
    context: Dict[str, Any],
) -> Dict[str, np.ndarray]:
    src = ensure_bgr(inputs["IN"])
    h, w = src.shape[:2]
    # Offsets are percentage-scaled (-100..100 -> -w/2..w/2) so previews match full-res
    x_pct = float(params.get("x_off", 0))
    y_pct = float(params.get("y_off", 0))
    rot = float(params.get("rot", 0))
    scale = float(params.get("scale", 100)) / 100.0
    fill = str(params.get("fill", "Black"))

    x_px = int(round((x_pct / 100.0) * (w * 0.5)))
    y_px = int(round((y_pct / 100.0) * (h * 0.5)))

    if abs(scale - 1.0) > 1e-4:
        matrix = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), rot, scale)
        matrix[0, 2] += x_px
        matrix[1, 2] += y_px
        border_map = {
            "Black": cv2.BORDER_CONSTANT,
            "Reflect": cv2.BORDER_REFLECT101,
            "Wrap": cv2.BORDER_WRAP,
        }
        out = cv2.warpAffine(src, matrix, (w, h), borderMode=border_map.get(fill, cv2.BORDER_CONSTANT))
    else:
        out = transform_channel(src, x_off=x_px, y_off=y_px, rot=rot, fill_mode=fill)

    return {"OUT": out}


def _apply_feedback_step(
    img: np.ndarray,
    x_step: float,
    y_step: float,
    rot_step: float,
    zoom_step: float,
    hue_step: int,
) -> np.ndarray:
    """Apply a single analog video-feedback drift + hue shift step."""
    h, w = img.shape[:2]
    tx = (x_step / 100.0) * (w * 0.15)
    ty = (y_step / 100.0) * (h * 0.15)
    scale = 1.0 + (zoom_step / 100.0) * 0.15
    matrix = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), rot_step, max(0.5, scale))
    matrix[0, 2] += tx
    matrix[1, 2] += ty
    warped = cv2.warpAffine(img, matrix, (w, h), borderMode=cv2.BORDER_REFLECT101)
    if hue_step != 0:
        hsv = cv2.cvtColor(warped, cv2.COLOR_BGR2HSV)
        hsv[:, :, 0] = ((hsv[:, :, 0].astype(np.int16) + hue_step) % 180).astype(np.uint8)
        warped = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return warped


def _exec_feedback(
    inputs: Dict[str, np.ndarray],
    params: Dict[str, Any],
    context: Dict[str, Any],
) -> Dict[str, np.ndarray]:
    """Execute a bounded feedback delay loop.

    If the user connects a cycle from ``SEND`` through other modules back into
    ``RETURN``, ``PatchGraph.evaluate`` handles the bounded iteration externally
    and supplies the returned signal. When ``RETURN`` is not wired, this node
    runs its built-in analog drift/zoom/hue-shift feedback trail.
    """
    src = ensure_bgr(inputs["IN"])
    iterations = max(1, min(8, int(params.get("iterations", 3))))
    decay = float(params.get("decay", 65)) / 100.0
    blend_mode = str(params.get("blend_mode", "Screen"))
    x_step = float(params.get("x_step", 6))
    y_step = float(params.get("y_step", 3))
    rot_step = float(params.get("rot_step", 2))
    zoom_step = float(params.get("zoom_step", 4))
    hue_step = int(params.get("hue_step", 15))

    acc = src.copy()
    tap = src.copy()
    for _ in range(iterations):
        tap = _apply_feedback_step(tap, x_step, y_step, rot_step, zoom_step, hue_step)
        acc = blend_images(acc, tap, mix=decay, mode=blend_mode)
    return {"OUT": acc, "SEND": src}


def _exec_tone_adjust(
    inputs: Dict[str, np.ndarray],
    params: Dict[str, Any],
    context: Dict[str, Any],
) -> Dict[str, np.ndarray]:
    src = ensure_bgr(inputs["IN"])
    out = adjust_channel_tone(
        src,
        exposure_ev=float(params.get("exposure_ev", 0.0)),
        wb_temp=float(params.get("wb_temp", 0.0)),
        wb_tint=float(params.get("wb_tint", 0.0)),
        contrast=float(params.get("contrast", 1.0)),
        saturation=float(params.get("saturation", 1.0)),
    )
    return {"OUT": ensure_bgr(out)}


def _exec_crt(
    inputs: Dict[str, np.ndarray],
    params: Dict[str, Any],
    context: Dict[str, Any],
) -> Dict[str, np.ndarray]:
    src = ensure_bgr(inputs["IN"])
    return {"THRU": src}


def _exec_master_out(
    inputs: Dict[str, np.ndarray],
    params: Dict[str, Any],
    context: Dict[str, Any],
) -> Dict[str, np.ndarray]:
    src = ensure_bgr(inputs["IN"])
    return {"OUT": src}


# ---------------------------------------------------------------------------
# Auto-Wrapping Existing modes/*.py Plugins
# ---------------------------------------------------------------------------

def _pretty_source_label(param_name: str, total_sources: int) -> str:
    if total_sources == 1:
        return "IN"
    clean = param_name.replace("img_", "").replace("_source", "").upper()
    return clean[:6] if clean else "IN"


def _make_plugin_executor(plugin: Dict[str, Any], input_ports: List[PortSpec], exposed_params: List[tuple]):
    func = plugin["func"]
    module = plugin.get("module")
    float_param_names = {p[0] for p in exposed_params if p[1] == "float_slider"}

    def _executor(
        inputs: Dict[str, np.ndarray],
        params: Dict[str, Any],
        context: Dict[str, Any],
    ) -> Dict[str, np.ndarray]:
        if module is not None and hasattr(module, "refresh_parameters"):
            # Keep dynamic lists like lens profiles up to date
            try:
                module.refresh_parameters()
            except Exception:
                pass

        raw_imgs = [inputs[port.name] for port in input_ports]
        aligned = align_image_list(raw_imgs)

        kwargs: Dict[str, Any] = {}
        for p in exposed_params:
            pname, ptype = p[0], p[1]
            if pname in params:
                val = params[pname]
            else:
                val = default_param_value(p)
            if ptype == "float_slider":
                # Existing modes (e.g. Direct RGB) expect int 0..100 from QSlider
                kwargs[pname] = int(round(float(val) * 100.0)) if isinstance(val, float) and val <= 1.0 and p[2][1] <= 1.0 else val
            elif ptype == "combo" and isinstance(val, str) and val.isdigit():
                kwargs[pname] = int(val)
            else:
                kwargs[pname] = val

        result = func(*aligned, **kwargs)
        if isinstance(result, tuple):
            # Multi-output mode (e.g. Bayer returns (bayer, demosaiced))
            primary = ensure_bgr(result[-1])
            aux = ensure_bgr(result[0])
            return {"OUT": primary, "AUX": aux}
        return {"OUT": ensure_bgr(result)}

    return _executor


def default_param_value(p: tuple) -> Any:
    """Extract the default value from a mode PARAMETERS tuple."""
    ptype = p[1]
    if ptype == "combo":
        return p[2][0] if p[2] else ""
    if ptype == "spin":
        return int(p[2][2])
    if ptype == "float_slider":
        return float(p[2][2])
    if ptype == "check":
        return bool(p[2])
    if ptype == "file":
        return str(p[2]) if len(p) > 2 else ""
    return p[2] if len(p) > 2 else None


def build_module_registry() -> Dict[str, ModuleTypeSpec]:
    """Build the complete registry of built-in synth modules + all mode plugins."""
    registry: Dict[str, ModuleTypeSpec] = {}

    builtins: List[ModuleTypeSpec] = [
        ModuleTypeSpec(
            type_id="builtin:source",
            name="Image Source",
            category="I/O",
            inputs=[],
            outputs=[PortSpec("OUT", "OUT", "out", "rgb")],
            parameters=[("path", "file", "", "Path to input image file.")],
            executor=_exec_source,
        ),
        ModuleTypeSpec(
            type_id="builtin:crt",
            name="CRT Monitor",
            category="I/O",
            inputs=[PortSpec("IN", "IN", "in", "rgb", required=True)],
            outputs=[PortSpec("THRU", "THRU", "out", "rgb")],
            parameters=[
                (
                    "resolution",
                    "combo",
                    list(CRT_RESOLUTION_PRESETS.keys()),
                    "CRT preview resolution tier (LO 120x90, MID 240x180, HI 480x360).",
                ),
                ("scanlines", "check", True, "Render retro CRT scanline overlay."),
            ],
            executor=_exec_crt,
        ),
        ModuleTypeSpec(
            type_id="builtin:master_out",
            name="Master Out",
            category="I/O",
            inputs=[PortSpec("IN", "IN", "in", "rgb", required=True)],
            outputs=[],
            parameters=[],
            executor=_exec_master_out,
        ),
        ModuleTypeSpec(
            type_id="builtin:splitter",
            name="Mult / Splitter",
            category="Utility",
            inputs=[PortSpec("IN", "IN", "in", "rgb", required=True)],
            outputs=[
                PortSpec("OUT", "OUT", "out", "rgb"),
                PortSpec("R", "R", "out", "channel_r"),
                PortSpec("G", "G", "out", "channel_g"),
                PortSpec("B", "B", "out", "channel_b"),
                PortSpec("LUMA", "LUMA", "out", "mask"),
                PortSpec("EDGES", "EDGE", "out", "mask"),
                PortSpec("INV", "INV", "out", "mask"),
            ],
            parameters=[
                ("colorize", "check", False, "Tint R/G/B outputs instead of monochrome grayscale."),
                ("edge_low", "spin", (10, 250, 80), "Canny edge detector lower threshold."),
                ("edge_high", "spin", (20, 300, 180), "Canny edge detector upper threshold."),
            ],
            executor=_exec_splitter,
        ),
        ModuleTypeSpec(
            type_id="builtin:crossfader",
            name="Crossfader / VCA",
            category="Utility",
            inputs=[
                PortSpec("A", "A", "in", "rgb", required=True),
                PortSpec("B", "B", "in", "rgb", required=True),
                PortSpec("MASK", "CV/M", "in", "mask", required=False),
            ],
            outputs=[PortSpec("OUT", "OUT", "out", "rgb")],
            parameters=[
                ("mix", "spin", (0, 100, 50), "Dry/Wet crossfade amount (0% = A, 100% = B)."),
                (
                    "blend_mode",
                    "combo",
                    ["Normal", "Screen", "Add", "Multiply", "Difference", "Lighten", "Darken", "Overlay"],
                    "Blending operator between A and B.",
                ),
                ("invert_mask", "check", False, "Invert the CV/Mask input."),
            ],
            executor=_exec_crossfader,
        ),
        ModuleTypeSpec(
            type_id="builtin:transform",
            name="Transform / Drift",
            category="Utility",
            inputs=[PortSpec("IN", "IN", "in", "rgb", required=True)],
            outputs=[PortSpec("OUT", "OUT", "out", "rgb")],
            parameters=[
                ("x_off", "spin", (-100, 100, 0), "Horizontal offset (% of half-width)."),
                ("y_off", "spin", (-100, 100, 0), "Vertical offset (% of half-height)."),
                ("rot", "spin", (-360, 360, 0), "Rotation in degrees."),
                ("scale", "spin", (25, 300, 100), "Scale percentage."),
                ("fill", "combo", ["Black", "Reflect", "Wrap"], "Border fill mode."),
            ],
            executor=_exec_transform,
        ),
        ModuleTypeSpec(
            type_id="builtin:tone_adjust",
            name="Tone / WB Adjust",
            category="Utility",
            inputs=[PortSpec("IN", "IN", "in", "rgb", required=True)],
            outputs=[PortSpec("OUT", "OUT", "out", "rgb")],
            parameters=[
                ("exposure_ev", "float_slider", (-3.0, 3.0, 0.0), "Exposure adjustment in EV stops (-3.0 to +3.0)."),
                ("wb_temp", "spin", (-100, 100, 0), "White balance temperature (-100 cool blue to +100 warm amber)."),
                ("wb_tint", "spin", (-100, 100, 0), "White balance tint (-100 green to +100 magenta)."),
                ("contrast", "float_slider", (0.2, 3.0, 1.0), "Contrast multiplier around mid-gray (0.2 to 3.0)."),
                ("saturation", "float_slider", (0.0, 3.0, 1.0), "Color saturation multiplier (0.0 grayscale to 3.0 vivid)."),
            ],
            executor=_exec_tone_adjust,
        ),
        ModuleTypeSpec(
            type_id="builtin:feedback",
            name="Feedback Delay",
            category="Utility",
            inputs=[
                PortSpec("IN", "IN", "in", "rgb", required=True),
                PortSpec("RETURN", "RET", "in", "aux", required=False),
            ],
            outputs=[
                PortSpec("OUT", "OUT", "out", "rgb"),
                PortSpec("SEND", "SEND", "out", "aux"),
            ],
            parameters=[
                ("iterations", "spin", (1, 8, 3), "Number of bounded feedback loop passes (1-8)."),
                ("decay", "spin", (5, 95, 65), "Feedback decay / blend strength per pass (%)."),
                (
                    "blend_mode",
                    "combo",
                    ["Screen", "Add", "Normal", "Difference", "Lighten"],
                    "How each feedback pass accumulates.",
                ),
                ("x_step", "spin", (-50, 50, 6), "Built-in horizontal drift per pass (when RET unplugged)."),
                ("y_step", "spin", (-50, 50, 3), "Built-in vertical drift per pass (when RET unplugged)."),
                ("rot_step", "spin", (-30, 30, 2), "Built-in rotation per pass in degrees."),
                ("zoom_step", "spin", (-30, 30, 4), "Built-in zoom step per pass."),
                ("hue_step", "spin", (0, 179, 15), "Built-in hue rotation per pass."),
            ],
            executor=_exec_feedback,
        ),
    ]

    for spec in builtins:
        registry[spec.type_id] = spec

    # Auto-wrap every plugin from modes/*.py
    plugins = compositor.load_plugins()
    for p in plugins:
        mod = p.get("module")
        stem = mod.__name__.split(".")[-1] if mod else p["name"].lower().replace(" ", "_")
        type_id = f"mode:{stem}"

        req = p["req_channels"]
        raw_params = list(p["params"])
        input_ports: List[PortSpec] = []
        exposed_params: List[tuple] = []

        if req == ["dynamic"]:
            source_params = [param for param in raw_params if param[1] == "source"]
            for param in raw_params:
                if param[1] == "source":
                    lbl = _pretty_source_label(param[0], len(source_params))
                    input_ports.append(PortSpec(param[0], lbl, "in", "rgb", required=True))
                else:
                    exposed_params.append(param)
            if not input_ports:
                input_ports.append(PortSpec("IN", "IN", "in", "rgb", required=True))
        else:
            ch_sig = {"R": "channel_r", "G": "channel_g", "B": "channel_b"}
            for ch in req:
                input_ports.append(PortSpec(ch, ch, "in", ch_sig.get(ch, "rgb"), required=True))
            exposed_params = [param for param in raw_params if param[1] != "source"]

        # Multi-output detection (e.g. Bayer returns (bayer, demosaiced))
        outputs = [PortSpec("OUT", "OUT", "out", "rgb")]
        if stem == "bayer":
            outputs.append(PortSpec("AUX", "MOSAIC", "out", "aux"))

        registry[type_id] = ModuleTypeSpec(
            type_id=type_id,
            name=p["name"],
            category="Mode",
            inputs=input_ports,
            outputs=outputs,
            parameters=exposed_params,
            executor=_make_plugin_executor(p, input_ports, exposed_params),
            plugin_module=mod,
        )

    return registry


# ---------------------------------------------------------------------------
# Patch Graph & Cached Evaluator
# ---------------------------------------------------------------------------

class PatchGraph:
    """Directed modular synth graph with caching, resolution tiers, and JSON I/O."""

    def __init__(self, registry: Optional[Dict[str, ModuleTypeSpec]] = None):
        self.registry: Dict[str, ModuleTypeSpec] = registry if registry is not None else build_module_registry()
        self.nodes: Dict[str, PatchNode] = {}
        self.edges: List[PatchEdge] = []
        # Full-res images loaded in memory per source node_id
        self.source_images: Dict[str, np.ndarray] = {}
        # Cache: (node_id, max_dim) -> (fingerprint, Dict[port_name, np.ndarray])
        self._cache: Dict[Tuple[str, Optional[int]], Tuple[str, Dict[str, np.ndarray]]] = {}
        # Status per node_id: "idle" | "ok" | "missing" | "error"
        self.node_status: Dict[str, str] = {}
        self.node_errors: Dict[str, str] = {}

    def add_node(
        self,
        type_id: str,
        x: float = 0.0,
        y: float = 0.0,
        params: Optional[Dict[str, Any]] = None,
        node_id: Optional[str] = None,
        label: str = "",
    ) -> PatchNode:
        if type_id not in self.registry:
            raise KeyError(f"Unknown module type: {type_id}")
        spec = self.registry[type_id]
        nid = node_id or f"n_{uuid.uuid4().hex[:8]}"
        merged_params = {p[0]: default_param_value(p) for p in spec.parameters}
        if params:
            merged_params.update(params)
        node = PatchNode(node_id=nid, type_id=type_id, x=x, y=y, params=merged_params, label=label)
        self.nodes[nid] = node
        self.node_status[nid] = "idle"
        return node

    def remove_node(self, node_id: str) -> None:
        self.nodes.pop(node_id, None)
        self.source_images.pop(node_id, None)
        self.node_status.pop(node_id, None)
        self.node_errors.pop(node_id, None)
        self.edges = [e for e in self.edges if e.src_node != node_id and e.dst_node != node_id]
        self._invalidate_cache()

    def set_source_image(self, node_id: str, img: np.ndarray, path: str = "") -> None:
        self.source_images[node_id] = ensure_bgr(img)
        if node_id in self.nodes and path:
            self.nodes[node_id].params["path"] = path
        self._invalidate_cache(node_id)

    def set_param(self, node_id: str, param_name: str, value: Any) -> None:
        if node_id not in self.nodes:
            return
        self.nodes[node_id].params[param_name] = value
        if param_name == "path":
            self.source_images.pop(node_id, None)
        self._invalidate_cache(node_id)

    def connect(self, src_node: str, src_port: str, dst_node: str, dst_port: str) -> PatchEdge:
        """Connect an output jack to an input jack.

        Replaces any existing cable plugged into ``(dst_node, dst_port)`` since
        each input jack holds one plug, while output jacks support fan-out.
        Rejects cycles unless the cycle closes on a ``builtin:feedback`` node's
        ``RETURN`` jack.
        """
        if src_node not in self.nodes or dst_node not in self.nodes:
            raise ValueError("Source or destination node does not exist.")
        if src_node == dst_node:
            raise ValueError("Cannot patch a module directly into itself.")

        src_spec = self.registry[self.nodes[src_node].type_id]
        dst_spec = self.registry[self.nodes[dst_node].type_id]
        if not any(p.name == src_port for p in src_spec.outputs):
            raise ValueError(f"Unknown output port {src_port} on {src_spec.name}")
        if not any(p.name == dst_port for p in dst_spec.inputs):
            raise ValueError(f"Unknown input port {dst_port} on {dst_spec.name}")

        is_feedback_return = (
            self.nodes[dst_node].type_id == "builtin:feedback" and dst_port == "RETURN"
        )
        if not is_feedback_return and self._creates_cycle(src_node, dst_node):
            raise ValueError("Direct feedback cycle detected — route loops through a Feedback Delay (SEND -> ... -> RET).")

        # Input jack accepts one cable at a time
        self.edges = [e for e in self.edges if not (e.dst_node == dst_node and e.dst_port == dst_port)]
        edge = PatchEdge(src_node, src_port, dst_node, dst_port)
        self.edges.append(edge)
        self._invalidate_cache(dst_node)
        return edge

    def disconnect(self, edge: PatchEdge) -> None:
        self.edges = [e for e in self.edges if e != edge]
        self._invalidate_cache(edge.dst_node)

    def disconnect_input(self, dst_node: str, dst_port: str) -> None:
        self.edges = [e for e in self.edges if not (e.dst_node == dst_node and e.dst_port == dst_port)]
        self._invalidate_cache(dst_node)

    def incoming_edges(self, node_id: str) -> Dict[str, PatchEdge]:
        return {e.dst_port: e for e in self.edges if e.dst_node == node_id}

    def _is_back_edge(self, edge: PatchEdge) -> bool:
        dst = self.nodes.get(edge.dst_node)
        return dst is not None and dst.type_id == "builtin:feedback" and edge.dst_port == "RETURN"

    def _creates_cycle(self, src_node: str, dst_node: str) -> bool:
        """Return True if adding src_node -> dst_node creates a non-feedback cycle."""
        visited: Set[str] = set()
        stack = [dst_node]
        while stack:
            cur = stack.pop()
            if cur == src_node:
                return True
            if cur in visited:
                continue
            visited.add(cur)
            for e in self.edges:
                if e.src_node == cur and not self._is_back_edge(e):
                    stack.append(e.dst_node)
        return False

    def _invalidate_cache(self, changed_node_id: Optional[str] = None) -> None:
        if changed_node_id is None:
            self._cache.clear()
            return
        # Invalidate changed node and all downstream dependents
        to_clear: Set[str] = {changed_node_id}
        stack = [changed_node_id]
        while stack:
            cur = stack.pop()
            for e in self.edges:
                if e.src_node == cur and e.dst_node not in to_clear:
                    to_clear.add(e.dst_node)
                    stack.append(e.dst_node)
        keys = [k for k in self._cache if k[0] in to_clear]
        for k in keys:
            del self._cache[k]

    def _params_hash(self, node: PatchNode) -> str:
        raw = json.dumps(node.params, sort_keys=True, default=str).encode("utf-8")
        return hashlib.sha1(raw).hexdigest()[:12]

    def evaluate_node(
        self,
        node_id: str,
        max_dim: Optional[int] = None,
        _override_outputs: Optional[Dict[str, Dict[str, np.ndarray]]] = None,
        _visiting: Optional[Set[str]] = None,
    ) -> Optional[Dict[str, np.ndarray]]:
        """Evaluate ``node_id`` and its upstream dependencies at ``max_dim``.

        Returns a dict mapping output port names to BGR ``np.ndarray`` images,
        or ``None`` if a required input is missing or an error occurred.
        """
        if node_id not in self.nodes:
            return None
        if _override_outputs and node_id in _override_outputs:
            return _override_outputs[node_id]

        visiting = _visiting if _visiting is not None else set()
        if node_id in visiting:
            self.node_status[node_id] = "error"
            self.node_errors[node_id] = "Cycle detected"
            return None

        node = self.nodes[node_id]
        spec = self.registry[node.type_id]
        incoming = self.incoming_edges(node_id)

        # Special bounded-loop handling for Feedback Delay when RETURN is wired
        if node.type_id == "builtin:feedback" and "RETURN" in incoming and _override_outputs is None:
            return self._evaluate_feedback_loop(node_id, max_dim=max_dim)

        visiting.add(node_id)
        try:
            resolved_inputs: Dict[str, np.ndarray] = {}
            input_fps: List[str] = []

            for port in spec.inputs:
                edge = incoming.get(port.name)
                if edge is None:
                    if port.required:
                        self.node_status[node_id] = "missing"
                        self.node_errors[node_id] = f"Missing input: {port.label}"
                        return None
                    continue

                upstream = self.evaluate_node(
                    edge.src_node,
                    max_dim=max_dim,
                    _override_outputs=_override_outputs,
                    _visiting=visiting,
                )
                if upstream is None or edge.src_port not in upstream:
                    if port.required:
                        self.node_status[node_id] = "missing"
                        self.node_errors[node_id] = f"Upstream not ready on {port.label}"
                        return None
                    continue

                img = upstream[edge.src_port]
                resolved_inputs[port.name] = img
                input_fps.append(f"{port.name}:{id(img)}:{img.shape}")

            # Build cache fingerprint (skip caching when running inside feedback override)
            if _override_outputs is None:
                src_extra = ""
                if node.type_id == "builtin:source" and node_id in self.source_images:
                    im = self.source_images[node_id]
                    src_extra = f":{id(im)}:{im.shape}"
                fp = f"{self._params_hash(node)}|{'|'.join(input_fps)}{src_extra}"
                cached = self._cache.get((node_id, max_dim))
                if cached is not None and cached[0] == fp:
                    self.node_status[node_id] = "ok"
                    self.node_errors.pop(node_id, None)
                    return cached[1]
            else:
                fp = ""

            ctx = {
                "node_id": node_id,
                "max_dim": max_dim,
                "source_images": self.source_images,
            }
            outputs = spec.executor(resolved_inputs, node.params, ctx)
            if _override_outputs is None:
                self._cache[(node_id, max_dim)] = (fp, outputs)
            self.node_status[node_id] = "ok"
            self.node_errors.pop(node_id, None)
            return outputs
        except Exception as exc:
            self.node_status[node_id] = "error"
            self.node_errors[node_id] = str(exc)
            return None
        finally:
            visiting.discard(node_id)

    def _evaluate_feedback_loop(
        self,
        fb_node_id: str,
        max_dim: Optional[int],
    ) -> Optional[Dict[str, np.ndarray]]:
        """Run a bounded N-iteration feedback loop through external patched modules."""
        node = self.nodes[fb_node_id]
        incoming = self.incoming_edges(fb_node_id)
        in_edge = incoming.get("IN")
        ret_edge = incoming.get("RETURN")
        if in_edge is None or ret_edge is None:
            self.node_status[fb_node_id] = "missing"
            self.node_errors[fb_node_id] = "Missing IN for Feedback Delay"
            return None

        in_up = self.evaluate_node(in_edge.src_node, max_dim=max_dim)
        if in_up is None or in_edge.src_port not in in_up:
            self.node_status[fb_node_id] = "missing"
            return None

        base_img = ensure_bgr(in_up[in_edge.src_port])
        iterations = max(1, min(8, int(node.params.get("iterations", 3))))
        decay = float(node.params.get("decay", 65)) / 100.0
        blend_mode = str(node.params.get("blend_mode", "Screen"))

        acc = base_img.copy()
        current_send = base_img.copy()

        for _ in range(iterations):
            override = {fb_node_id: {"SEND": current_send, "OUT": acc}}
            ret_up = self.evaluate_node(
                ret_edge.src_node,
                max_dim=max_dim,
                _override_outputs=override,
            )
            if ret_up is None or ret_edge.src_port not in ret_up:
                break
            returned = ensure_bgr(ret_up[ret_edge.src_port])
            acc = blend_images(acc, returned, mix=decay, mode=blend_mode)
            current_send = acc

        outputs = {"OUT": acc, "SEND": current_send}
        self.node_status[fb_node_id] = "ok"
        self.node_errors.pop(fb_node_id, None)
        return outputs

    def evaluate_crt(self, crt_node_id: str, scrubbing: bool = False) -> Optional[np.ndarray]:
        """Evaluate a CRT Monitor node at its configured LO/MID/HI resolution (or scrub tier)."""
        node = self.nodes.get(crt_node_id)
        if node is None or node.type_id != "builtin:crt":
            return None
        res_key = str(node.params.get("resolution", "LO (120x90)"))
        w, h = CRT_RESOLUTION_PRESETS.get(res_key, (120, 90))
        target_dim = min(SCRUB_MAX_DIM, max(w, h)) if scrubbing else max(w, h)
        out = self.evaluate_node(crt_node_id, max_dim=target_dim)
        if out is None:
            return None
        return out.get("THRU")

    def evaluate_master(self, master_node_id: Optional[str] = None, max_dim: Optional[int] = None) -> Optional[np.ndarray]:
        """Evaluate the Master Out node (full native resolution when max_dim=None)."""
        target_id = master_node_id
        if target_id is None:
            for nid, n in self.nodes.items():
                if n.type_id == "builtin:master_out":
                    target_id = nid
                    break
        if target_id is None:
            return None
        out = self.evaluate_node(target_id, max_dim=max_dim)
        return out.get("OUT") if out else None

    # ------------------------------------------------------------------
    # Serialization (.vppatch.json)
    # ------------------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        return {
            "format": "vppatch",
            "version": 1,
            "nodes": [
                {
                    "node_id": n.node_id,
                    "type_id": n.type_id,
                    "x": round(n.x, 1),
                    "y": round(n.y, 1),
                    "params": n.params,
                    "label": n.label,
                }
                for n in self.nodes.values()
            ],
            "edges": [
                {
                    "src_node": e.src_node,
                    "src_port": e.src_port,
                    "dst_node": e.dst_node,
                    "dst_port": e.dst_port,
                }
                for e in self.edges
            ],
        }

    def save_json(self, path: str | Path) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def from_dict(cls, data: Dict[str, Any], registry: Optional[Dict[str, ModuleTypeSpec]] = None) -> "PatchGraph":
        graph = cls(registry=registry)
        for nd in data.get("nodes", []):
            type_id = nd["type_id"]
            if type_id not in graph.registry:
                continue
            graph.add_node(
                type_id=type_id,
                x=float(nd.get("x", 0.0)),
                y=float(nd.get("y", 0.0)),
                params=nd.get("params", {}),
                node_id=nd["node_id"],
                label=nd.get("label", ""),
            )
        for ed in data.get("edges", []):
            try:
                graph.connect(ed["src_node"], ed["src_port"], ed["dst_node"], ed["dst_port"])
            except ValueError:
                pass
        return graph

    @classmethod
    def load_json(cls, path: str | Path, registry: Optional[Dict[str, ModuleTypeSpec]] = None) -> "PatchGraph":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data, registry=registry)


# ---------------------------------------------------------------------------
# Starter Synth Patches
# ---------------------------------------------------------------------------

def create_starter_patch(preset_name: str, registry: Optional[Dict[str, ModuleTypeSpec]] = None) -> PatchGraph:
    """Build a ready-to-explore starter modular synth patch."""
    g = PatchGraph(registry=registry)

    if preset_name == "Freq-Sep + Pixel Sort":
        src = g.add_node("builtin:source", x=-380, y=-40, label="SRC A")
        ps = g.add_node("mode:pixel__sort", x=-120, y=-130)
        th = g.add_node("mode:thermal", x=-120, y=90)
        fs = g.add_node("mode:frequency__separation", x=160, y=-40, params={
            "hf_img_choice": "R",
            "mf_img_choice": "G",
            "lf_img_choice": "B",
        })
        crt = g.add_node("builtin:crt", x=430, y=-70, params={"resolution": "LO (120x90)"})
        out = g.add_node("builtin:master_out", x=760, y=-40)

        ps_in = g.registry[ps.type_id].inputs[0].name
        th_in = g.registry[th.type_id].inputs[0].name
        g.connect(src.node_id, "OUT", ps.node_id, ps_in)
        g.connect(src.node_id, "OUT", th.node_id, th_in)
        g.connect(ps.node_id, "OUT", fs.node_id, "R")
        g.connect(src.node_id, "OUT", fs.node_id, "G")
        g.connect(th.node_id, "OUT", fs.node_id, "B")
        g.connect(fs.node_id, "OUT", crt.node_id, "IN")
        g.connect(crt.node_id, "THRU", out.node_id, "IN")
        return g

    if preset_name == "Analog Feedback Trail":
        src = g.add_node("builtin:source", x=-380, y=-20, label="SRC A")
        fb = g.add_node("builtin:feedback", x=-100, y=-20, params={
            "iterations": 4,
            "decay": 70,
            "blend_mode": "Screen",
            "x_step": 8,
            "y_step": 4,
            "rot_step": 3,
            "zoom_step": 5,
            "hue_step": 22,
        })
        crt = g.add_node("builtin:crt", x=180, y=-60, params={"resolution": "LO (120x90)"})
        out = g.add_node("builtin:master_out", x=520, y=-20)

        g.connect(src.node_id, "OUT", fb.node_id, "IN")
        g.connect(fb.node_id, "OUT", crt.node_id, "IN")
        g.connect(crt.node_id, "THRU", out.node_id, "IN")
        return g

    # Default: "Mask-Driven Crossfade"
    src = g.add_node("builtin:source", x=-420, y=-20, label="SRC A")
    split = g.add_node("builtin:splitter", x=-160, y=-130)
    th = g.add_node("mode:thermal", x=-160, y=120)
    xf = g.add_node("builtin:crossfader", x=120, y=-20, params={"mix": 100, "blend_mode": "Normal"})
    crt = g.add_node("builtin:crt", x=380, y=-60, params={"resolution": "LO (120x90)"})
    out = g.add_node("builtin:master_out", x=720, y=-20)

    th_in = g.registry[th.type_id].inputs[0].name
    g.connect(src.node_id, "OUT", split.node_id, "IN")
    g.connect(src.node_id, "OUT", th.node_id, th_in)
    g.connect(src.node_id, "OUT", xf.node_id, "A")
    g.connect(th.node_id, "OUT", xf.node_id, "B")
    g.connect(split.node_id, "EDGES", xf.node_id, "MASK")
    g.connect(xf.node_id, "OUT", crt.node_id, "IN")
    g.connect(crt.node_id, "THRU", out.node_id, "IN")
    return g
