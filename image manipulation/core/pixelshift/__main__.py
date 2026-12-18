"""CLI entry point for Sony 4-shot pixel-shift combination."""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from .combine import combine_4shot, save_pixelshift_image
from .loader import load_arw_set
from .non_raw import combine_non_raw_4shot

NON_RAW_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m core.pixelshift",
        description="Combine 4 Sony Pixel-Shift ARW RAW (or 4 PNG/TIFF/JPEG) frames into PNG, TIFF, or 32-bit float OpenEXR.",
    )
    parser.add_argument(
        "inputs",
        nargs=4,
        help="Paths to the 4 .ARW (or 4 PNG/TIFF/JPEG) files from a 4-shot sequence",
    )
    parser.add_argument(
        "-o",
        "--output",
        required=True,
        help="Output image path (.png, .tif/.tiff, or .exr)",
    )
    parser.add_argument(
        "--bit-depth",
        type=int,
        choices=[8, 16, 32],
        default=16,
        help="Output bit depth: 8, 16, or 32 (32-bit float linear for .exr/.tif; default: 16)",
    )
    parser.add_argument(
        "--linear",
        action="store_true",
        help="Keep linear light without sRGB gamma (always enabled for 32-bit float)",
    )
    parser.add_argument(
        "--wb",
        choices=["camera", "daylight", "auto", "manual"],
        default="camera",
        help="White balance mode (default: camera)",
    )
    parser.add_argument(
        "--wb-r",
        type=float,
        default=2.0,
        help="Manual white balance Red gain (used when --wb manual)",
    )
    parser.add_argument(
        "--wb-b",
        type=float,
        default=1.5,
        help="Manual white balance Blue gain (used when --wb manual)",
    )
    parser.add_argument(
        "--ev",
        type=float,
        default=0.0,
        help="Exposure adjustment in EV stops (default: 0.0)",
    )
    parser.add_argument(
        "--no-auto-bright",
        action="store_true",
        help="Disable automatic highlight brightness scaling",
    )
    parser.add_argument(
        "--motion",
        type=float,
        default=0.0,
        help="Motion-mask sensitivity in [0.0, 1.0] (0.0 = off, 0.5 = balanced; default: 0.0)",
    )

    args = parser.parse_args(argv)
    t0 = time.perf_counter()

    # Auto-detect non-RAW fallback mode
    exts = {Path(p).suffix.lower() for p in args.inputs}
    if exts.issubset(NON_RAW_EXTS):
        print("Detected non-RAW image set — running sub-pixel alignment & stacking fallback...")
        rgb, mask = combine_non_raw_4shot(
            args.inputs,
            motion_sensitivity=args.motion,
            exposure_ev=args.ev,
            return_mask=True,
        )
        out_path = save_pixelshift_image(rgb, args.output)
        elapsed = time.perf_counter() - t0
        masked_pct = 100.0 * float(np.mean(mask > 0.1)) if mask is not None else 0.0
        print(f"Saved {rgb.shape[1]}x{rgb.shape[0]} (non-RAW stack, masked={masked_pct:.2f}%) -> {out_path} in {elapsed:.2f}s")
        return 0

    is_linear = args.linear or args.bit_depth == 32
    manual_wb = (args.wb_r, 1.0, args.wb_b) if args.wb == "manual" else None

    print("Loading 4 RAW frames and detecting sensor shifts...")
    frame_set = load_arw_set(args.inputs)
    print(f"  Resolution : {frame_set.frames[0].shape[1]}x{frame_set.frames[0].shape[0]} ({frame_set.color_desc})")
    print(f"  Shifts     : {frame_set.shifts}")

    print(f"Combining 4-shot pixel-shift (motion_sensitivity={args.motion:.2f})...")
    rgb, mask = combine_4shot(
        frame_set,
        wb_mode=args.wb,
        manual_wb_rgb=manual_wb,
        exposure_ev=args.ev,
        auto_bright=not args.no_auto_bright,
        bit_depth=args.bit_depth,
        linear=is_linear,
        motion_sensitivity=args.motion,
        return_mask=True,
    )

    out_path = save_pixelshift_image(rgb, args.output)
    elapsed = time.perf_counter() - t0
    masked_pct = 100.0 * float((mask > 0.1).mean())
    mode_desc = f"{args.bit_depth}-bit {'float linear' if args.bit_depth == 32 else ('linear' if is_linear else 'sRGB')}"
    extra = f" | max={float(rgb.max()):.3f}" if args.bit_depth == 32 else ""
    motion_info = f" | motion_masked={masked_pct:.2f}%" if args.motion > 0 else ""
    print(f"Saved {rgb.shape[1]}x{rgb.shape[0]} ({mode_desc}{extra}{motion_info}) -> {out_path} in {elapsed:.2f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
