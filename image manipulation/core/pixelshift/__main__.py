"""CLI entry point for Sony 4-shot pixel-shift combination."""

import argparse
import sys
import time

from .combine import combine_4shot, save_pixelshift_image
from .loader import load_arw_set


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m core.pixelshift",
        description="Combine 4 Sony Pixel-Shift ARW RAW frames into PNG, TIFF, or 32-bit float OpenEXR.",
    )
    parser.add_argument(
        "inputs",
        nargs=4,
        help="Paths to the 4 Sony .ARW files from a 4-shot pixel-shift sequence",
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
        choices=["camera", "daylight", "auto"],
        default="camera",
        help="White balance mode (default: camera)",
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

    args = parser.parse_args(argv)
    is_linear = args.linear or args.bit_depth == 32

    t0 = time.perf_counter()
    print("Loading 4 RAW frames and detecting sensor shifts...")
    frame_set = load_arw_set(args.inputs)
    print(f"  Resolution : {frame_set.frames[0].shape[1]}x{frame_set.frames[0].shape[0]} ({frame_set.color_desc})")
    print(f"  Shifts     : {frame_set.shifts}")

    print("Combining 4-shot pixel-shift (zero demosaicing)...")
    rgb = combine_4shot(
        frame_set,
        wb_mode=args.wb,
        exposure_ev=args.ev,
        auto_bright=not args.no_auto_bright,
        bit_depth=args.bit_depth,
        linear=is_linear,
    )

    out_path = save_pixelshift_image(rgb, args.output)
    elapsed = time.perf_counter() - t0
    mode_desc = f"{args.bit_depth}-bit {'float linear' if args.bit_depth == 32 else ('linear' if is_linear else 'sRGB')}"
    extra = f" | max={float(rgb.max()):.3f}" if args.bit_depth == 32 else ""
    print(f"Saved {rgb.shape[1]}x{rgb.shape[0]} ({mode_desc}{extra}) -> {out_path} in {elapsed:.2f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
