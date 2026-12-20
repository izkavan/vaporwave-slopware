"""Versioned .vplens.json lens characterization profile schema & archive I/O."""

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

SCHEMA_VERSION = "1.0"

SENSOR_PRESETS_MM: Dict[str, Tuple[float, float]] = {
    "Full Frame (36x24mm)": (36.0, 24.0),
    "APS-C Sony/Nikon (23.5x15.6mm)": (23.5, 15.6),
    "APS-C Canon (22.3x14.9mm)": (22.3, 14.9),
    "Micro Four Thirds (17.3x13.0mm)": (17.3, 13.0),
    "1-inch (13.2x8.8mm)": (13.2, 8.8),
}


@dataclass
class LensMetadata:
    name: str
    lens_type: Literal["prime", "zoom"] = "prime"
    manufacturer: str = ""
    mount: str = ""
    min_focal_mm: float = 50.0
    max_focal_mm: float = 50.0
    min_aperture_f: float = 1.8   # widest aperture (smallest f-number)
    max_aperture_f: float = 16.0  # most stopped down (largest f-number)
    sensor_width_mm: float = 36.0
    sensor_height_mm: float = 24.0
    notes: str = ""


@dataclass
class DistortionCoeffs:
    k1: float = 0.0
    k2: float = 0.0
    k3: float = 0.0
    p1: float = 0.0
    p2: float = 0.0
    fx: float = 0.0
    fy: float = 0.0
    cx: float = 0.5  # normalized [0..1]
    cy: float = 0.5  # normalized [0..1]
    reprojection_error_px: float = 0.0


@dataclass
class ChromaticAberrationCoeffs:
    r_scale: float = 1.0
    b_scale: float = 1.0
    r_k1: float = 0.0
    b_k1: float = 0.0
    max_corner_shift_px: float = 0.0


@dataclass
class VignettingCoeffs:
    v1: float = 0.0  # r^2 term
    v2: float = 0.0  # r^4 term
    v3: float = 0.0  # r^6 term
    corner_falloff_ev: float = 0.0


@dataclass
class ColorProfile:
    matrix_3x3: List[List[float]] = field(
        default_factory=lambda: [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    wb_shift_rgb: List[float] = field(default_factory=lambda: [1.0, 1.0, 1.0])
    contrast_gamma: float = 1.0


@dataclass
class SharpnessProfile:
    center_acutance: float = 0.0
    midframe_acutance: float = 0.0
    corner_acutance: float = 0.0
    effective_fov_deg: float = 0.0


@dataclass
class LensSample:
    focal_length_mm: float
    aperture_fstop: float
    focus_tier: Literal["near", "far", "mid"] = "far"
    focus_distance_m: Optional[float] = None
    chart_image_path: str = ""
    flat_field_image_path: str = ""
    camera_body: str = ""
    analyzed: bool = False
    distortion: DistortionCoeffs = field(default_factory=DistortionCoeffs)
    chromatic_aberration: ChromaticAberrationCoeffs = field(default_factory=ChromaticAberrationCoeffs)
    vignetting: VignettingCoeffs = field(default_factory=VignettingCoeffs)
    color: ColorProfile = field(default_factory=ColorProfile)
    sharpness: SharpnessProfile = field(default_factory=SharpnessProfile)


@dataclass
class LensProfile:
    metadata: LensMetadata
    samples: List[LensSample] = field(default_factory=list)
    schema_version: str = SCHEMA_VERSION

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "LensProfile":
        meta = LensMetadata(**data["metadata"])
        samples = []
        for s in data.get("samples", []):
            samples.append(
                LensSample(
                    focal_length_mm=float(s["focal_length_mm"]),
                    aperture_fstop=float(s["aperture_fstop"]),
                    focus_tier=s.get("focus_tier", "far"),
                    focus_distance_m=s.get("focus_distance_m"),
                    chart_image_path=s.get("chart_image_path", ""),
                    flat_field_image_path=s.get("flat_field_image_path", ""),
                    camera_body=s.get("camera_body", ""),
                    analyzed=bool(s.get("analyzed", False)),
                    distortion=DistortionCoeffs(**s.get("distortion", {})),
                    chromatic_aberration=ChromaticAberrationCoeffs(**s.get("chromatic_aberration", {})),
                    vignetting=VignettingCoeffs(**s.get("vignetting", {})),
                    color=ColorProfile(**s.get("color", {})),
                    sharpness=SharpnessProfile(**s.get("sharpness", {})),
                )
            )
        return cls(
            metadata=meta,
            samples=samples,
            schema_version=data.get("schema_version", SCHEMA_VERSION),
        )

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        if not out.name.endswith(".vplens.json") and out.suffix != ".json":
            out = out.with_suffix(".vplens.json")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: str | Path) -> "LensProfile":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)


def generate_required_samples(
    metadata: LensMetadata,
    extra_focal_lengths: Optional[Sequence[float]] = None,
) -> List[LensSample]:
    """
    Build the required capture matrix for a prime or zoom lens:
      - Prime: 4 anchor points (wide_open/stopped_down x near/far)
      - Zoom: 4 anchor points at min_focal_mm, 4 at max_focal_mm, plus 4 for each optional middle focal length.
    """
    if metadata.lens_type == "prime":
        focals = [float(metadata.min_focal_mm)]
    else:
        focal_set = {float(metadata.min_focal_mm), float(metadata.max_focal_mm)}
        for mm in extra_focal_lengths or []:
            if metadata.min_focal_mm <= mm <= metadata.max_focal_mm:
                focal_set.add(float(mm))
        focals = sorted(focal_set)

    apertures = [float(metadata.min_aperture_f), float(metadata.max_aperture_f)]
    tiers: List[Literal["near", "far"]] = ["near", "far"]

    samples: List[LensSample] = []
    for mm in focals:
        for fstop in apertures:
            for tier in tiers:
                samples.append(
                    LensSample(
                        focal_length_mm=mm,
                        aperture_fstop=fstop,
                        focus_tier=tier,
                    )
                )
    return samples


def list_profiles(profiles_dir: str | Path) -> List[Path]:
    """List saved .vplens.json profile files in a directory."""
    d = Path(profiles_dir)
    if not d.exists():
        return []
    return sorted(d.glob("*.vplens.json"))
