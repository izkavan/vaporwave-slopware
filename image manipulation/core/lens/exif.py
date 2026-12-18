"""Lightweight zero-dependency EXIF metadata reader for JPEG, TIFF, and RAW (.ARW/.DNG) files."""

from dataclasses import dataclass
from pathlib import Path
import struct
from typing import Dict, Optional, Tuple

# Standard TIFF / EXIF tag IDs
TAG_MAKE = 0x010F
TAG_MODEL = 0x0110
TAG_EXIF_IFD = 0x8769
TAG_EXPOSURE_TIME = 0x829A
TAG_FNUMBER = 0x829D
TAG_ISO = 0x8827
TAG_FOCAL_LENGTH = 0x920A
TAG_LENS_MODEL = 0xA434

TYPE_SIZES = {
    1: 1,   # BYTE
    2: 1,   # ASCII
    3: 2,   # SHORT
    4: 4,   # LONG
    5: 8,   # RATIONAL (2x uint32)
    7: 1,   # UNDEFINED
    9: 4,   # SLONG
    10: 8,  # SRATIONAL (2x int32)
}


@dataclass
class ExifInfo:
    camera_make: str = ""
    camera_model: str = ""
    lens_model: str = ""
    focal_length_mm: Optional[float] = None
    aperture_fstop: Optional[float] = None
    iso: Optional[int] = None
    exposure_time_s: Optional[float] = None

    @property
    def camera_body(self) -> str:
        parts = [p.strip() for p in (self.camera_make, self.camera_model) if p.strip()]
        if len(parts) == 2 and parts[1].lower().startswith(parts[0].lower()):
            return parts[1]
        return " ".join(parts)


def _read_ifd(data: bytes, offset: int, endian: str) -> Dict[int, object]:
    tags: Dict[int, object] = {}
    if offset <= 0 or offset + 2 > len(data):
        return tags
    count = struct.unpack_from(endian + "H", data, offset)[0]
    pos = offset + 2
    for _ in range(count):
        if pos + 12 > len(data):
            break
        tag_id, dtype, n_vals = struct.unpack_from(endian + "HHI", data, pos)
        val_field = data[pos + 8 : pos + 12]
        pos += 12

        unit_size = TYPE_SIZES.get(dtype)
        if not unit_size:
            continue
        total_bytes = unit_size * n_vals
        if total_bytes <= 4:
            raw_val = val_field[:total_bytes]
        else:
            val_offset = struct.unpack_from(endian + "I", val_field, 0)[0]
            if val_offset + total_bytes > len(data):
                continue
            raw_val = data[val_offset : val_offset + total_bytes]

        if dtype == 2:  # ASCII
            tags[tag_id] = raw_val.split(b"\x00", 1)[0].decode("utf-8", errors="ignore").strip()
        elif dtype == 3 and n_vals >= 1:  # SHORT
            tags[tag_id] = struct.unpack_from(endian + "H", raw_val, 0)[0]
        elif dtype == 4 and n_vals >= 1:  # LONG
            tags[tag_id] = struct.unpack_from(endian + "I", raw_val, 0)[0]
        elif dtype == 5 and n_vals >= 1:  # RATIONAL
            num, den = struct.unpack_from(endian + "II", raw_val, 0)
            tags[tag_id] = (num / den) if den else None
        elif dtype == 10 and n_vals >= 1:  # SRATIONAL
            num, den = struct.unpack_from(endian + "ii", raw_val, 0)
            tags[tag_id] = (num / den) if den else None

    return tags


def _extract_tiff_header(file_bytes: bytes) -> Optional[Tuple[bytes, str, int]]:
    # Case 1: JPEG (FF D8) -> scan for APP1 (FF E1) with "Exif\x00\x00"
    if len(file_bytes) >= 4 and file_bytes[0:2] == b"\xff\xd8":
        pos = 2
        while pos + 4 <= len(file_bytes):
            if file_bytes[pos] != 0xFF:
                break
            marker = file_bytes[pos + 1]
            if marker in (0xDA, 0xD9):  # SOS or EOI
                break
            seg_len = struct.unpack_from(">H", file_bytes, pos + 2)[0]
            seg_start = pos + 4
            seg_end = pos + 2 + seg_len
            if marker == 0xE1 and file_bytes[seg_start : seg_start + 6] == b"Exif\x00\x00":
                tiff_data = file_bytes[seg_start + 6 : seg_end]
                return _parse_tiff_magic(tiff_data)
            pos = seg_end
        return None

    # Case 2: TIFF / ARW / DNG / NEF directly
    return _parse_tiff_magic(file_bytes)


def _parse_tiff_magic(data: bytes) -> Optional[Tuple[bytes, str, int]]:
    if len(data) < 8:
        return None
    magic = data[0:2]
    if magic == b"II":
        endian = "<"
    elif magic == b"MM":
        endian = ">"
    else:
        return None
    version = struct.unpack_from(endian + "H", data, 2)[0]
    if version != 42:
        return None
    ifd0_offset = struct.unpack_from(endian + "I", data, 4)[0]
    return data, endian, ifd0_offset


def read_exif(path: str | Path) -> ExifInfo:
    """Read key camera/lens EXIF fields from a JPEG, TIFF, or RAW (.ARW/.DNG) file."""
    p = Path(path)
    if not p.exists():
        return ExifInfo()

    # Read first 256 KB (EXIF headers sit near the start of JPEG/TIFF/ARW files)
    with p.open("rb") as f:
        head = f.read(262144)

    parsed = _extract_tiff_header(head)
    if parsed is None:
        return ExifInfo()

    tiff_data, endian, ifd0_offset = parsed
    ifd0 = _read_ifd(tiff_data, ifd0_offset, endian)
    exif_ifd_offset = ifd0.get(TAG_EXIF_IFD)
    exif_tags = _read_ifd(tiff_data, int(exif_ifd_offset), endian) if isinstance(exif_ifd_offset, int) else {}

    focal = exif_tags.get(TAG_FOCAL_LENGTH)
    fnum = exif_tags.get(TAG_FNUMBER)
    iso = exif_tags.get(TAG_ISO)
    exp = exif_tags.get(TAG_EXPOSURE_TIME)

    return ExifInfo(
        camera_make=str(ifd0.get(TAG_MAKE, "")),
        camera_model=str(ifd0.get(TAG_MODEL, "")),
        lens_model=str(exif_tags.get(TAG_LENS_MODEL, "")),
        focal_length_mm=round(float(focal), 2) if isinstance(focal, (int, float)) else None,
        aperture_fstop=round(float(fnum), 2) if isinstance(fnum, (int, float)) else None,
        iso=int(iso) if isinstance(iso, int) else None,
        exposure_time_s=float(exp) if isinstance(exp, (int, float)) else None,
    )
