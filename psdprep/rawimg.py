"""Camera raw and DNG files (LibRaw via rawpy).

A raw opens as a normal RGB document whose single layer is the image in
display sRGB (16-bit), so preview, crop, colour conversion and PNG/TIFF
export work unchanged. The full-precision linear image (scene-referred,
linear Rec.709 primaries, values above 1.0 kept) is kept alongside in
doc.hdr for EXR export."""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from typing import Callable, Optional

import numpy as np

from .psdfile import MODE_RGB, PSD, Layer

RAW_EXTS = (".dng", ".nef", ".nrw", ".cr2", ".cr3", ".crw", ".arw", ".srf", ".sr2", ".raf",
            ".orf", ".rw2", ".pef", ".srw", ".x3f", ".3fr", ".fff", ".iiq", ".erf", ".kdc",
            ".dcr", ".mef", ".mos", ".mrw", ".rwl", ".raw", ".gpr")

WHITE_BALANCE = {"as_shot": "As shot", "auto": "Auto", "daylight": "Daylight"}
HIGHLIGHTS = {"clip": "Clip (safe)", "blend": "Blend (soft)", "reconstruct": "Reconstruct"}
DEMOSAIC = {"fast": "Fast (bilinear)", "quality": "High quality (AHD)", "best": "Best (DHT)"}

# linear Rec.709 / sRGB primaries (D65) -> ACEScg (AP1, D60), Bradford-adapted
REC709_TO_ACESCG = np.array([[0.6130974024, 0.3395231462, 0.0473794514],
                             [0.0701937225, 0.9163538791, 0.0134523985],
                             [0.0206155929, 0.1095697729, 0.8698146342]], np.float32)

EXR_SPACES = {"acescg": ("ACEScg (linear AP1)", "ACEScg"),
              "lin709": ("Linear Rec.709 / sRGB", "lin709")}


class RawError(Exception):
    pass


def is_raw(path: str) -> bool:
    return str(path).lower().endswith(RAW_EXTS)


@dataclass
class RawSettings:
    white_balance: str = "as_shot"
    exposure: float = 0.0          # stops, applied in linear light
    highlights: str = "clip"
    demosaic: str = "quality"

    def describe(self) -> str:
        return (f"WB {WHITE_BALANCE[self.white_balance]}, exposure {self.exposure:+.1f} EV, "
                f"highlights {HIGHLIGHTS[self.highlights].split(' ')[0].lower()}, "
                f"{DEMOSAIC[self.demosaic].split(' (')[0].lower()} demosaic")


def _rawpy():
    try:
        import rawpy
        return rawpy
    except ImportError as e:
        raise RawError("Camera raw support needs rawpy (bundled in the app).") from e


def decode(path: str, st: RawSettings, log: Callable = None) -> tuple:
    """-> (linear float32 RGB (H,W,3), Rec.709 primaries, info dict)."""
    rawpy = _rawpy()
    try:
        raw = rawpy.imread(path)
    except Exception as e:
        raise RawError(f"Couldn't read {os.path.basename(path)} as a camera raw/DNG: {e}") from e
    with raw:
        HM = rawpy.HighlightMode
        hl = {"clip": HM.Clip, "blend": HM.Blend, "reconstruct": HM.ReconstructDefault}[st.highlights]
        DA = rawpy.DemosaicAlgorithm
        da = {"fast": DA.LINEAR, "quality": DA.AHD, "best": DA.DHT}[st.demosaic]
        # headroom so blended/reconstructed highlights above sensor white survive
        headroom = 1.0 if st.highlights == "clip" else 4.0
        kw = dict(demosaic_algorithm=da, output_color=rawpy.ColorSpace.sRGB, output_bps=16,
                  gamma=(1, 1), no_auto_bright=True, bright=1.0 / headroom, highlight_mode=hl,
                  use_camera_wb=st.white_balance == "as_shot",
                  use_auto_wb=st.white_balance == "auto")
        if st.white_balance == "daylight":
            dwb = [float(v) for v in raw.daylight_whitebalance]
            if all(v > 0 for v in dwb[:3]):
                kw["user_wb"] = dwb[:3] + [dwb[3] if dwb[3] > 0 else dwb[1]]
            else:
                kw["use_camera_wb"] = True
        try:
            img = raw.postprocess(**kw)
        except Exception as e:
            if st.demosaic != "quality":
                if log:
                    log(f"{DEMOSAIC[st.demosaic]} isn't available for this file, using AHD")
                kw["demosaic_algorithm"] = DA.AHD
                img = raw.postprocess(**kw)
            else:
                raise RawError(f"LibRaw couldn't process the file: {e}") from e
        info = {"size": f"{img.shape[1]} × {img.shape[0]}",
                "colors": getattr(raw, "color_desc", b"").decode("ascii", "ignore") or "?",
                "raw_type": str(getattr(raw, "raw_type", "")).split(".")[-1],
                "as_shot_wb": [round(float(v), 3) for v in raw.camera_whitebalance][:3]}
        try:
            import rawpy as _r
            info["libraw"] = ".".join(str(v) for v in _r.libraw_version)
        except Exception:
            pass
    lin = img.astype(np.float32) * (headroom / 65535.0) * (2.0 ** st.exposure)
    return lin, info


def display_from_linear(lin: np.ndarray) -> np.ndarray:
    """Linear Rec.709 -> 16-bit sRGB-encoded (clipped) for preview/PNG/TIFF."""
    from .colorspaces import srgb_encode
    out = np.empty(lin.shape, np.uint16)
    step = 512
    for y in range(0, lin.shape[0], step):           # in strips: keeps memory down
        out[y:y + step] = np.clip(np.rint(srgb_encode(lin[y:y + step]) * 65535), 0, 65535)
    return out


def to_exr_space(lin: np.ndarray, space: str) -> np.ndarray:
    if space == "acescg":
        return (lin.reshape(-1, 3) @ REC709_TO_ACESCG.T).reshape(lin.shape).astype(np.float32)
    return lin.astype(np.float32)


def load_raw(path: str, st: RawSettings, log: Callable = None, progress: Callable = None) -> PSD:
    lin, info = decode(path, st, log)
    h, w = lin.shape[:2]
    disp = display_from_linear(lin)
    doc = PSD(width=w, height=h, depth=16, mode=MODE_RGB, num_channels=3)
    from .colorspaces import icc_bytes
    doc.set_resource(1039, icc_bytes("srgb"))         # the display layer is sRGB
    name = os.path.splitext(os.path.basename(path))[0]
    doc.layers = [Layer(name=name, top=0, left=0, bottom=h, right=w,
                        channels={c: np.ascontiguousarray(disp[..., c]) for c in range(3)})]
    doc.source_kind = "raw"
    doc.hdr = lin
    doc.raw_settings = asdict(st)
    doc.raw_info = info
    return doc


# ---------------------------------------------------------------------------
# Test files (no dependencies): tiny DNGs LibRaw can read
# ---------------------------------------------------------------------------
_XYZ_TO_SRGB = np.array([[3.2404542, -1.5371385, -0.4985314],
                         [-0.9692660, 1.8760108, 0.0415560],
                         [0.0556434, -0.2040259, 1.0572252]])


def _tiff(entries: dict, image: bytes, path: str):
    """Little-endian single-IFD TIFF/DNG writer. entries: tag -> (type, values)."""
    import struct
    fmt = {1: "B", 2: "s", 3: "H", 4: "I", 5: "II", 10: "ii", 11: "f"}
    items = []
    for tag in sorted(entries):
        typ, vals = entries[tag]
        if typ == 2:
            b = vals.encode() + b"\0"
            count = len(b)
        elif typ in (5, 10):
            b = b"".join(struct.pack("<" + fmt[typ], *v) for v in vals)
            count = len(vals)
        else:
            b = struct.pack("<%d%s" % (len(vals), fmt[typ]), *vals)
            count = len(vals)
        items.append((tag, typ, count, b))
    ifd_off = 8
    ifd_len = 2 + 12 * len(items) + 4
    extra_off = ifd_off + ifd_len
    extra = bytearray()
    placed = {}
    for tag, typ, count, b in items:
        if len(b) > 4:
            if len(extra) % 2:
                extra += b"\0"
            placed[tag] = extra_off + len(extra)
            extra += b
    img_off = extra_off + len(extra) + (len(extra) % 2)
    ifd = bytearray(struct.pack("<H", len(items)))
    for tag, typ, count, b in items:
        if tag == 273:                                  # StripOffsets
            b = struct.pack("<I", img_off)
        if len(b) > 4:
            ifd += struct.pack("<HHII", tag, typ, count, placed[tag])
        else:
            ifd += struct.pack("<HHI", tag, typ, count) + b.ljust(4, b"\0")
    ifd += struct.pack("<I", 0)
    with open(path, "wb") as f:
        f.write(b"II*\0" + struct.pack("<I", ifd_off) + ifd + extra)
        if len(extra) % 2:
            f.write(b"\0")
        f.write(image)


def _rational(m):
    return [(int(round(v * 10000)), 10000) for v in np.asarray(m).ravel()]


def _common_tags(w, h, model):
    return {254: (4, [0]), 256: (4, [w]), 257: (4, [h]), 259: (3, [1]),
            271: (2, "PSDPrep"), 272: (2, model), 274: (3, [1]), 277: (3, [1]),
            278: (4, [h]), 284: (3, [1]),
            50706: (1, [1, 4, 0, 0]), 50707: (1, [1, 1, 0, 0]), 50708: (2, f"PSDPrep {model}"),
            50721: (10, _rational(_XYZ_TO_SRGB)), 50778: (3, [21]),
            50728: (5, [(1, 1), (1, 1), (1, 1)])}


def test_patches(w=64, h=48) -> np.ndarray:
    """Linear sRGB test image: left half 18% grey, right half saturated red."""
    img = np.zeros((h, w, 3), np.float32)
    img[:, : w // 2] = 0.18
    img[:, w // 2:] = (0.5, 0.05, 0.05)
    return img


def make_test_dng(path: str, w: int = 64, h: int = 48):
    """Bayer (RGGB) 16-bit DNG of test_patches(); camera space = linear sRGB."""
    img = test_patches(w, h)
    cfa = np.empty((h, w), np.float32)
    cfa[0::2, 0::2] = img[0::2, 0::2, 0]
    cfa[0::2, 1::2] = img[0::2, 1::2, 1]
    cfa[1::2, 0::2] = img[1::2, 0::2, 1]
    cfa[1::2, 1::2] = img[1::2, 1::2, 2]
    data = np.clip(np.rint(cfa * 65535), 0, 65535).astype("<u2")
    tags = _common_tags(w, h, "Bayer")
    tags.update({258: (3, [16]), 262: (3, [32803]), 273: (4, [0]), 279: (4, [data.nbytes]),
                 33421: (3, [2, 2]), 33422: (1, [0, 1, 1, 2]),
                 50714: (4, [0]), 50717: (4, [65535])})
    _tiff(tags, data.tobytes(), path)


def make_test_hdr_dng(path: str, w: int = 64, h: int = 48):
    """Floating-point linear DNG (like an HDR merge): values from 0.25 to 4.0."""
    img = np.zeros((h, w, 3), np.float32)
    img[:, : w // 2] = 0.25
    img[:, w // 2:] = 4.0
    tags = _common_tags(w, h, "HDR")
    tags.update({258: (3, [32, 32, 32]), 262: (3, [34892]), 277: (3, [3]), 273: (4, [0]),
                 279: (4, [img.nbytes]), 339: (3, [3, 3, 3]), 50717: (4, [1])})
    _tiff(tags, img.astype("<f4").tobytes(), path)
