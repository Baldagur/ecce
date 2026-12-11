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

WHITE_BALANCE = {"as_shot": "As shot", "auto": "Auto", "daylight": "Daylight",
                 "custom": "Custom (Kelvin / tint)"}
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
    exposure: float = 0.0          # stops, applied in linear light (not baked into doc.hdr)
    highlights: str = "clip"
    demosaic: str = "quality"
    temperature: float = 5500.0    # for white_balance == "custom"
    tint: float = 0.0

    def describe(self) -> str:
        wb = (f"{self.temperature:.0f} K / tint {self.tint:+.0f}" if self.white_balance == "custom"
              else WHITE_BALANCE[self.white_balance])
        return (f"WB {wb}, exposure {self.exposure:+.2f} EV, "
                f"highlights {HIGHLIGHTS[self.highlights].split(' ')[0].lower()}, "
                f"{DEMOSAIC[self.demosaic].split(' (')[0].lower()} demosaic")


def _rawpy():
    try:
        import rawpy
        return rawpy
    except ImportError as e:
        raise RawError("Camera raw support needs rawpy (bundled in the app).") from e


def decode(path: str, st: RawSettings, log: Callable = None, meta=None) -> tuple:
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
        M = meta.xyz_to_cam() if (meta is not None and meta.color_matrices) else None
        if M is None:
            M = _xyz_to_cam(raw)
        if st.white_balance == "custom" and M is not None:
            from .dngmeta import temp_tint_to_xy, xy_to_xyz
            neutral = M @ np.array(xy_to_xyz(*temp_tint_to_xy(st.temperature, st.tint)))
            if (neutral > 0).all():
                mul = 1.0 / neutral
                mul = mul / mul[1]
                kw["user_wb"] = [float(mul[0]), 1.0, float(mul[2]), 1.0]
                kw["use_camera_wb"] = False
            else:
                kw["use_camera_wb"] = True
        elif st.white_balance == "daylight":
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
        sizes = getattr(raw, "sizes", None)
        info["flip"] = int(getattr(sizes, "flip", 0) or 0)
        info["unrotated"] = (int(getattr(sizes, "width", 0) or 0), int(getattr(sizes, "height", 0) or 0))
        tt = _wb_to_temp_tint(M, [float(v) for v in raw.camera_whitebalance][:3])
        if tt:
            info["as_shot_temp"], info["as_shot_tint"] = tt
        try:
            import rawpy as _r
            info["libraw"] = ".".join(str(v) for v in _r.libraw_version)
        except Exception:
            pass
    lin = img.astype(np.float32) * (headroom / 65535.0)      # exposure is applied later
    return lin, info


def _xyz_to_cam(raw) -> Optional[np.ndarray]:
    """LibRaw's camera-from-XYZ matrix (3x3), or None."""
    try:
        m = np.asarray(raw.rgb_xyz_matrix, np.float64)[:3, :3]
        return m if np.abs(m).sum() > 0 and np.linalg.matrix_rank(m) == 3 else None
    except Exception:
        return None


def _wb_to_temp_tint(M, mul) -> Optional[tuple]:
    """White-balance multipliers -> (Kelvin, tint) through the camera matrix."""
    if M is None or len(mul) < 3 or min(mul[:3]) <= 0:
        return None
    from .dngmeta import xy_to_temp_tint
    neutral = 1.0 / np.asarray(mul[:3], np.float64)
    xyz = np.linalg.solve(M, neutral)
    if xyz.sum() <= 0:
        return None
    x, y = xyz[0] / xyz.sum(), xyz[1] / xyz.sum()
    t, tint = xy_to_temp_tint(x, y)
    return int(round(t)), round(float(tint), 1)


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


def rotate_rect(rect, flip: int, w0: int, h0: int):
    """(x, y, w, h) in the sensor's orientation -> after LibRaw's flip."""
    x, y, w, h = rect
    if flip == 3:                       # 180
        return w0 - x - w, h0 - y - h, w, h
    if flip == 6:                       # 90 CW
        return h0 - y - h, x, h, w
    if flip == 5:                       # 90 CCW
        return y, w0 - x - w, h, w
    return x, y, w, h


def recommended(meta, prefs: Optional[dict] = None) -> RawSettings:
    """Settings the file recommends; prefs supply highlights/demosaic."""
    prefs = prefs or {}
    st = RawSettings(highlights=prefs.get("highlights", "clip"),
                     demosaic=prefs.get("demosaic", "quality"))
    st.exposure = round(meta.recommended_exposure, 2)
    lr = meta.lightroom
    if lr.get("WhiteBalance") not in (None, "As Shot") and "Temperature" in lr:
        st.white_balance = "custom"
        st.temperature = float(lr["Temperature"])
        st.tint = float(lr.get("Tint", 0.0))
    return st


def default_crop_for(meta, info: dict, out_w: int, out_h: int) -> Optional[tuple]:
    """The file's default crop (DNG DefaultCrop, then Lightroom's crop when it
    isn't rotated), in output pixels. None if nothing to crop."""
    w0, h0 = info.get("unrotated", (0, 0))
    flip = info.get("flip", 0)
    if not w0 or not h0:
        w0, h0 = (out_h, out_w) if flip in (5, 6) else (out_w, out_h)
    rect = None
    if meta.default_crop:
        x, y, w, h = meta.default_crop
        if not (round(w) == w0 and round(h) == h0):            # LibRaw hasn't cropped already
            rect = rotate_rect((x, y, w, h), flip, w0, h0)
    base = rect or (0, 0, out_w, out_h)
    lr = meta.lightroom
    if str(lr.get("HasCrop", "")).lower() == "true" and abs(float(lr.get("CropAngle", 0) or 0)) < 0.01:
        try:
            bx, by, bw, bh = base
            l, t = float(lr["CropLeft"]), float(lr["CropTop"])
            r, b = float(lr["CropRight"]), float(lr["CropBottom"])
            rect = (bx + l * bw, by + t * bh, (r - l) * bw, (b - t) * bh)
        except (KeyError, ValueError, TypeError):
            pass
    if rect is None:
        return None
    x, y, w, h = (int(round(v)) for v in rect)
    x, y = max(0, x), max(0, y)
    w, h = min(w, out_w - x), min(h, out_h - y)
    if w < 1 or h < 1 or (x, y, w, h) == (0, 0, out_w, out_h):
        return None
    return x, y, w, h


def display_layer(doc: PSD) -> None:
    """(Re)build the display layer from doc.hdr at the current exposure."""
    ev = float(doc.raw_settings.get("exposure", 0.0))
    disp = display_from_linear(doc.hdr * np.float32(2.0 ** ev))
    L = doc.layers[0]
    L.channels = {c: np.ascontiguousarray(disp[..., c]) for c in range(3)}


def set_exposure(doc: PSD, ev: float, log=None, progress=None) -> PSD:
    doc.raw_settings["exposure"] = float(ev)
    display_layer(doc)
    return doc


def load_raw(path: str, st: Optional[RawSettings] = None, log: Callable = None,
             progress: Callable = None, prefs: Optional[dict] = None) -> PSD:
    """st None: use what the file recommends."""
    from . import dngmeta
    meta = dngmeta.read(path)
    if st is None:
        st = recommended(meta, prefs)
    lin, info = decode(path, st, log, meta)
    h, w = lin.shape[:2]
    doc = PSD(width=w, height=h, depth=16, mode=MODE_RGB, num_channels=3)
    from .colorspaces import icc_bytes
    doc.set_resource(1039, icc_bytes("srgb"))         # the display layer is sRGB
    name = os.path.splitext(os.path.basename(path))[0]
    doc.layers = [Layer(name=name, top=0, left=0, bottom=h, right=w)]
    doc.source_kind = "raw"
    doc.hdr = lin
    doc.raw_settings = asdict(st)
    info["meta"] = meta
    info["recommended"] = asdict(recommended(meta, {"highlights": st.highlights,
                                                    "demosaic": st.demosaic}))
    info["default_crop"] = default_crop_for(meta, info, w, h)
    doc.raw_info = info
    display_layer(doc)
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
    fmt = {1: "B", 2: "s", 3: "H", 4: "I", 5: "II", 7: "B", 10: "ii", 11: "f"}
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


def make_test_dng(path: str, w: int = 64, h: int = 48, baseline_ev: float = None,
                  default_crop: tuple = None, orientation: int = 1, xmp: str = None,
                  as_shot_neutral: tuple = None, opcodes3: bytes = None):
    """Bayer (RGGB) 16-bit DNG of test_patches(); camera space = linear sRGB.
    Optional DNG metadata: BaselineExposure, DefaultCrop (x, y, w, h),
    Orientation, XMP packet, AsShotNeutral, OpcodeList3."""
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
    if baseline_ev is not None:
        tags[50730] = (10, [(int(round(baseline_ev * 1000)), 1000)])
    if default_crop:
        x, y, cw, ch = default_crop
        tags[50719] = (4, [int(x), int(y)])
        tags[50720] = (4, [int(cw), int(ch)])
    if orientation != 1:
        tags[274] = (3, [orientation])
    if xmp:
        tags[700] = (1, list(xmp.encode()))
    if as_shot_neutral:
        tags[50728] = (5, [(int(round(v * 10000)), 10000) for v in as_shot_neutral])
    if opcodes3:
        tags[51022] = (7, list(opcodes3))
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
