"""What a DNG (or TIFF-based raw: NEF, ARW, CR2, ORF, PEF…) recommends:
baseline exposure, default crop, as-shot white balance, camera/lens EXIF,
Lightroom develop settings stored in its XMP, and the DNG opcode lists
(lens corrections). Pure Python; never fails on odd files, only returns less."""
from __future__ import annotations

import math
import re
import struct
from dataclasses import dataclass, field
from typing import Optional

TYPES = {1: ("B", 1), 2: ("s", 1), 3: ("H", 2), 4: ("I", 4), 5: ("II", 8), 6: ("b", 1),
         7: ("s", 1), 8: ("h", 2), 9: ("i", 4), 10: ("ii", 8), 11: ("f", 4), 12: ("d", 8),
         13: ("I", 4), 16: ("Q", 8)}

OPCODES = {1: "WarpRectilinear (lens distortion)", 2: "WarpFisheye", 3: "FixVignetteRadial",
           4: "FixBadPixelsConstant", 5: "FixBadPixelsList", 6: "TrimBounds", 7: "MapTable",
           8: "MapPolynomial", 9: "GainMap (lens shading)", 10: "DeltaPerRow", 11: "DeltaPerColumn",
           12: "ScalePerRow", 13: "ScalePerColumn", 14: "WarpRectilinear2"}


class _TiffReader:
    def __init__(self, data: bytes):
        self.d = data
        if data[:2] == b"II":
            self.e = "<"
        elif data[:2] == b"MM":
            self.e = ">"
        else:
            raise ValueError("not a TIFF-based file")
        magic = struct.unpack(self.e + "H", data[2:4])[0]
        if magic not in (42, 0x4F52, 0x5352, 0x55):      # TIFF, ORF variants, RW2
            raise ValueError("not a TIFF-based file")
        self.first = struct.unpack(self.e + "I", data[4:8])[0]

    def ifd(self, off: int) -> tuple:
        """-> ({tag: value}, next_offset). Values decoded; arrays as tuples."""
        d, e = self.d, self.e
        if off <= 0 or off + 2 > len(d):
            return {}, 0
        n = struct.unpack(e + "H", d[off:off + 2])[0]
        tags = {}
        for i in range(min(n, 4096)):
            p = off + 2 + 12 * i
            if p + 12 > len(d):
                break
            tag, typ, count = struct.unpack(e + "HHI", d[p:p + 8])
            if typ not in TYPES:
                continue
            fmt, size = TYPES[typ]
            total = size * count
            if total <= 4:
                raw = d[p + 8:p + 8 + total]
            else:
                vo = struct.unpack(e + "I", d[p + 8:p + 12])[0]
                if vo + total > len(d) or total > 64 << 20:
                    continue
                raw = d[vo:vo + total]
            try:
                if typ in (2,):
                    val = raw.split(b"\0")[0].decode("latin-1", "replace").strip()
                elif typ in (7, 1) and tag in (700, 50740, 51008, 51009, 51022, 37500):
                    val = raw                                 # blobs (XMP, opcodes…)
                elif typ in (5, 10):
                    nums = struct.unpack(e + fmt[0] * (2 * count), raw)
                    val = tuple(nums[j] / nums[j + 1] if nums[j + 1] else 0.0
                                for j in range(0, len(nums), 2))
                else:
                    val = struct.unpack(e + fmt * count, raw)
            except struct.error:
                continue
            tags[tag] = val
        nxt_p = off + 2 + 12 * n
        nxt = struct.unpack(e + "I", d[nxt_p:nxt_p + 4])[0] if nxt_p + 4 <= len(d) else 0
        return tags, nxt


@dataclass
class DngMeta:
    is_dng: bool = False
    make: str = ""
    model: str = ""
    baseline_exposure: float = 0.0
    baseline_exposure_offset: float = 0.0
    as_shot_neutral: Optional[tuple] = None
    as_shot_white_xy: Optional[tuple] = None
    default_crop: Optional[tuple] = None          # (x, y, w, h) in active-area pixels
    default_user_crop: Optional[tuple] = None     # normalized (top, left, bottom, right)
    orientation: int = 1
    exif: dict = field(default_factory=dict)      # ISO, shutter, aperture, focal, lens
    lightroom: dict = field(default_factory=dict) # crs: develop settings from XMP
    opcodes: list = field(default_factory=list)   # names found in the opcode lists
    baseline_noise: Optional[float] = None
    baseline_sharpness: Optional[float] = None
    profile_name: str = ""
    noise_reduction_applied: Optional[float] = None
    color_matrices: list = field(default_factory=list)   # [(illuminant, 3x3 XYZ->camera)]

    def xyz_to_cam(self):
        """ColorMatrix for daylight (D65, else D50/D55, else the first one)."""
        if not self.color_matrices:
            return None
        import numpy as np
        pref = {21: 0, 23: 1, 20: 2, 22: 3}
        ill, m = sorted(self.color_matrices, key=lambda t: pref.get(t[0], 9))[0]
        return np.array(m, dtype=float).reshape(3, 3)

    @property
    def recommended_exposure(self) -> float:
        """Exposure the file asks for: DNG BaselineExposure + offset, plus a
        Lightroom Exposure adjustment if the DNG carries one."""
        ev = self.baseline_exposure + self.baseline_exposure_offset
        if "Exposure2012" in self.lightroom:
            ev += self.lightroom["Exposure2012"]
        return ev


def _xmp_settings(xmp: bytes) -> dict:
    """Lightroom/ACR develop settings (crs:...) as attributes or elements."""
    try:
        text = xmp.decode("utf-8", "ignore")
    except Exception:
        return {}
    out = {}
    for key in ("Exposure2012", "Temperature", "Tint", "WhiteBalance", "Highlights2012",
                "Shadows2012", "Contrast2012", "HasCrop", "CropTop", "CropLeft", "CropBottom",
                "CropRight", "CropAngle", "LensProfileEnable", "AutoLateralCA", "ProcessVersion"):
        m = (re.search(rf'crs:{key}\s*=\s*"([^"]*)"', text)
             or re.search(rf"<crs:{key}>([^<]*)</crs:{key}>", text))
        if not m:
            continue
        v = m.group(1).strip()
        try:
            out[key] = float(v.replace("+", "")) if key not in ("WhiteBalance", "HasCrop",
                                                                 "ProcessVersion") else v
        except ValueError:
            out[key] = v
    return out


def _opcode_names(blob: bytes) -> list:
    """Opcode lists are big-endian regardless of the file's byte order."""
    names = []
    try:
        n = struct.unpack(">I", blob[:4])[0]
        p = 4
        for _ in range(min(n, 256)):
            oid, _ver, _flags, size = struct.unpack(">IIII", blob[p:p + 16])
            names.append(OPCODES.get(oid, f"opcode {oid}"))
            p += 16 + size
    except struct.error:
        pass
    return names


def read(path: str) -> DngMeta:
    meta = DngMeta()
    try:
        with open(path, "rb") as f:
            data = f.read(256 << 20)                 # metadata is near the start
        r = _TiffReader(data)
    except (OSError, ValueError, struct.error):
        return meta

    ifds = []
    seen = set()
    queue = [r.first]
    while queue and len(ifds) < 32:
        off = queue.pop(0)
        if off in seen or off <= 0:
            continue
        seen.add(off)
        tags, nxt = r.ifd(off)
        if not tags:
            continue
        ifds.append(tags)
        for sub in tags.get(330, ()):                # SubIFDs (raw image lives here)
            queue.append(int(sub))
        if nxt and len(ifds) == 1:
            queue.append(nxt)
    if not ifds:
        return meta
    ifd0 = ifds[0]
    # the raw image IFD: NewSubfileType 0 with CFA/LinearRaw data (else IFD0)
    raw_ifd = next((t for t in ifds if t.get(254, (0,))[0] == 0 and t.get(262, (0,))[0]
                    in (32803, 34892)), ifd0)

    def get(tag, default=None):
        for t in (raw_ifd, ifd0):
            if tag in t:
                return t[tag]
        return default

    meta.is_dng = 50706 in ifd0
    meta.make = str(ifd0.get(271, "") or "")
    meta.model = str(ifd0.get(272, "") or ifd0.get(50708, "") or "")
    be = get(50730)
    if be:
        meta.baseline_exposure = float(be[0])
    beo = get(51109)
    if beo:
        meta.baseline_exposure_offset = float(beo[0])
    asn = get(50728)
    if asn and len(asn) >= 3:
        meta.as_shot_neutral = tuple(float(v) for v in asn[:3])
    axy = get(50729)
    if axy and len(axy) >= 2:
        meta.as_shot_white_xy = (float(axy[0]), float(axy[1]))
    co, cs = get(50719), get(50720)
    if co and cs and len(co) >= 2 and len(cs) >= 2:
        meta.default_crop = (float(co[0]), float(co[1]), float(cs[0]), float(cs[1]))
    uc = get(51125)
    if uc and len(uc) >= 4:
        meta.default_user_crop = tuple(float(v) for v in uc[:4])
    meta.orientation = int(ifd0.get(274, (1,))[0])
    for tag, attr in ((50731, "baseline_noise"), (50732, "baseline_sharpness"),
                      (50935, "noise_reduction_applied")):
        v = get(tag)
        if v:
            setattr(meta, attr, float(v[0]))
    meta.profile_name = str(get(50936, "") or "")
    for mtag, itag in ((50721, 50778), (50722, 50779), (52529, 52531)):
        m = get(mtag)
        if m and len(m) >= 9:
            ill = get(itag)
            meta.color_matrices.append((int(ill[0]) if ill else 0, tuple(float(v) for v in m[:9])))

    # EXIF sub-IFD
    exif_off = ifd0.get(34665)
    if exif_off:
        ex, _ = r.ifd(int(exif_off[0]))
        if 34855 in ex:
            meta.exif["ISO"] = int(ex[34855][0])
        if 33434 in ex and ex[33434][0]:
            t = ex[33434][0]
            meta.exif["Shutter"] = f"1/{round(1 / t)} s" if t < 1 else f"{t:g} s"
        if 33437 in ex:
            meta.exif["Aperture"] = f"f/{ex[33437][0]:.1f}"
        if 37386 in ex:
            meta.exif["Focal length"] = f"{ex[37386][0]:g} mm"
        if 42036 in ex:
            meta.exif["Lens"] = str(ex[42036])
    if "Lens" not in meta.exif and get(50827):
        meta.exif["Lens"] = str(get(50827))

    xmp = ifd0.get(700)
    if isinstance(xmp, (bytes, bytearray)):
        meta.lightroom = _xmp_settings(bytes(xmp))
    for tag in (51008, 51009, 51022):
        blob = get(tag)
        if isinstance(blob, (bytes, bytearray)):
            meta.opcodes += _opcode_names(bytes(blob))
    return meta


# ---------------------------------------------------------------------------
# White balance: Kelvin / tint  <->  xy  (DNG SDK method, Robertson isotherms)
# ---------------------------------------------------------------------------
_ROBERTSON = [  # (r = 1e6/T, u, v, slope t)
    (0, 0.18006, 0.26352, -0.24341), (10, 0.18066, 0.26589, -0.25479),
    (20, 0.18133, 0.26846, -0.26876), (30, 0.18208, 0.27119, -0.28539),
    (40, 0.18293, 0.27407, -0.30470), (50, 0.18388, 0.27709, -0.32675),
    (60, 0.18494, 0.28021, -0.35156), (70, 0.18611, 0.28342, -0.37915),
    (80, 0.18740, 0.28668, -0.40955), (90, 0.18880, 0.28997, -0.44278),
    (100, 0.19032, 0.29326, -0.47888), (125, 0.19462, 0.30141, -0.58204),
    (150, 0.19962, 0.30921, -0.70471), (175, 0.20525, 0.31647, -0.84901),
    (200, 0.21142, 0.32312, -1.0182), (225, 0.21807, 0.32909, -1.2168),
    (250, 0.22511, 0.33439, -1.4512), (275, 0.23247, 0.33904, -1.7298),
    (300, 0.24010, 0.34308, -2.0637), (325, 0.24702, 0.34655, -2.4681),
    (350, 0.25591, 0.34951, -2.9641), (375, 0.26400, 0.35200, -3.5814),
    (400, 0.27218, 0.35407, -4.3633), (425, 0.28039, 0.35577, -5.3762),
    (450, 0.28863, 0.35714, -6.7262), (475, 0.29685, 0.35823, -8.5955),
    (500, 0.30505, 0.35907, -11.324), (525, 0.31320, 0.35968, -15.628),
    (550, 0.32129, 0.36011, -23.325), (575, 0.32931, 0.36038, -40.770),
    (600, 0.33724, 0.36051, -116.45)]
_TINT_SCALE = -3000.0


def temp_tint_to_xy(temperature: float, tint: float) -> tuple:
    r = 1.0e6 / max(1000.0, min(50000.0, temperature))
    offset = tint / _TINT_SCALE
    T = _ROBERTSON
    for j in range(len(T) - 1):
        if j == len(T) - 2 or r < T[j + 1][0]:
            f = (T[j + 1][0] - r) / (T[j + 1][0] - T[j][0])
            f = min(1.0, max(0.0, f))
            u = T[j][1] * f + T[j + 1][1] * (1 - f)
            v = T[j][2] * f + T[j + 1][2] * (1 - f)
            uu1, vv1 = 1.0, T[j][3]
            uu2, vv2 = 1.0, T[j + 1][3]
            l1, l2 = math.hypot(uu1, vv1), math.hypot(uu2, vv2)
            uu1, vv1, uu2, vv2 = uu1 / l1, vv1 / l1, uu2 / l2, vv2 / l2
            uu3, vv3 = uu1 * f + uu2 * (1 - f), vv1 * f + vv2 * (1 - f)
            l3 = math.hypot(uu3, vv3)
            u += uu3 / l3 * offset
            v += vv3 / l3 * offset
            d = u - 4 * v + 2
            return 1.5 * u / d, v / d
    return 0.3127, 0.3290


def xy_to_temp_tint(x: float, y: float) -> tuple:
    """Inverse of temp_tint_to_xy (DNG SDK: nearest isotherms)."""
    d = 1.5 - x + 6 * y
    u, v = 2 * x / d, 3 * y / d                       # CIE 1960 uv
    T = _ROBERTSON
    last_dt = last_dv = last_du = 0.0
    for j in range(1, len(T)):
        du, dv = 1.0, T[j][3]
        ln = math.hypot(du, dv)
        du, dv = du / ln, dv / ln
        uu, vv = u - T[j][1], v - T[j][2]
        dt = -uu * dv + vv * du
        if dt <= 0 or j == len(T) - 1:
            if dt > 0:
                dt = 0
            dt = -dt
            f = 0.0 if j == 1 else dt / (last_dt + dt)
            temp = 1.0e6 / (T[j - 1][0] * f + T[j][0] * (1 - f))
            uu, vv = u - (T[j - 1][1] * f + T[j][1] * (1 - f)), v - (T[j - 1][2] * f + T[j][2] * (1 - f))
            du = du * (1 - f) + last_du * f
            dv = dv * (1 - f) + last_dv * f
            ln = math.hypot(du, dv)
            du, dv = du / ln, dv / ln
            tint = (uu * du + vv * dv) * _TINT_SCALE
            return temp, tint
        last_dt, last_du, last_dv = dt, du, dv
    return 6500.0, 0.0


def xy_to_xyz(x: float, y: float) -> tuple:
    return x / y, 1.0, (1 - x - y) / y
