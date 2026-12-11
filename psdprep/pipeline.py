"""One call that applies all edits and writes the outputs."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from . import ops
from .artboards import Artboard, others_to_remove
from .naming import artboard_stem, guard
from .imgio import write_png, write_tiff
from .psdfile import MODE_RGB, PSD, write_psd


@dataclass
class Settings:
    remove: set = field(default_factory=set)          # indices into doc.layers
    visibility: dict = field(default_factory=dict)    # index -> bool
    crop: Optional[tuple] = None                      # (x, y, w, h)
    delete_cropped: bool = True
    convert: bool = True                              # to sRGB
    use_embedded: bool = True
    cmyk_profile: Optional[str] = None
    intent: str = "Relative Colorimetric"
    bpc: bool = True
    flatten_source: str = "auto"                      # auto | layers | composite
    out_psd: Optional[str] = None
    out_flat: Optional[str] = None                    # .png / .tif / .tiff
    flat_depth: Optional[int] = None                  # 8 / 16 / None = same as PSD
    flat_alpha: bool = True
    source_path: Optional[str] = None                 # original file: never written to
    artboard: Optional[Artboard] = None               # export just this artboard
    artboard_transparent: bool = False                # ignore the artboard's background colour
    target: str = "srgb"                              # colorspaces.TARGETS key
    nuke_psd: bool = False                            # bake layers for Nuke's Breakout Layers
    out_exr: Optional[str] = None                     # linear OpenEXR
    exr_space: str = "acescg"                         # rawimg.EXR_SPACES key
    exr_half: bool = True                             # 16-bit half (else 32-bit float)
    overwrite: bool = False                           # allow replacing existing outputs (never the original)


def make_converter(doc: PSD, s: Settings) -> ops.ColorConverter:
    return ops.ColorConverter(doc.mode, doc.depth, doc.icc_profile, s.cmyk_profile,
                              s.intent, s.bpc, s.use_embedded, s.target if s.convert else "srgb")


def colour_tag(doc: PSD, s: Settings, flat: bool = False) -> str:
    """Name tag of the colour space a written file is really in.
    flat=True: the flattened PNG/TIFF (always RGB: an unconverted CMYK/Gray/Lab
    file is written as sRGB)."""
    from .colorspaces import TARGETS
    from .psdfile import MODE_NAMES
    if s.convert:
        return TARGETS[s.target].tag
    if doc.mode == MODE_RGB:
        if doc.icc_profile:
            desc = ops.profile_info(doc.icc_profile)[1].lower()
            for key, tag in (("oetf", "Rec709-OETF"), ("709", "Rec709"), ("1886", "Rec709"),
                             ("srgb", "sRGB"), ("adobe rgb", "AdobeRGB"), ("display p3", "P3"),
                             ("prophoto", "ProPhoto")):
                if key in desc:
                    return tag
        return "RGB"
    if flat:
        return "sRGB"
    return MODE_NAMES.get(doc.mode, "RGB").replace("Grayscale", "Gray")


def edited_doc(doc: PSD, s: Settings) -> PSD:
    """Removal, visibility and crop applied (no colour change)."""
    work = ops.clone(doc)
    for i, vis in s.visibility.items():
        if 0 <= i < len(work.layers):
            work.layers[i].visible = vis
    remove = set(s.remove)
    crop = s.crop
    if s.artboard is not None:
        remove |= others_to_remove(doc, s.artboard)
        crop = s.artboard.rect
    if remove:
        ids = {id(work.layers[i]) for i in remove if 0 <= i < len(work.layers)}
        ops.remove_layers(work, ids)
    if crop:
        ops.crop(work, *crop, delete_pixels=s.delete_cropped)
        # artboard rectangles no longer match the cropped canvas: plain groups
        from .artboards import ARTBOARD_KEYS
        for L in work.layers:
            L.tagged = [t for t in L.tagged if t[1] not in ARTBOARD_KEYS]
    return work


def use_saved_composite(doc: PSD, s: Settings) -> bool:
    if s.flatten_source == "layers" or (s.artboard is not None and s.flatten_source == "auto"):
        return False
    usable = ops.merged_is_usable(doc)
    if s.flatten_source == "composite":
        return usable
    changed = bool(s.remove) or any(doc.layers[i].visible != v for i, v in s.visibility.items()
                                    if 0 <= i < len(doc.layers))
    return usable and not changed


def process(doc: PSD, s: Settings, log: Callable = print, progress: Callable = None) -> dict:
    result = {"warnings": []}
    guard(s.source_path, [s.out_psd, s.out_flat, s.out_exr])
    if not s.overwrite:
        for p in (s.out_psd, s.out_flat, s.out_exr):
            if p and os.path.exists(p):
                raise FileExistsError(f"{p} already exists (not overwritten)")
    work = edited_doc(doc, s)
    conv = make_converter(work, s)
    saved = use_saved_composite(doc, s)
    result["composite_source"] = "Photoshop composite" if saved else "rebuilt from layers"

    needs_convert = s.convert and (work.mode != MODE_RGB or conv.method == "icc"
                                   or s.target != "srgb")
    if needs_convert:
        how = f", {s.intent}{', BPC' if s.bpc else ''}" if conv.method == "icc" else ""
        from .colorspaces import TARGETS
        log(f"Converting to {TARGETS[conv.target].label} ({conv.source_desc}{how})")
        ops.convert_to_srgb(work, conv, progress)
        conv_rgb = None
    else:
        conv_rgb = conv if work.mode != MODE_RGB else None

    # composite (straight rgb + alpha)
    if saved:
        rgb, alpha = ops.merged_rgba(work, conv_rgb)
    else:
        comp = ops.Compositor(work, ops.default_get_rgb(work, conv_rgb))
        rgb, alpha = comp.run()
        if comp.unsupported:
            result["warnings"].append("Blend modes drawn as Normal: " + ", ".join(sorted(comp.unsupported)))
        fx = [L.name for L in work.layers if L.has_effects() and L.visible]
        if fx:
            result["warnings"].append("Layer styles not rendered: " + ", ".join(fx[:6]))
        unr = [f"{L.name} ({L.unrendered})" for L in work.layers if L.unrendered and L.visible]
        if unr:
            result["warnings"].append("Not drawn: " + ", ".join(unr[:6]))
        adj = [L.name for L in work.layers if L.kind() == "adjustment" and L.visible]
        if adj:
            result["warnings"].append("Adjustment layers ignored: " + ", ".join(adj[:6]))

    bg = None if (s.artboard is None or s.artboard_transparent) else s.artboard.background
    if bg is not None:
        from .colorspaces import reencode_from_srgb
        bg_enc = reencode_from_srgb(np.asarray(bg, np.float32)[None, None],
                                    s.target if needs_convert else "srgb")[0, 0]
        rgb = rgb * alpha[..., None] + bg_enc * (1 - alpha[..., None])
        alpha = np.ones_like(alpha)
        _add_background_layer(work, tuple(float(v) for v in bg_enc) if work.mode == MODE_RGB else bg)

    if s.out_psd:
        ops.prepare_for_save(work)
        if work.mode == MODE_RGB:
            merged = np.moveaxis(ops.to_dtype(ops.matte_white(rgb, alpha), work.dtype), -1, 0)
            has_a = bool(alpha.min() < 1.0)
            if has_a:
                merged = np.concatenate([merged, ops.to_dtype(alpha, work.dtype)[None]], 0)
        elif saved and work.merged is not None:
            merged, has_a = work.merged, work.merged_has_alpha
        else:
            merged, has_a = None, False
            result["warnings"].append("PSD kept in its original colour mode: the stored preview "
                                      "composite is blank (Photoshop rebuilds it on open).")
        layered = ops.nuke_friendly(work, log) if s.nuke_psd else work
        write_psd(layered, s.out_psd, merged, has_a)
        log(f"Wrote {s.out_psd}")
        result["psd"] = s.out_psd

    if s.out_flat:
        depth = s.flat_depth or work.depth
        dtype = np.uint16 if depth == 16 else np.uint8
        px = ops.to_dtype(rgb, dtype)
        if s.flat_alpha:
            px = np.concatenate([px, ops.to_dtype(alpha, dtype)[..., None]], -1)
        # sRGB when converted; an unconverted RGB file keeps its own profile
        from .colorspaces import icc_bytes
        icc = (work.icc_profile if (not needs_convert and work.mode == MODE_RGB and work.icc_profile)
               else icc_bytes(s.target if needs_convert else "srgb"))
        ext = os.path.splitext(s.out_flat)[1].lower()
        if ext in (".tif", ".tiff"):
            write_tiff(s.out_flat, px, icc, doc.resolution)
        else:
            write_png(s.out_flat, px, icc, doc.resolution)
        log(f"Wrote {s.out_flat}")
        result["flat"] = s.out_flat

    if s.out_exr:
        _write_exr(work, s, rgb, alpha, needs_convert, result)
        log(f"Wrote {s.out_exr}")
        result["exr"] = s.out_exr

    for w in result["warnings"]:
        log("Note: " + w)
    return result


def exr_tag(s: Settings) -> str:
    from .rawimg import EXR_SPACES
    return EXR_SPACES.get(s.exr_space, EXR_SPACES["acescg"])[1]


def _write_exr(work: PSD, s: Settings, rgb, alpha, converted: bool, result: dict):
    """Scene-linear EXR: a raw's own linear data, or the display image decoded
    back to linear light; in ACEScg or linear Rec.709 primaries."""
    from .colorspaces import TARGETS
    from .imgio import write_exr
    from .rawimg import to_exr_space
    if work.hdr is not None:
        ev = float((work.raw_settings or {}).get("exposure", 0.0))
        lin = work.hdr * np.float32(2.0 ** ev)
        a = None
    else:
        enc = s.target if converted else "srgb"
        if not converted and work.mode == MODE_RGB and work.icc_profile:
            tag = colour_tag(work, s)
            if tag not in ("sRGB", "Rec709", "Rec709-OETF", "RGB"):
                result["warnings"].append(f"EXR assumes sRGB/Rec.709 primaries but the file is {tag}: "
                                          "choose Convert to sRGB for exact colour")
            enc = {"Rec709": "rec709", "Rec709-OETF": "rec709_oetf"}.get(tag, "srgb")
        lin = TARGETS[enc].decode(rgb).astype(np.float32)
        a = alpha if (s.flat_alpha and alpha.min() < 1.0) else None
    write_exr(s.out_exr, to_exr_space(lin, s.exr_space), a, half=s.exr_half, space=s.exr_space)


def _add_background_layer(doc: PSD, rgb: tuple):
    """Artboard background colour as a solid bottom layer (artboards keep it
    outside the layers, so a stand-alone PSD would otherwise lose it)."""
    from .psdfile import Layer, MODE_CMYK, MODE_GRAY
    r, g, b = rgb
    if doc.mode == MODE_RGB:
        vals = [r, g, b]
    elif doc.mode == MODE_CMYK:
        k = 1 - max(r, g, b)
        c, m, y = ((1 - v - k) / (1 - k) if k < 1 else 0 for v in (r, g, b))
        vals = [1 - c, 1 - m, 1 - y, 1 - k]       # PSD stores CMYK inverted
    elif doc.mode == MODE_GRAY:
        vals = [0.2126 * r + 0.7152 * g + 0.0722 * b]
    else:
        return
    ch = {i: np.full((doc.height, doc.width), round(v * doc.max_value), doc.dtype)
          for i, v in enumerate(vals)}
    doc.layers.insert(0, Layer(name="Artboard background", top=0, left=0, bottom=doc.height,
                               right=doc.width, channels=ch))


def export_artboards(doc: PSD, base: Settings, boards: list, stem: str, want_psd: bool,
                     flat_ext: Optional[str], log: Callable = print, progress: Callable = None,
                     tag: Optional[str] = None, tag_flat: Optional[str] = None,
                     exr: bool = False) -> dict:
    """Export each artboard on its own, numbered in the given order:
    <stem>_01_<name>.psd / .png ..."""
    import copy
    width = max(2, len(str(len(boards))))
    written = []
    for n, board in enumerate(boards, 1):
        s = copy.copy(base)
        s.artboard = board
        s.crop = None
        st = artboard_stem(stem, n, board.name, width)
        tf = tag_flat if tag_flat is not None else tag
        s.out_psd = st + (f"_{tag}" if tag else "") + ".psd" if want_psd else None
        s.out_flat = st + (f"_{tf}" if tf else "") + flat_ext if flat_ext else None
        s.out_exr = st + f"_{exr_tag(base)}.exr" if exr else None
        for p in (s.out_psd, s.out_flat, s.out_exr):
            if p and os.path.exists(p):
                raise FileExistsError(f"{p} already exists")
        log(f"[{n}/{len(boards)}] {board.name}")
        process(doc, s, log=log)
        written += [p for p in (s.out_psd, s.out_flat, s.out_exr) if p]
        if progress:
            progress(n, len(boards))
    return {"written": written, "warnings": [], "composite_source": "artboards"}
