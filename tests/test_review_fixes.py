"""Regression tests for the code-review findings (masks, fill opacity, clipping,
names, crop, gray profiles, overwrite protection, ZIP composites).
Run: python3 tests/test_review_fixes.py"""
import os
import struct
import sys
import tempfile
import zlib

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from psdprep import descriptor, ops  # noqa: E402
from psdprep.psdfile import (MODE_GRAY, MODE_RGB, PSD, SECTION_DIVIDER, SECTION_OPEN, Layer,  # noqa: E402
                             Mask, combine_masks, read_psd, write_psd)

W, H = 8, 4


def rgb_doc():
    return PSD(width=W, height=H, depth=8, mode=MODE_RGB, num_channels=3)


def solid(name, color=(200, 50, 50), alpha=255, rect=(0, 0, H, W), **kw):
    t, l, b, r = rect
    ch = {i: np.full((b - t, r - l), color[i], np.uint8) for i in range(3)}
    ch[-1] = np.full((b - t, r - l), alpha, np.uint8)
    return Layer(name=name, top=t, left=l, bottom=b, right=r, channels=ch, **kw)


def composite(doc):
    return ops.Compositor(doc, ops.default_get_rgb(doc)).run()


def roundtrip(doc):
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "x.psd")
        write_psd(doc, p)
        return read_psd(p)


def test_hide_all_mask_survives():
    d = rgb_doc()
    L = solid("hidden by mask")
    L.mask = Mask(0, 0, 0, 0, 0, 0, np.zeros((0, 0), np.uint8))      # "Hide All"
    d.layers = [L]
    assert composite(d)[1].max() == 0
    back = roundtrip(d)
    assert back.layers[0].mask is not None
    assert composite(back)[1].max() == 0


def test_mask_cropped_away_keeps_hiding():
    d = rgb_doc()
    L = solid("half")
    L.mask = Mask(0, 0, H, 2, 0, 0, np.full((H, 2), 255, np.uint8))   # shows left 2 px only
    d.layers = [L]
    ops.crop(d, 4, 0, 4, H)                                          # mask fully cropped away
    assert composite(d)[1].max() == 0
    assert composite(roundtrip(d))[1].max() == 0


def test_group_mask_roundtrip():
    d = rgb_doc()
    g = Layer(name="G", section=SECTION_OPEN, section_blend="pass")
    g.mask = Mask(0, 0, H, W, 0, 0, np.tile(np.array([255] * 4 + [0] * 4, np.uint8), (H, 1)))
    d.layers = [Layer(name="</Layer group>", section=SECTION_DIVIDER), solid("in group"), g]
    a0 = composite(d)[1][0]
    back = roundtrip(d)
    assert back.layers[-1].mask is not None and back.layers[-1].mask.data.size
    assert np.allclose(composite(back)[1][0], a0) and a0[0] == 1 and a0[-1] == 0


def test_unicode_names():
    d = rgb_doc()
    name = "Logo 🎨 é ñ 日本"
    d.layers = [solid(name)]
    assert roundtrip(d).layers[0].name == name


def test_fill_opacity():
    d = rgb_doc()
    L = solid("fill 0")
    L.tagged.append((b"8BIM", b"iOpa", bytes([0, 0, 0, 0])))
    d.layers = [L]
    assert composite(d)[1].max() == 0
    back = roundtrip(d)
    assert back.layers[0].fill_opacity == 0 and composite(back)[1].max() == 0


def test_clipped_layer_takes_base_opacity():
    d = rgb_doc()
    base = solid("base", (0, 0, 255), opacity=128)
    clip = solid("clipped", (255, 0, 0), clipping=1)
    d.layers = [base, clip]
    rgb, a = composite(d)
    assert abs(a[0, 0] - 128 / 255) < 0.01
    assert rgb[0, 0, 0] > 0.99                    # clipped colour on top


def test_clipped_with_base_fill_zero_still_clips():
    d = rgb_doc()
    base = solid("base", rect=(0, 0, H, 2))
    base.tagged.append((b"8BIM", b"iOpa", bytes([0, 0, 0, 0])))
    clip = solid("clipped", (0, 255, 0), clipping=1)
    d.layers = [base, clip]
    rgb, a = composite(d)
    assert a[0, 0] == 1 and a[0, 5] == 0 and rgb[0, 0, 1] > 0.99


def test_clip_to_group_is_confined():
    d = rgb_doc()
    g = Layer(name="G", section=SECTION_OPEN, section_blend="pass")
    d.layers = [Layer(name="</Layer group>", section=SECTION_DIVIDER),
                solid("2px", rect=(0, 0, H, 2)), g, solid("clipped", (0, 255, 0), clipping=1)]
    a = composite(d)[1][0]
    assert list(a) == [1, 1, 0, 0, 0, 0, 0, 0], a


def test_hidden_base_hides_clipped():
    d = rgb_doc()
    base = solid("base")
    base.visible = False
    d.layers = [base, solid("clipped", clipping=1)]
    assert composite(d)[1].max() == 0


def test_solid_fill_layer_is_drawn():
    d = rgb_doc()
    info = {"Clr ": {"Rd  ": 10.0, "Grn ": 20.0, "Bl  ": 250.0}}
    L = Layer(name="Color Fill 1", tagged=[(b"8BIM", b"SoCo", descriptor.build(info))])
    # what Photoshop writes: a SoCo tagged block and no pixels
    from psdprep import psdfile
    psdfile._materialize_fill(L, d)
    assert L.width == W and tuple(int(L.channels[i][0, 0]) for i in range(3)) == (10, 20, 250)
    shape = Layer(name="Shape 1", tagged=[(b"8BIM", b"SoCo", descriptor.build(info)),
                                         (b"8BIM", b"vmsk", b"\0" * 8)])
    psdfile._materialize_fill(shape, d)
    assert shape.unrendered and shape.width == 0


def test_combined_vector_and_pixel_mask():
    a = Mask(0, 0, 2, 4, 0, 0, np.full((2, 4), 255, np.uint8))
    b = Mask(0, 2, 2, 6, 0, 0, np.full((2, 4), 255, np.uint8))
    m = combine_masks(a, b, 255.0, np.uint8)
    assert (m.left, m.right) == (0, 6)
    assert list(m.data[0]) == [0, 0, 255, 255, 0, 0]


def test_crop_outside_raises():
    d = rgb_doc()
    d.layers = [solid("x")]
    try:
        ops.crop(d, 100, 0, 20, 20)
        raise AssertionError("no error")
    except ValueError:
        pass
    ops.crop(d, -2, -1, 5, 3)                 # partly outside: intersected
    assert (d.width, d.height) == (3, 2)


def _gray_icc(gamma=1.0) -> bytes:
    def s15(v):
        return struct.pack(">i", round(v * 65536))
    desc_txt = b"Linear Gray\0"
    desc = (b"desc\0\0\0\0" + struct.pack(">I", len(desc_txt)) + desc_txt
            + struct.pack(">II", 0, 0) + b"\0\0\0" + b"\0" * 67)
    wtpt = b"XYZ \0\0\0\0" + s15(0.9642) + s15(1.0) + s15(0.8249)
    ktrc = b"curv\0\0\0\0" + struct.pack(">IH", 1, round(gamma * 256))
    tags = [(b"desc", desc), (b"wtpt", wtpt), (b"kTRC", ktrc)]
    off = 128 + 4 + 12 * len(tags)
    table, body = b"", b""
    for sig, data in tags:
        data += b"\0" * ((-len(data)) % 4)
        table += sig + struct.pack(">II", off + len(body), len(data))
        body += data
    size = off + len(body)
    hdr = (struct.pack(">I", size) + b"lcms" + struct.pack(">I", 0x02100000) + b"mntrGRAYXYZ "
           + b"\0" * 12 + b"acsp" + b"\0" * 24 + struct.pack(">I", 0)
           + s15(0.9642) + s15(1.0) + s15(0.8249) + b"\0" * 48)
    assert len(hdr) == 128
    return hdr + struct.pack(">I", len(tags)) + table + body


def test_gray_profile_is_used():
    icc = _gray_icc(1.0)                      # linear gray: 50% -> ~0.735 in sRGB
    conv = ops.ColorConverter(MODE_GRAY, 8, icc)
    v = conv.to_rgb_float([np.full((1, 1), 128, np.uint8)])[0, 0, 0]
    assert 0.70 < v < 0.77, v
    plain = ops.ColorConverter(MODE_GRAY, 8, None)
    assert abs(plain.to_rgb_float([np.full((1, 1), 128, np.uint8)])[0, 0, 0] - 128 / 255) < 1e-6


def test_zip_composite_all_channels():
    # minimal flat RGB PSD whose merged image uses ZIP-with-prediction (comp 3)
    img = np.random.default_rng(3).integers(0, 255, (3, H, W)).astype(np.uint8)
    pred = img.reshape(3 * H, W).astype(np.int16)
    pred[:, 1:] = (pred[:, 1:] - pred[:, :-1]) % 256
    data = (b"8BPS" + struct.pack(">H", 1) + b"\0" * 6 + struct.pack(">HIIHH", 3, H, W, 8, 3)
            + struct.pack(">I", 0) + struct.pack(">I", 0) + struct.pack(">I", 0)
            + struct.pack(">H", 3) + zlib.compress(pred.astype(np.uint8).tobytes()))
    d = read_psd(data)
    assert d.merged is not None and np.array_equal(d.merged, img)


def test_original_and_existing_files_protected():
    from psdprep import naming
    from psdprep.pipeline import Settings, process
    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "a.psd")
        d = rgb_doc()
        d.layers = [solid("x")]
        write_psd(d, src)
        other = os.path.join(tmp, "existing.png")
        open(other, "wb").write(b"keep me")
        doc = read_psd(src)
        try:
            process(doc, Settings(source_path=src, out_flat=other, overwrite=False), log=lambda *a: None)
            raise AssertionError("existing file overwritten")
        except FileExistsError:
            pass
        assert open(other, "rb").read() == b"keep me"
        process(doc, Settings(source_path=src, out_flat=other, overwrite=True), log=lambda *a: None)
        try:
            process(doc, Settings(source_path=src, out_psd=src, overwrite=True), log=lambda *a: None)
            raise AssertionError("original overwritten")
        except naming.ProtectedFileError:
            pass


def test_illustrator_pdf():
    try:
        import pypdfium2  # noqa: F401
    except ImportError:
        print("  (skipped Illustrator test: pypdfium2 not installed)")
        return
    from psdprep import vector
    with tempfile.TemporaryDirectory() as tmp:
        ai = os.path.join(tmp, "a.ai")
        vector.make_test_pdf(ai)
        img = vector.render_page(ai, 1, dpi=36)              # 50% blue
        assert tuple(img[10, 10][:3]) == (0, 0, 255) and 120 < img[10, 10, 3] < 135
        ps = os.path.join(tmp, "old.ai")
        open(ps, "wb").write(b"%!PS-Adobe-3.0\n%%Creator: Adobe Illustrator 8\n")
        try:
            vector.page_infos(ps)
            raise AssertionError("PostScript .ai accepted")
        except vector.VectorError as e:
            assert "PDF compatib" in str(e)


def test_delta_e_2000_reference():
    from psdprep.colorspaces import delta_e_2000
    # Sharma, Wu & Dalal (2005) test data
    for a, b, ref in (((50, 2.6772, -79.7751), (50, 0, -82.7485), 2.0425),
                      ((50, 2.5, 0), (73, 25, -18), 27.1492),
                      ((60.2574, -34.0099, 36.2677), (60.4626, -34.1751, 39.4387), 1.2644)):
        assert abs(float(delta_e_2000(np.array(a, float), np.array(b, float))) - ref) < 1e-3


def test_rec709_profiles_match_maths():
    from PIL import Image, ImageCms
    from psdprep.colorspaces import pil_profile, reencode_from_srgb
    g = np.arange(256, dtype=np.uint8)
    ramp = np.stack([g, g, g], -1)[None]
    for t in ("rec709", "rec709_oetf"):
        tr = ImageCms.buildTransform(ImageCms.createProfile("sRGB"), pil_profile(t), "RGB", "RGB", 1)
        out = np.asarray(ImageCms.applyTransform(Image.fromarray(ramp), tr))[0, :, 0].astype(float)
        ref = np.rint(reencode_from_srgb(g / 255.0, t) * 255)
        assert np.abs(out - ref).max() <= 1, (t, np.abs(out - ref).max())
    # untagged RGB -> Rec.709 is exact maths: mid grey 128 -> gamma 2.4 code
    conv = ops.ColorConverter(MODE_RGB, 8, None, target="rec709")
    v = conv.to_rgb_float([np.full((1, 1), 128, np.uint8)] * 3)[0, 0, 0] * 255
    assert abs(v - 255 * (((128 / 255 + 0.055) / 1.055) ** 2.4) ** (1 / 2.4)) < 0.01


def test_check_catches_a_wrong_conversion():
    from psdprep import check, fixtures
    from psdprep.colorspaces import build_icc
    # a CMYK profile isn't available everywhere: measure an RGB file whose
    # embedded profile is our own Rec.709 one (RGB->sRGB through lcms)
    d = rgb_doc()
    d.set_resource(1039, build_icc("rec709"))
    d.layers = [solid("colours", (200, 120, 30))]
    conv = ops.ColorConverter(MODE_RGB, 8, d.icc_profile, target="srgb")
    good = check.conversion_check(d, conv, 1)
    assert good.ok and good.stats["p95"] < 1.0, good.message
    real = ops.ColorConverter.to_rgb_float
    conv.to_rgb_float = lambda chans: np.stack([1 - c.astype(np.float32) / 255 for c in chans[:3]], -1)
    bad = check.conversion_check(d, conv, 1)
    assert not bad.ok and bad.stats["p95"] > 10, bad.message
    # subtler: too bright by 1.5x and clipped (values pinned at 255 must not hide it)
    conv.to_rgb_float = lambda chans: np.clip(real(conv, chans) * 1.5, 0, 1)
    d.layers = [solid("colours", (200, 120, 30)), solid("white", (255, 255, 255), rect=(0, 0, 2, 2)),
                solid("pure", (230, 20, 20), rect=(2, 0, 4, 2))]
    bad2 = check.conversion_check(d, conv, 1)
    assert not bad2.ok, bad2.message


def test_colour_tags_and_custom_names():
    from psdprep import naming
    from psdprep.pipeline import Settings, colour_tag
    d = rgb_doc()
    assert colour_tag(d, Settings(convert=True, target="rec709")) == "Rec709"
    assert colour_tag(d, Settings(convert=True, target="rec709_oetf")) == "Rec709-OETF"
    assert colour_tag(d, Settings(convert=False)) == "RGB"
    from psdprep.fixtures import make_doc
    assert colour_tag(make_doc(8), Settings(convert=False)) == "CMYK"
    with tempfile.TemporaryDirectory() as tmp:
        open(os.path.join(tmp, "client_logo_v3_sRGB.png"), "w").close()
        stem = naming.custom_stem(tmp, "client logo")
        assert os.path.basename(stem) == "client_logo_v4"
        assert os.path.basename(naming.custom_stem(tmp, "client_logo_v1")) == "client_logo_v4"
        assert naming.with_tag(stem, "Rec709").endswith("client_logo_v4_Rec709")


def nuke_breakout(doc):
    """What Nuke's Read > Breakout Layers does (nukescripts/psd.py): every
    non-group layer in file order, merged with its own blend mode and opacity,
    masked by its mask channel; visibility, groups, clipping and fill ignored."""
    rgb = np.zeros((doc.height, doc.width, 3), np.float32)
    a = np.zeros((doc.height, doc.width), np.float32)
    for L in doc.layers:
        if L.is_group or L.is_divider or not L.width:
            continue
        t, l = max(0, L.top), max(0, L.left)
        b, r = min(doc.height, L.bottom), min(doc.width, L.right)
        if b <= t or r <= l:
            continue
        sl = (slice(t - L.top, b - L.top), slice(l - L.left, r - L.left))
        cs = np.stack([L.channels[c][sl] for c in range(3)], -1).astype(np.float32) / 255
        al = L.channels[-1][sl].astype(np.float32) / 255 if -1 in L.channels else np.ones(cs.shape[:2])
        if L.mask is not None and L.mask.data is not None and not L.mask.disabled:
            mk = np.zeros((doc.height, doc.width), np.float32)        # mask channel: 0 outside its box
            m = L.mask
            if m.width and m.height:
                mk[max(0, m.top):m.bottom, max(0, m.left):m.right] = \
                    m.data[max(0, -m.top):, max(0, -m.left):][:m.bottom - max(0, m.top), :m.right - max(0, m.left)] / 255
            al = al * mk[t:b, l:r]
        al = al * L.opacity / 255
        rgb[t:b, l:r], a[t:b, l:r] = ops.Compositor._blend_into(rgb[t:b, l:r], a[t:b, l:r], cs, al, L.blend_mode)
    return rgb, a


def tricky_doc():
    """Hidden layer, hidden group, 50% group, group mask, clipping, fill 0, mask."""
    d = PSD(width=16, height=8, depth=8, mode=MODE_RGB, num_channels=3)
    div = lambda: Layer(name="</Layer group>", section=SECTION_DIVIDER)  # noqa: E731
    bg = solid("bg", (40, 40, 40), rect=(0, 0, 8, 16))
    hid = solid("hidden", (255, 255, 0), rect=(0, 0, 8, 4))
    hid.visible = False
    hgrp = Layer(name="hidden group", section=SECTION_OPEN, section_blend="pass")
    hgrp.visible = False
    half = Layer(name="half group", section=SECTION_OPEN, section_blend="pass", opacity=128)
    half.mask = Mask(0, 0, 8, 12, 0, 0, np.full((8, 12), 255, np.uint8))     # hides x >= 12
    base = solid("clip base", (0, 0, 255), rect=(0, 4, 8, 10))
    clip = solid("clipped", (255, 0, 0), rect=(0, 0, 4, 16), clipping=1)
    fill0 = solid("fill 0", (0, 255, 0), rect=(4, 0, 8, 16))
    fill0.tagged.append((b"8BIM", b"iOpa", bytes([0, 0, 0, 0])))
    masked = solid("masked", (255, 255, 255), rect=(6, 0, 8, 16))
    masked.mask = Mask(0, 0, 0, 0, 255, 0, np.zeros((0, 0), np.uint8))          # reveal all (default 255)
    d.layers = [bg, div(), solid("in hidden group", (255, 0, 255)), hgrp, hid,
                div(), base, clip, fill0, half, masked]
    return d


def test_nuke_breakout_matches_after_baking():
    d = tricky_doc()
    want_rgb, want_a = composite(d)
    raw_rgb, raw_a = nuke_breakout(d)
    assert np.abs(raw_rgb * raw_a[..., None] - want_rgb * want_a[..., None]).max() > 0.3  # the bug
    baked = roundtrip(ops.nuke_friendly(d))
    names = [L.name for L in baked.layers]
    assert "hidden" not in names and "in hidden group" not in names and "fill 0" not in names
    assert not any(L.is_group or L.is_divider or L.clipping or L.mask for L in baked.layers)
    got_rgb, got_a = nuke_breakout(baked)
    err = np.abs(got_rgb * got_a[..., None] - want_rgb * want_a[..., None]).max()
    assert err < 0.02, err
    assert np.abs(got_a - want_a).max() < 0.02


def test_nuke_psd_through_pipeline():
    from psdprep.fixtures import make_doc
    from psdprep.pipeline import Settings, process
    with tempfile.TemporaryDirectory() as tmp:
        a, b = os.path.join(tmp, "plain.psd"), os.path.join(tmp, "nuke.psd")
        process(make_doc(8), Settings(out_psd=a), log=lambda *x: None)
        process(make_doc(8), Settings(out_psd=b, nuke_psd=True), log=lambda *x: None)
        want_rgb, want_a = composite(read_psd(a))
        got_rgb, got_a = nuke_breakout(read_psd(b))
        assert np.abs(got_a - want_a).max() < 0.02
        assert np.abs(got_rgb * got_a[..., None] - want_rgb * want_a[..., None]).max() < 0.02
        names = [L.name for L in read_psd(b).layers]
        assert all(n.isascii() for n in names) and "Cyan circle e" in names, names
        assert all(L.left >= 0 and L.right <= 320 for L in read_psd(b).layers)


def _nuke_err(d):
    want_rgb, want_a = composite(d)
    got_rgb, got_a = nuke_breakout(roundtrip(ops.nuke_friendly(d)))
    return max(np.abs(got_a - want_a).max(),
               np.abs(got_rgb * got_a[..., None] - want_rgb * want_a[..., None]).max())


def test_nuke_clipping_unit_with_base_opacity_and_blend():
    for kw in ({"opacity": 128}, {"blend_mode": "mul "}):
        d = rgb_doc()
        d.layers = [solid("bg", (200, 200, 200)), solid("base", (0, 0, 255), rect=(0, 2, 4, 6), **kw),
                    solid("clipped", (255, 0, 0), clipping=1)]
        assert _nuke_err(d) < 0.02, kw


def test_nuke_clip_to_group():
    d = rgb_doc()
    g = Layer(name="G", section=SECTION_OPEN, section_blend="pass")
    d.layers = [Layer(name="</Layer group>", section=SECTION_DIVIDER), solid("2px", rect=(0, 0, H, 2)), g,
                solid("texture", (0, 255, 0), clipping=1)]
    assert _nuke_err(d) < 0.02


def test_nuke_feathered_group_mask():
    d = rgb_doc()
    g = Layer(name="G", section=SECTION_OPEN, section_blend="pass")
    g.mask = Mask(0, 0, H, W, 0, 0, np.full((H, W), 128, np.uint8))
    d.layers = [Layer(name="</Layer group>", section=SECTION_DIVIDER), solid("a", (255, 0, 0)),
                solid("b", (0, 0, 255)), g]
    assert _nuke_err(d) < 0.02


def test_nuke_unique_names_and_off_canvas():
    d = rgb_doc()
    d.layers = [solid("foo"), solid("foo", (1, 2, 3)), solid("foo 2", (4, 5, 6)),
                solid("gone", rect=(0, 20, 4, 24))]
    names = [L.name for L in ops.nuke_friendly(d).layers]
    assert len(set(names)) == len(names) == 3, names


def test_rec709_icc_keeps_primaries():
    from PIL import Image, ImageCms
    from psdprep.colorspaces import pil_profile
    px = np.array([[[0, 255, 0], [0, 0, 255], [255, 0, 0]]], np.uint8)
    for t in ("rec709", "rec709_oetf"):
        tr = ImageCms.buildTransform(ImageCms.createProfile("sRGB"), pil_profile(t), "RGB", "RGB", 1)
        assert np.asarray(ImageCms.applyTransform(Image.fromarray(px), tr)).tolist() == px.tolist(), t


def test_flat_tag_and_oetf_tag():
    from psdprep.colorspaces import build_icc
    from psdprep.fixtures import make_doc
    from psdprep.pipeline import Settings, colour_tag
    cmyk = make_doc(8)
    assert colour_tag(cmyk, Settings(convert=False)) == "CMYK"
    assert colour_tag(cmyk, Settings(convert=False), flat=True) == "sRGB"
    d = rgb_doc()
    d.set_resource(1039, build_icc("rec709_oetf"))
    assert colour_tag(d, Settings(convert=False)) == "Rec709-OETF"
    d.set_resource(1039, build_icc("rec709"))
    assert colour_tag(d, Settings(convert=False), flat=True) == "Rec709"


def test_effective_hidden_follows_ui():
    d = rgb_doc()
    g = Layer(name="G", section=SECTION_OPEN, section_blend="pass")
    child = solid("child")
    hid = solid("hidden in file")
    hid.visible = False
    clip = solid("clipped", clipping=1)
    d.layers = [Layer(name="</Layer group>", section=SECTION_DIVIDER), child, g, hid, clip]
    gi = d.layers.index(g)
    h = ops.effective_hidden(d, remove={gi}, visibility={d.layers.index(hid): True})
    assert id(child) in h and id(g) in h          # removed group hides its child
    assert id(hid) not in h and id(clip) not in h  # eye turned on in the UI
    h2 = ops.effective_hidden(d)
    assert id(hid) in h2 and id(clip) in h2       # as saved: hidden base hides its clipped layer


def test_vector_canvas_cap():
    try:
        import pypdfium2  # noqa: F401
    except ImportError:
        return
    from psdprep import vector
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "big.pdf")
        vector.make_test_pdf(p)
        try:
            vector.load_vector(p, dpi=9000)
            raise AssertionError("huge render allowed")
        except vector.VectorError as e:
            assert "too large" in str(e) or "Lower the resolution" in str(e)


def test_pass_group_opacity_over_transparency():
    d = rgb_doc()
    g = Layer(name="G", section=SECTION_OPEN, section_blend="pass", opacity=128)
    d.layers = [Layer(name="</Layer group>", section=SECTION_DIVIDER), solid("x", (200, 100, 50)), g]
    rgb, a = composite(d)
    assert np.allclose(rgb[0, 0] * 255, (200, 100, 50), atol=0.6) and abs(a[0, 0] - 128 / 255) < 0.01


def test_lab_files_convert_correctly():
    from psdprep.psdfile import MODE_LAB
    for depth, scale in ((8, 1), (16, 257)):
        conv = ops.ColorConverter(MODE_LAB, depth, None)
        dt = np.uint8 if depth == 8 else np.uint16
        grey = conv.to_rgb_float([np.full((1, 1), v * scale, dt) for v in (128, 128, 128)])[0, 0] * 255
        assert np.allclose(grey, 119, atol=2), (depth, grey)          # L=50 neutral -> ~119
        red = conv.to_rgb_float([np.full((1, 1), v * scale, dt) for v in (136, 208, 195)])[0, 0] * 255
        assert red[0] > 240 and red[1] < 20 and red[2] < 20, (depth, red)


def test_nuke_channel_safe_unique_names():
    import re
    d = rgb_doc()
    d.layers = [solid("Logo 2"), solid("Logo_2", (1, 1, 1)), solid("a.b", (2, 2, 2)), solid("a b", (3, 3, 3))]
    names = [L.name for L in ops.nuke_friendly(d).layers]
    keys = [re.sub(r"[^A-Za-z0-9_]", "_", n).lower() for n in names]
    assert len(set(keys)) == 4, names


def test_compositor_shown_override_leaves_doc_untouched():
    d = rgb_doc()
    hid = solid("hidden in file")
    hid.visible = False
    d.layers = [hid]
    a = ops.Compositor(d, ops.default_get_rgb(d), shown={id(hid)}).run()[1]
    assert a.max() == 1 and not hid.visible


def test_artboard_background_in_rec709():
    from psdprep import artboards
    from psdprep.colorspaces import reencode_from_srgb
    from psdprep.fixtures import make_artboard_doc
    from psdprep.pipeline import Settings, export_artboards
    from PIL import Image
    with tempfile.TemporaryDirectory() as tmp:
        doc = make_artboard_doc()
        doc.layers[-3:] = []                 # drop Banner; keep Square (white) and Small (red)
        boards = artboards.find_artboards(doc)
        export_artboards(doc, Settings(target="rec709"), boards, os.path.join(tmp, "b_v1"), False,
                         ".png", log=lambda *a: None, tag="Rec709")
        small = [f for f in os.listdir(tmp) if "Small" in f][0]
        px = np.asarray(Image.open(os.path.join(tmp, small)))[2, 2]
        want = np.rint(reencode_from_srgb(np.array([1.0, 0, 0]), "rec709") * 255)
        assert np.allclose(px[:3], want, atol=1) and px[3] == 255, px


def test_pasted_paths():
    from psdprep import naming
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "my file é.psd")
        write_psd(rgb_doc(), p)
        from urllib.parse import quote
        for pasted in (p, f'  "{p}"  ', f"'{p}'\n", "file://" + quote(p), p + "\nsecond line"):
            got = naming.clean_pasted_path(pasted)
            assert got == p and naming.check_open_path(got) == "", (pasted, got)
        assert "Not found" in naming.check_open_path(naming.clean_pasted_path(p + "x"))
        assert "folder" in naming.check_open_path(tmp)
        txt = os.path.join(tmp, "a.txt")
        open(txt, "w").close()
        assert "Only" in naming.check_open_path(txt)
        os.environ["PSDPREP_T"] = tmp
        assert naming.clean_pasted_path("$PSDPREP_T/my file é.psd") == p


def _read_exr(path):
    """{channel: array} via the official OpenEXR library when installed (CI),
    else a small decoder of our own (ZIP scanline only)."""
    try:
        import OpenEXR
        if hasattr(OpenEXR, "File"):
            with OpenEXR.File(path, separate_channels=True) as f:
                ch = f.channels()
                return {k: np.asarray(v.pixels, np.float32) for k, v in ch.items()}, "OpenEXR"
        import Imath
        f = OpenEXR.InputFile(path)
        dw = f.header()["dataWindow"]
        w, h = dw.max.x - dw.min.x + 1, dw.max.y - dw.min.y + 1
        out = {}
        for k in f.header()["channels"]:
            out[k] = np.frombuffer(f.channel(k, Imath.PixelType(Imath.PixelType.FLOAT)), np.float32).reshape(h, w)
        return out, "OpenEXR"
    except ImportError:
        pass
    data = open(path, "rb").read()
    assert struct.unpack("<ii", data[:8]) == (20000630, 2)
    p, attrs = 8, {}
    while data[p] != 0:
        e = data.index(b"\0", p); name = data[p:e].decode(); p = e + 1
        e = data.index(b"\0", p); typ = data[p:e].decode(); p = e + 1
        n = struct.unpack("<i", data[p:p + 4])[0]; p += 4
        attrs[name] = (typ, data[p:p + n]); p += n
    p += 1
    raw = attrs["channels"][1]
    names, types, q = [], [], 0
    while raw[q] != 0:
        e = raw.index(b"\0", q); names.append(raw[q:e].decode()); q = e + 1
        types.append(struct.unpack("<i", raw[q:q + 4])[0]); q += 16
    x0, y0, x1, y1 = struct.unpack("<iiii", attrs["dataWindow"][1])
    w, h = x1 - x0 + 1, y1 - y0 + 1
    nchunks = (h + 15) // 16
    offs = struct.unpack("<%dQ" % nchunks, data[p:p + 8 * nchunks])
    planes = {n: np.zeros((h, w), np.float32) for n in names}
    for o in offs:
        y, size = struct.unpack("<ii", data[o:o + 8])
        blk = data[o + 8:o + 8 + size]
        rows = min(16, h - y)
        bpp = [2 if t == 1 else 4 for t in types]
        expect = rows * w * sum(bpp)
        if size < expect:
            t = np.frombuffer(zlib.decompress(blk), np.uint8).astype(np.int32)
            t = (np.cumsum(t - 128 * (np.arange(t.size) > 0)) % 256).astype(np.uint8)
            half = (t.size + 1) // 2
            out = np.empty(t.size, np.uint8)
            out[0::2], out[1::2] = t[:half], t[half:]
            blk = out.tobytes()
        pos = 0
        for r in range(rows):
            for n, t_, b in zip(names, types, bpp):
                arr = np.frombuffer(blk[pos:pos + w * b], "<f2" if t_ == 1 else "<f4")
                planes[n][y + r] = arr
                pos += w * b
    return planes, "own decoder"


def test_exr_writer():
    from psdprep.imgio import write_exr
    rng = np.random.default_rng(0)
    rgb = (rng.random((37, 53, 3)) * 8 - 1).astype(np.float32)       # negatives and > 1
    a = rng.random((37, 53)).astype(np.float32)
    with tempfile.TemporaryDirectory() as tmp:
        for half in (True, False):
            p = os.path.join(tmp, "t.exr")
            write_exr(p, rgb, a, half=half, space="acescg")
            ch, how = _read_exr(p)
            assert sorted(ch) == ["A", "B", "G", "R"], ch.keys()
            tol = 0.01 if half else 1e-6
            for i, k in enumerate("RGB"):
                assert np.abs(ch[k] - rgb[..., i] * a).max() < tol, (k, half, how)
            assert np.abs(ch["A"] - a).max() < tol
        write_exr(p, np.full((40, 30, 3), 2.5, np.float32))                  # flat, no alpha
        ch, how = _read_exr(p)
        assert sorted(ch) == ["B", "G", "R"] and np.allclose(ch["R"], 2.5)
    print(f"  (EXR checked with {how})")


def test_exr_from_psd_is_linear():
    from psdprep.pipeline import Settings, process
    d = rgb_doc()
    d.layers = [solid("grey", (128, 128, 128))]
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "g.exr")
        process(d, Settings(convert=False, out_exr=p, exr_space="lin709"), log=lambda *x: None)
        ch, _ = _read_exr(p)
        assert abs(float(ch["G"][0, 0]) - ((128 / 255 + 0.055) / 1.055) ** 2.4) < 0.002   # 0.2158


def test_camera_raw():
    try:
        import rawpy  # noqa: F401
    except ImportError:
        print("  (skipped raw tests: rawpy not installed)")
        return
    from psdprep import rawimg
    from psdprep.pipeline import Settings, process
    with tempfile.TemporaryDirectory() as tmp:
        dng = os.path.join(tmp, "t.dng")
        rawimg.make_test_dng(dng)
        doc = rawimg.load_raw(dng, rawimg.RawSettings())
        lin = doc.hdr
        grey = lin[20:28, 8:24].reshape(-1, 3).mean(0)
        red = lin[20:28, 40:56].reshape(-1, 3).mean(0)
        assert np.ptp(grey) / grey.mean() < 0.05, grey                       # neutral
        assert 0.12 < grey.mean() < 0.26, grey                               # ~18% grey
        assert red[0] > 4 * red[1] and red[0] > 4 * red[2], red
        up = rawimg.load_raw(dng, rawimg.RawSettings(exposure=1.0))
        assert np.allclose(up.hdr, lin)                       # exposure is applied on output
        e1 = os.path.join(tmp, "e1.exr")
        process(up, Settings(convert=False, out_exr=e1, exr_space="lin709"), log=lambda *x: None)
        assert abs(float(_read_exr(e1)[0]["G"][24, 16]) / float(lin[24, 16, 1]) - 2) < 0.02
        out = os.path.join(tmp, "o.exr")
        png = os.path.join(tmp, "o.png")
        process(doc, Settings(convert=False, out_exr=out, out_flat=png, exr_space="acescg"),
                log=lambda *x: None)
        ch, _ = _read_exr(out)
        assert "A" not in ch and abs(float(ch["G"][24, 16]) - grey.mean()) < 0.03
        hdr = os.path.join(tmp, "h.dng")
        rawimg.make_test_hdr_dng(hdr)
        try:
            h = rawimg.load_raw(hdr, rawimg.RawSettings()).hdr
            lo, hi = h[24, 8].mean(), h[24, 56].mean()
            print(f"  float/HDR DNG: ratio {hi / max(lo, 1e-9):.2f} (source 16.0), max {h.max():.3f}")
        except rawimg.RawError as e:
            print(f"  float/HDR DNG not readable by this LibRaw: {e}")


_LR_XMP = ('<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
           '<rdf:Description xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/" crs:Exposure2012="+0.50" '
           'crs:WhiteBalance="Custom" crs:Temperature="5600" crs:Tint="+10" crs:HasCrop="True" '
           'crs:CropTop="0.1" crs:CropLeft="0.25" crs:CropBottom="0.9" crs:CropRight="0.75" crs:CropAngle="0"/>'
           '</rdf:RDF></x:xmpmeta>')


def test_dng_metadata_and_recommendations():
    from psdprep import dngmeta, rawimg
    ops = (struct.pack(">I", 2) + struct.pack(">IIII", 1, 0x01030000, 0, 8) + b"\0" * 8
           + struct.pack(">IIII", 3, 0x01030000, 0, 4) + b"\0" * 4)
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "m.dng")
        rawimg.make_test_dng(p, baseline_ev=0.35, default_crop=(4, 2, 56, 44), orientation=6,
                             xmp=_LR_XMP, as_shot_neutral=(0.5, 1, 0.7), opcodes3=ops)
        m = dngmeta.read(p)
    assert m.is_dng and m.orientation == 6 and m.default_crop == (4, 2, 56, 44)
    assert abs(m.baseline_exposure - 0.35) < 1e-6 and m.as_shot_neutral == (0.5, 1.0, 0.7)
    assert m.lightroom["Temperature"] == 5600 and m.lightroom["Exposure2012"] == 0.5
    assert m.opcodes == ["WarpRectilinear (lens distortion)", "FixVignetteRadial"]
    st = rawimg.recommended(m)
    assert (st.white_balance, st.temperature, st.tint, st.exposure) == ("custom", 5600, 10, 0.85)
    # crop: DNG default crop, rotated 90° CW, then Lightroom's normalized crop inside it
    assert rawimg.default_crop_for(m, {"unrotated": (64, 48), "flip": 6}, 48, 64) == (13, 10, 22, 45)
    m.lightroom = {}
    assert rawimg.default_crop_for(m, {"unrotated": (64, 48), "flip": 0}, 64, 48) == (4, 2, 56, 44)
    assert rawimg.default_crop_for(m, {"unrotated": (64, 48), "flip": 3}, 64, 48) == (4, 2, 56, 44)
    assert rawimg.default_crop_for(m, {"unrotated": (64, 48), "flip": 5}, 48, 64) == (2, 4, 44, 56)
    # not a TIFF at all: empty, no crash
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "x.cr3")
        open(p, "wb").write(b"\0\0\0\x18ftypcrx " + b"\0" * 64)
        assert dngmeta.read(p).is_dng is False


def test_kelvin_tint_maths():
    from psdprep.dngmeta import temp_tint_to_xy, xy_to_temp_tint
    x, y = temp_tint_to_xy(5000, 0)
    assert abs(x - 0.3451) < 5e-4 and abs(y - 0.3516) < 5e-4          # Planckian 5000 K
    t, tint = xy_to_temp_tint(0.3127, 0.3290)                         # D65
    assert abs(t - 6504) < 15 and abs(tint - 10) < 1.5                  # Adobe: 6504 K / +10
    for T in (2600, 4300, 5600, 7500, 12000):
        for tn in (-50, 0, 30):
            T2, t2 = xy_to_temp_tint(*temp_tint_to_xy(T, tn))
            assert abs(T2 - T) / T < 0.002 and abs(t2 - tn) < 0.2


def test_raw_recommended_develop():
    try:
        import rawpy  # noqa: F401
    except ImportError:
        print("  (skipped raw develop tests: rawpy not installed)")
        return
    from psdprep import rawimg
    with tempfile.TemporaryDirectory() as tmp:
        p = os.path.join(tmp, "m.dng")
        rawimg.make_test_dng(p, baseline_ev=0.35, default_crop=(4, 2, 56, 44), orientation=6,
                             xmp=_LR_XMP)
        doc = rawimg.load_raw(p)                                    # file's recommendations
        info = doc.raw_info
        print(f"  raw: flip {info.get('flip')}, unrotated {info.get('unrotated')}, out "
              f"{doc.width}x{doc.height}, as shot {info.get('as_shot_temp')}/{info.get('as_shot_tint')}, "
              f"crop {info.get('default_crop')}")
        assert (doc.width, doc.height) == (48, 64)                    # rotated by Orientation 6
        assert abs(doc.raw_settings["exposure"] - 0.85) < 1e-6
        assert doc.raw_settings["white_balance"] == "custom" and doc.raw_settings["temperature"] == 5600
        assert info["default_crop"] == (13, 10, 22, 45)
        top, bottom = doc.hdr[4:20, 8:40].reshape(-1, 3).mean(0), doc.hdr[44:60, 8:40].reshape(-1, 3).mean(0)
        assert bottom[0] > 3 * bottom[1], bottom                     # sensor-right (red) is now at the bottom
        assert top.max() / top.min() < 1.35, top                    # grey-ish (5600 K on a D65 camera)
        # display layer carries the exposure; doc.hdr doesn't
        ev0 = rawimg.load_raw(p, rawimg.RawSettings(exposure=0.0))
        ev1 = rawimg.load_raw(p, rawimg.RawSettings(exposure=1.0))
        assert np.allclose(ev0.hdr, ev1.hdr)
        assert ev1.layers[0].channels[1][30, 20] > ev0.layers[0].channels[1][30, 20]
        rawimg.set_exposure(ev0, 1.0)
        assert np.array_equal(ev0.layers[0].channels[1], ev1.layers[0].channels[1])
        # as-shot neutral (1,1,1) on a camera = linear sRGB is D65: ~6504 K / +10
        plain = os.path.join(tmp, "plain.dng")
        rawimg.make_test_dng(plain)
        d = rawimg.load_raw(plain, rawimg.RawSettings())
        assert abs(d.raw_info["as_shot_temp"] - 6504) < 150 and abs(d.raw_info["as_shot_tint"] - 10) < 6
        # custom WB at D65 keeps grey neutral; 3200 K makes it blue
        g = rawimg.load_raw(plain, rawimg.RawSettings(white_balance="custom", temperature=6504, tint=10)).hdr
        grey = g[20:28, 8:24].reshape(-1, 3).mean(0)
        assert np.ptp(grey) / grey.mean() < 0.04, grey
        b = rawimg.load_raw(plain, rawimg.RawSettings(white_balance="custom", temperature=3200, tint=0)).hdr
        bgrey = b[20:28, 8:24].reshape(-1, 3).mean(0)
        assert bgrey[2] > 1.3 * bgrey[0], bgrey


if __name__ == "__main__":
    n = 0
    for k, f in list(globals().items()):
        if k.startswith("test_") and callable(f):
            f()
            n += 1
    print(f"{n} review-fix tests passed")
