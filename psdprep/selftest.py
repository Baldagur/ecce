"""Headless self-test of the packaged app:  PSDPrep selftest [--log FILE]

Checks the PSD reader/writer, colour conversion, PNG/TIFF export, and drives
the window offscreen (load, layer tree, remove hidden, crop, aspect, preview,
export). Exit code 0 = everything passed."""
from __future__ import annotations

import os
import sys
import tempfile
import traceback

import numpy as np


class Report:
    def __init__(self):
        self.lines, self.failed = [], 0

    def step(self, name, fn):
        try:
            detail = fn()
            self.lines.append(f"PASS  {name}" + (f"  ({detail})" if detail else ""))
        except Exception:
            self.failed += 1
            self.lines.append(f"FAIL  {name}\n" + traceback.format_exc())

    def skip(self, name, why):
        self.lines.append(f"SKIP  {name}  ({why})")


def _profile():
    from . import ops
    found = ops.find_cmyk_profiles()
    return found[0] if found else (None, None)


def _roundtrip(tmp):
    from .fixtures import make_doc
    from .psdfile import read_psd, write_psd
    for depth in (8, 16):
        a = make_doc(depth)
        p = os.path.join(tmp, f"rt{depth}.psd")
        write_psd(a, p)
        b = read_psd(p)
        assert [L.name for L in a.layers] == [L.name for L in b.layers]
        for la, lb in zip(a.layers, b.layers):
            for k, v in la.channels.items():
                assert np.array_equal(v, lb.channels[k]), (depth, la.name, k)
    return "8 and 16-bit layers identical after save + reopen"


def _pipeline(tmp):
    from .fixtures import make_doc
    from .pipeline import Settings, process
    from .psdfile import read_psd
    path, desc = _profile()
    out = []
    for depth in (8, 16):
        d = make_doc(depth)
        s = Settings(remove={0}, crop=(10, 10, 300, 180), cmyk_profile=path,
                     out_psd=os.path.join(tmp, f"o{depth}.psd"),
                     out_flat=os.path.join(tmp, f"o{depth}.tif" if depth == 16 else f"o{depth}.png"))
        process(d, s, log=lambda *a: None)
        o = read_psd(s.out_psd)
        assert (o.width, o.height, o.mode) == (300, 180, 3), (o.width, o.height, o.mode)
        assert o.merged_has_alpha and "Background" not in [L.name for L in o.layers]
        assert os.path.getsize(s.out_flat) > 1000
        out.append(f"{depth}-bit ok")
    if path:
        from . import check, ops
        d = make_doc(8)
        for target in ("srgb", "rec709"):
            conv = ops.ColorConverter(d.mode, 8, None, path, target=target)
            res = check.conversion_check(d, conv, 1)
            assert res.ok, res.message
        out.append(f"colour check ΔE95 {res.stats['p95']:.2f}")
    return ", ".join(out) + f"; CMYK profile: {desc or 'none found (simple formula)'}"


def _vector(tmp):
    from .artboards import find_artboards
    from .pipeline import Settings, export_artboards
    from .vector import load_vector, make_test_pdf, render_page
    src = os.path.join(tmp, "logo.ai")
    make_test_pdf(src)                       # PDF-compatible .ai = a PDF inside
    img = render_page(src, 0, dpi=144)
    assert img.shape == (200, 400, 4), img.shape
    assert img[0, 0, 3] == 0 and tuple(img[100, 100]) == (255, 0, 0, 255)
    half = render_page(src, 1, long_side=50)[25, 25]
    assert half[2] == 255 and 120 < half[3] < 135, half
    doc = load_vector(src, long_side=1000)
    boards = find_artboards(doc)
    assert [b.rect[2:] for b in boards] == [(1000, 500), (1000, 1000)]
    res = export_artboards(doc, Settings(source_path=src), boards,
                           os.path.join(tmp, "logo_cleanup_v1"), False, ".png", log=lambda *a: None)
    assert len(res["written"]) == 2
    return "Illustrator/PDF render with alpha, 2 artboards exported"


def _raw(tmp):
    from .pipeline import Settings, process
    from . import rawimg
    dng = os.path.join(tmp, "plate.dng")
    rawimg.make_test_dng(dng)
    doc = rawimg.load_raw(dng, rawimg.RawSettings())
    grey = doc.hdr[20:28, 8:24].reshape(-1, 3).mean(0)
    assert np.ptp(grey) / grey.mean() < 0.05 and 0.12 < grey.mean() < 0.26, grey
    process(doc, Settings(convert=False, out_exr=os.path.join(tmp, "plate.exr"),
                          out_flat=os.path.join(tmp, "plate.png")), log=lambda *a: None)
    assert os.path.getsize(os.path.join(tmp, "plate.exr")) > 0
    note = f"Bayer DNG grey {grey.mean():.3f}, EXR+PNG written"
    hdr = os.path.join(tmp, "hdr.dng")
    rawimg.make_test_hdr_dng(hdr)
    try:
        h = rawimg.load_raw(hdr, rawimg.RawSettings()).hdr
        note += f"; float DNG ratio {h[24, 56].mean() / max(h[24, 8].mean(), 1e-9):.1f}/16"
    except rawimg.RawError as e:
        note += f"; float DNG unsupported ({str(e)[:60]})"
    import rawpy
    return note + f"; LibRaw {'.'.join(map(str, rawpy.libraw_version))}"


def _gui(tmp):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from .fixtures import make_doc
    from .psdfile import write_psd, read_psd
    from . import gui
    from .pipeline import process  # noqa: F401

    src = os.path.join(tmp, "gui_in.psd")
    write_psd(make_doc(8), src)
    app = gui.QtWidgets.QApplication.instance() or gui.QtWidgets.QApplication([])
    app.setWindowIcon(gui.app_icon())
    assert not app.windowIcon().isNull(), "app icon missing from the bundle"
    w = gui.MainWindow()
    w.show()
    import time
    w.txt_path.setText(' "' + src + '" \n')       # pasted path, quoted, with junk around it
    w._open_typed_path()                           # same as pressing Enter in the path box
    t0 = time.time()
    while (w.doc is None or w.thread is not None) and time.time() - t0 < 30:
        app.processEvents()
        time.sleep(0.01)
    assert w.doc is not None, "file did not load"
    app.processEvents()
    assert len(w.items) == 6, f"tree has {len(w.items)} items"
    assert w.cmb_target.currentData() is not None, "CMYK file should default to a conversion"
    assert w.view.pix.pixmap().width() > 0, "empty preview"
    hidden_in_file = {i for i, L in enumerate(w.doc.layers) if not L.visible and not L.is_divider}
    w.show_all()
    assert all(v for v in w._visibility().values())
    w.hide_all()
    assert not any(w._visibility().values())
    w.items[next(iter(w.items))].setCheckState(0, gui.UNCHECKED)
    w.reset_layers()
    assert {i for i, v in w._visibility().items() if not v} == hidden_in_file
    assert not w._removed()
    # multi-select: one eye click sets every selected layer; buttons too
    items = [w.items[i] for i in sorted(w.items)][:3]
    w.tree.clearSelection()
    for it in items:
        it.setSelected(True)
    items[0].setCheckState(1, gui.UNCHECKED)
    assert all(it.checkState(1) == gui.UNCHECKED for it in items), "multi-hide failed"
    w._set_selected(1, True)
    assert all(it.checkState(1) == gui.CHECKED for it in items), "show selected failed"
    w.tree.clearSelection()
    w.reset_layers()
    w.remove_hidden()
    removed = {w.doc.layers[i].name for i in w._removed()}
    assert removed == {"Hidden"}, removed
    w.cmb_aspect.setCurrentIndex([n for n, _ in gui.ASPECTS].index("16:9"))
    app.processEvents()
    x, y, cw, ch = w.view.crop
    assert abs(cw / ch - 16 / 9) < 0.02, w.view.crop
    w.spins[0].setValue(5)
    app.processEvents()
    assert w.view.crop[0] == 5
    w.cmb_target.setCurrentIndex(w.cmb_target.findData("srgb"))
    w.refresh_preview()
    app.processEvents()

    def wait(limit=60):
        t0 = time.time()
        while w.thread is not None and time.time() - t0 < limit:
            app.processEvents()
            time.sleep(0.01)
        app.processEvents()

    # colour check: measured report, highlight overlay, pixel probe
    w.check_conversion()
    wait()
    msg = w.lbl_check.text()
    assert "ΔE2000" in msg or "no colour profile" in msg, msg
    if w.chk_highlight.isEnabled():
        w.chk_highlight.setChecked(True)
        app.processEvents()
    w._probe(60, 60)
    assert "CMYK" in w.statusBar().currentMessage(), w.statusBar().currentMessage()

    before = open(src, "rb").read()
    # auto-named save next to the original: v1, then v2
    w.rad_auto.setChecked(True)
    w.txt_suffix.setText("cleanup")
    w.cmb_fmt.setCurrentText("PNG")
    w.export(psd=True, flat=True)
    wait()
    w.export(psd=True, flat=False)
    wait()
    made = sorted(f for f in os.listdir(tmp) if f.startswith("gui_in_cleanup"))
    assert made == ["gui_in_cleanup_v1_sRGB.png", "gui_in_cleanup_v1_sRGB.psd",
                    "gui_in_cleanup_v2_sRGB.psd"], made
    o = read_psd(os.path.join(tmp, "gui_in_cleanup_v1_sRGB.psd"))
    assert w.chk_nuke.isChecked() and not any(L.is_group or L.clipping or not L.visible
                                              for L in o.layers), "PSD not Nuke-friendly"
    assert (o.width, o.height) == (w.view.crop[2], w.view.crop[3])
    assert "v3" in w.lbl_next.text(), w.lbl_next.text()
    assert open(src, "rb").read() == before, "original changed"
    # Rec.709 into another folder with a custom name
    out = os.path.join(tmp, "deliveries")
    os.makedirs(out)
    w.cmb_target.setCurrentIndex(w.cmb_target.findData("rec709"))
    w.rad_custom.setChecked(True)
    w.txt_folder.setText(out)
    w.txt_name.setText("client logo")
    w.export(psd=False, flat=True)
    wait()
    assert os.listdir(out) == ["client_logo_v1_Rec709.png"], os.listdir(out)
    w.rad_auto.setChecked(True)
    w.cmb_target.setCurrentIndex(w.cmb_target.findData("srgb"))
    assert w.orig["mode"].text().find("CMYK") >= 0

    # artboards: list, reorder, export each one
    from .fixtures import make_artboard_doc
    bsrc = os.path.join(tmp, "boards.psd")
    write_psd(make_artboard_doc(), bsrc)
    cb = gui.QtWidgets.QApplication.clipboard()
    cb.setText("file://" + bsrc)                 # as a file manager would copy it
    app.processEvents()
    if cb.text():                                # offscreen clipboard available
        assert w._path_from_clipboard() == bsrc, w._path_from_clipboard()
    w.open(bsrc)
    wait()
    assert w.cmb_target.currentData() is None, "RGB file should default to No conversion"
    assert w.grp_boards.isVisibleTo(w) and w.lst_boards.count() == 3
    w._order_boards("position")
    names = [w.lst_boards.item(i).text().split("  ")[0] for i in range(3)]
    assert names == ["Square", "Banner", "Small"], names
    w.lst_boards.setCurrentRow(1)
    assert w.view.hl.isVisible()
    w.lst_boards.item(2).setCheckState(gui.UNCHECKED)       # skip "Small"
    w.export_boards()
    wait()
    made = sorted(f for f in os.listdir(tmp) if f.startswith("boards_cleanup"))
    assert made == ["boards_cleanup_v1_01_Square_RGB.png", "boards_cleanup_v1_01_Square_RGB.psd",
                    "boards_cleanup_v1_02_Banner_RGB.png", "boards_cleanup_v1_02_Banner_RGB.psd"], made
    # Illustrator file through the window (resolution dialog bypassed)
    try:
        import pypdfium2  # noqa: F401
        from .vector import make_test_pdf
        ai = os.path.join(tmp, "gui_logo.ai")
        make_test_pdf(ai)
        w._open_vector(ai, dpi=144)
        wait()
        assert w.doc.source_kind == "vector" and w.lst_boards.count() == 2
        assert w.cmb_target.currentData() is None, "non-CMYK file should default to No conversion"
        assert not w.act_psd.isEnabled() and w.act_flat.isEnabled()
        w.export_boards()
        wait()
        made_ai = sorted(f for f in os.listdir(tmp) if f.startswith("gui_logo_cleanup"))
        assert made_ai == ["gui_logo_cleanup_v1_01_Artboard_1_RGB.png",
                           "gui_logo_cleanup_v1_02_Artboard_2_RGB.png"], made_ai
    except ImportError:
        pass
    # camera raw through the window: develop, export EXR + PNG
    try:
        import rawpy  # noqa: F401
        from . import rawimg
        dng = os.path.join(tmp, "gui_plate.dng")
        rawimg.make_test_dng(dng)
        w._open_raw(dng, {"white_balance": "as_shot", "exposure": 0.5,
                          "highlights": "clip", "demosaic": "quality"})
        wait()
        assert w.doc.source_kind == "raw" and w.doc.hdr is not None
        assert not w.act_psd.isEnabled() and w.act_rerender.isVisible()
        w.cmb_fmt.setCurrentText("EXR + PNG")
        w.export(psd=False, flat=True)
        wait()
        made_raw = sorted(f for f in os.listdir(tmp) if f.startswith("gui_plate_cleanup"))
        assert made_raw == ["gui_plate_cleanup_v1_ACEScg.exr", "gui_plate_cleanup_v1_RGB.png"] or \
            made_raw == ["gui_plate_cleanup_v1_ACEScg.exr", "gui_plate_cleanup_v1_sRGB.png"], made_raw
        # a DNG with recommendations: opens with them, then everything is editable
        xmp = ('<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
               '<rdf:Description xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/" crs:Exposure2012="+0.50" '
               'crs:WhiteBalance="Custom" crs:Temperature="5600" crs:Tint="+10"/></rdf:RDF></x:xmpmeta>')
        rec = os.path.join(tmp, "gui_rec.dng")
        rawimg.make_test_dng(rec, baseline_ev=0.35, default_crop=(4, 2, 56, 44), xmp=xmp)
        w._open_raw(rec)
        wait()
        assert w.grp_dev.isVisibleTo(w)
        assert abs(w.spn_ev.value() - 0.85) < 1e-6, w.spn_ev.value()
        assert w.cmb_wb.currentData() == "custom" and w.spn_temp.value() == 5600
        assert w.view.crop == (4, 2, 56, 44), w.view.crop
        assert "File recommends" in w.lbl_rec.text()
        before = int(w.doc.layers[0].channels[1][24, 10])
        w.spn_ev.setValue(1.85)
        w._ev_timer.stop()
        w._raw_reexpose()
        wait()
        assert w.doc.raw_settings["exposure"] == 1.85 and int(w.doc.layers[0].channels[1][24, 10]) > before
        w.cmb_wb.setCurrentIndex(w.cmb_wb.findData("as_shot"))
        w._dev_timer.stop()
        w._raw_redevelop()
        wait()
        assert w.doc.raw_settings["white_balance"] == "as_shot"
        assert w.doc.raw_settings["exposure"] == 1.85 and w.view.crop == (4, 2, 56, 44)
        w._raw_reset()
        wait()
        assert w.doc.raw_settings["white_balance"] == "custom" and abs(w.spn_ev.value() - 0.85) < 1e-6
    except ImportError:
        pass
    w.close()
    app.processEvents()
    return f"window ok; auto-named v1/v2; {len(made)} artboard files"


def run(log_path=None) -> int:
    from . import __version__
    from .version import BUILD
    r = Report()
    r.lines.append(f"PSD Prep {__version__} ({BUILD}) self-test, Python {sys.version.split()[0]}")
    with tempfile.TemporaryDirectory() as tmp:
        r.step("PSD read/write", lambda: _roundtrip(tmp))
        r.step("Edit + convert + export", lambda: _pipeline(tmp))
        try:
            import rawpy  # noqa: F401
            r.step("Camera raw / DNG", lambda: _raw(tmp))
        except ImportError:
            r.skip("Camera raw / DNG", "rawpy not installed")
        try:
            import pypdfium2  # noqa: F401
            r.step("Illustrator / PDF", lambda: _vector(tmp))
        except ImportError:
            r.skip("Illustrator / PDF", "pypdfium2 not installed")
        try:
            import PySide6  # noqa: F401
            r.step("Window (offscreen)", lambda: _gui(tmp))
        except ImportError:
            r.skip("Window (offscreen)", "PySide6 not installed")
    r.lines.append("RESULT: " + ("all passed" if not r.failed else f"{r.failed} failed"))
    text = "\n".join(r.lines)
    print(text)
    if log_path:
        with open(log_path, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    return 1 if r.failed else 0
