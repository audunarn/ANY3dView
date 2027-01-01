"""Selection drag overlay reuses the retained Qt software scene (headless, offscreen)."""
import os
from types import SimpleNamespace

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication

from any3dview import qt
from any3dview.retained_viewer import RetainedViewer
from any3dview.selection import SelectionTool

WHITE = (255, 255, 255)
W, H = 200, 150


def _mouse(kind, x, y, button, buttons, modifiers=Qt.NoModifier):
    point = QPointF(x, y)
    return QMouseEvent(kind, point, point, button, buttons, modifiers)


@pytest.fixture(params=[1.0, 2.0], ids=["dpr1", "dpr2"])
def drag_viewer(request, monkeypatch):
    if not os.environ.get("QT_QPA_PLATFORM") and not os.environ.get("DISPLAY"):
        monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    viewer = qt.QtViewer(backend="software", width=W, height=H, bg="white",
                         interaction_profile="commercial")
    viewer.update_selection_config(click_on_press=False)
    viewer.resize(W, H)
    viewer.surface.resize(W, H)
    ratio = request.param
    if ratio != 1.0:  # exercise a >1 scale without touching Qt platform settings
        viewer.surface.devicePixelRatioF = lambda: ratio
        viewer.redraw()
    calls = []
    original = viewer._paint_software

    def counted(painter, **options):
        calls.append(options)
        return original(painter, **options)

    viewer._paint_software = counted
    viewer.calls = calls
    yield viewer
    viewer.destroy()
    app.processEvents()


def _grab(viewer):
    return viewer.surface.grab().toImage()


def _rgb(image, x, y):
    color = image.pixelColor(x, y)
    return color.red(), color.green(), color.blue()


def _press(viewer, x, y):
    viewer.surface.mousePressEvent(
        _mouse(QEvent.MouseButtonPress, x, y, Qt.LeftButton, Qt.LeftButton))


def _move(viewer, x, y):
    viewer.surface.mouseMoveEvent(
        _mouse(QEvent.MouseMove, x, y, Qt.NoButton, Qt.LeftButton))


def _box_tool():
    return next(tool for tool in SelectionTool
                if tool not in (SelectionTool.SINGLE, SelectionTool.LASSO))


def test_qt_drag_uses_modifiers_from_button_press(drag_viewer):
    viewer = drag_viewer
    events = []
    viewer.set_selection_callback(events.append)
    viewer.update_selection_config(tool=SelectionTool.BOX)
    for flags, operation in (
        (Qt.NoModifier, "replace"),
        (Qt.ShiftModifier, "add"),
        (Qt.ControlModifier, "toggle"),
        (Qt.AltModifier, "remove"),
        (Qt.AltModifier | Qt.ControlModifier, "remove"),
    ):
        viewer.surface.mousePressEvent(
            _mouse(QEvent.MouseButtonPress, 10, 10, Qt.LeftButton, Qt.LeftButton, flags))
        _move(viewer, 90, 80)
        viewer.surface.mouseReleaseEvent(
            _mouse(QEvent.MouseButtonRelease, 90, 80, Qt.LeftButton, Qt.NoButton))
        assert len(events) == 1
        event = events.pop()
        assert event.gesture.value == "window" and event.operation.value == operation


def test_box_moves_reuse_scene_and_marquee_follows_without_trail(drag_viewer):
    viewer = drag_viewer
    viewer.update_selection_config(tool=_box_tool())
    before = _grab(viewer)
    assert viewer.calls and all(call == {} for call in viewer.calls)
    warm = len(viewer.calls)
    revision = viewer._software_revision
    _press(viewer, 20, 20)
    _move(viewer, 120, 100)          # the very first move: zero scene paints
    first = _grab(viewer)
    assert first != before           # the marquee really changed the capture
    assert len(viewer.calls) == warm
    for x, y in ((100, 90), (60, 50), (40, 40)):
        _move(viewer, x, y)
        image = _grab(viewer)
    assert len(viewer.calls) == warm  # no scene rasterization per move
    assert viewer._software_revision == revision
    assert image != first and image != before
    assert _rgb(image, 30, 30) != _rgb(before, 30, 30)    # inside the current marquee
    assert _rgb(image, 110, 90) == _rgb(before, 110, 90)  # previously covered: no stale trail
    assert viewer._hud.painter is None


def test_lasso_moves_reuse_scene_and_draw_current_path(drag_viewer):
    viewer = drag_viewer
    viewer.update_selection_config(tool=SelectionTool.LASSO)
    before = _grab(viewer)
    warm = len(viewer.calls)
    _press(viewer, 20, 20)
    _move(viewer, 100, 20)
    first = _grab(viewer)
    assert first != before and len(viewer.calls) == warm
    _move(viewer, 100, 100)
    image = _grab(viewer)
    assert len(viewer.calls) == warm
    assert image != first  # the new lasso segment is on screen
    assert _rgb(image, 100, 60) != _rgb(before, 100, 60)
    assert viewer._hud.painter is None


def test_gizmo_baked_frame_is_rebuilt_once_then_reused(drag_viewer):
    viewer = drag_viewer
    viewer.update_selection_config(tool=_box_tool())
    _grab(viewer)
    viewer._section_gizmo = SimpleNamespace(
        draw=lambda hud: None, press=lambda e: False,
        motion=lambda e: False, release=lambda: False)
    viewer.redraw()
    _grab(viewer)
    count = len(viewer.calls)
    _press(viewer, 20, 20)
    _move(viewer, 100, 80)
    _grab(viewer)
    assert len(viewer.calls) == count + 1
    assert viewer.calls[-1] == {"gesture": False}
    _move(viewer, 120, 90)
    _grab(viewer)
    assert len(viewer.calls) == count + 1


def test_hud_painter_is_cleared_when_hud_render_fails(drag_viewer):
    from PySide6.QtGui import QImage, QPainter
    viewer = drag_viewer

    def boom(*args, **kwargs):
        raise RuntimeError("hud failed")

    viewer._render_hud = boom
    image = QImage(W, H, QImage.Format_RGBA8888)
    painter = QPainter(image)
    try:
        with pytest.raises(RuntimeError, match="hud failed"):
            qt.QtViewer._paint_software(viewer, painter)
    finally:
        if painter.isActive():
            painter.end()
    assert viewer._hud.painter is None


def test_real_invalidations_during_drag_still_rasterize(drag_viewer):
    viewer = drag_viewer
    viewer.update_selection_config(tool=_box_tool())
    _grab(viewer)
    _press(viewer, 20, 20)
    _move(viewer, 100, 80)
    _grab(viewer)
    count = len(viewer.calls)
    viewer.redraw()  # any non-drag invalidation (selection, geometry, ...)
    _grab(viewer)
    assert len(viewer.calls) == count + 1
    viewer.camera.orbit(.1, 0)  # camera edit without redraw
    _grab(viewer)
    assert len(viewer.calls) == count + 2
    viewer.bg = "#eeeeee"
    _grab(viewer)
    assert len(viewer.calls) == count + 3
    viewer.surface.resize(W + 20, H)  # surface change
    _grab(viewer)
    assert len(viewer.calls) == count + 4


@pytest.mark.parametrize("end", ["release", "escape"])
def test_drag_end_redraws_scene_and_removes_marquee(drag_viewer, end):
    viewer = drag_viewer
    viewer.update_selection_config(tool=_box_tool())
    before = _grab(viewer)
    _press(viewer, 20, 20)
    _move(viewer, 100, 80)
    active = _grab(viewer)
    assert active != before  # proof the active capture contains the marquee
    count = len(viewer.calls)
    if end == "release":
        viewer.surface.mouseReleaseEvent(
            _mouse(QEvent.MouseButtonRelease, 100, 80, Qt.LeftButton, Qt.NoButton))
    else:
        viewer._cancel_interaction()
    image = _grab(viewer)
    assert len(viewer.calls) == count + 1
    assert viewer.calls[-1] == {}  # plain, exact non-drag paint
    # Whole-capture comparison: axes/HUD pixels are identical before and after.
    assert image == before
    assert image != active


def test_suspended_and_closed_drag_repaint_is_not_requested(drag_viewer):
    viewer = drag_viewer
    updates = []
    viewer.surface.update = lambda *args: updates.append(1)
    viewer._suspend_redraw = True
    viewer._redraw_selection_drag()
    viewer._suspend_redraw = False
    viewer._closed = True
    viewer._redraw_selection_drag()
    viewer._closed = False
    assert updates == []
    viewer._redraw_selection_drag()
    assert updates == [1]


def test_hud_split_preserves_order_and_default_is_unchanged(drag_viewer):
    viewer = drag_viewer
    ops = []

    class Recorder:
        uploads = 0

        def __getattr__(self, name):
            return lambda *a, **k: ops.append(name)

        def text_size(self, *a, **k):
            return (1.0, 1.0)

    viewer._hud = Recorder()
    viewer._section_gizmo = SimpleNamespace(draw=lambda hud: ops.append("gizmo"))
    viewer._selection_press, viewer._selection_current = (10, 10), (60, 50)
    viewer._selection_dragging = True
    viewer.update_selection_config(tool=_box_tool())
    size = viewer.viewport_size

    def run(call):
        ops.clear()
        call()
        return [op for op in ops if op not in ("begin", "render")]

    full = run(lambda: viewer._render_hud(size))
    scene = run(lambda: viewer._render_hud(size, gesture=False))
    gesture = run(lambda: viewer._render_gesture_hud(size))
    assert gesture == ["rectangle", "gizmo"]  # marquee, then gizmo
    assert full == scene + gesture


def test_default_and_unretained_surface_hooks_keep_exact_redraw():
    calls = []
    RetainedViewer._redraw_selection_drag(SimpleNamespace(redraw=lambda: calls.append("r")))
    assert calls == ["r"]
    host = SimpleNamespace(_closed=False, _suspend_redraw=False,
                           surface=SimpleNamespace(update=lambda: calls.append("u")),
                           redraw=lambda: calls.append("redraw"))
    qt.QtViewer._redraw_selection_drag(host)
    assert calls == ["r", "redraw"]


def test_webgpu_bitmap_surface_repaints_without_new_revision():
    pytest.importorskip("any3dview.qt_webgpu")
    from any3dview.qt_webgpu import _BitmapSurface
    updates = []
    host = SimpleNamespace(_closed=False, _suspend_redraw=False, _software_revision=7,
                           surface=SimpleNamespace(
                               retains_scene_for_gesture=_BitmapSurface.retains_scene_for_gesture,
                               update=lambda: updates.append(1)),
                           redraw=lambda: pytest.fail("scene revision must not change"))
    qt.QtViewer._redraw_selection_drag(host)
    assert updates == [1] and host._software_revision == 7
