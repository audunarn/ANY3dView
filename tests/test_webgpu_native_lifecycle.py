"""Native canvases must retire from rendercanvas before Qt deletes them."""
import os
import pytest

if os.environ.get('ANY3DVIEW_TEST_WEBGPU')!='1':
    pytest.skip('enable WebGPU checks explicitly',allow_module_level=True)

from PySide6.QtCore import QCoreApplication,QEvent
from PySide6.QtWidgets import QApplication
from any3dview.qt_webgpu import QtWebGPUViewer


def _active_canvases(loop):
    # rendercanvas 3 removes closed canvases eagerly and removed this flag.
    from inspect import signature
    if "close_closed" in signature(loop.get_canvases).parameters:
        return loop.get_canvases(close_closed=True)
    return loop.get_canvases()


@pytest.fixture
def native_app():
    app = QApplication.instance() or QApplication([])
    if app.platformName() in ("offscreen", "minimal", "minimalegl"):
        pytest.skip("native lifecycle requires an OS window")
    return app


@pytest.mark.parametrize("platform", ["offscreen", "minimal", "minimalegl"])
def test_virtual_window_keeps_bitmap_webgpu_canvas(monkeypatch, platform):
    from PySide6.QtGui import QGuiApplication
    from any3dview.errors import GPUUnavailableError
    app = QApplication.instance() or QApplication([])
    viewer = QtWebGPUViewer(width=160, height=120)
    original = viewer.surface
    try:
        with monkeypatch.context() as patch:
            patch.setattr(QGuiApplication, "platformName", staticmethod(lambda: platform))
            with pytest.raises(GPUUnavailableError, match=f"Qt {platform} has no native"):
                viewer.set_present_method("native")
        assert viewer.surface is original
        assert viewer.renderer_diagnostics["present_method"] == "bitmap"
        assert viewer.capture_image(160, 120) is not None
    finally:
        viewer.destroy()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        app.processEvents()


@pytest.mark.parametrize('route',['replace','destroy'])
def test_native_canvas_closed_before_qt_deletion(route, native_app):
    from rendercanvas.qt import loop
    from shiboken6 import isValid
    app=native_app
    viewer=QtWebGPUViewer(width=160,height=120)
    try:
        # Keep the widget unexposed: this checks lifecycle without native swaps.
        viewer.set_present_method('native')
        surface=viewer.surface
        assert not surface.get_closed()
        assert surface in loop.get_canvases()
        if route=='replace':viewer.set_present_method('bitmap')
        else:viewer.destroy()
        assert surface.get_closed()
        assert surface not in _active_canvases(loop)
        surface.release()  # Cleanup is idempotent.
        QCoreApplication.sendPostedEvents(None,QEvent.DeferredDelete)
        assert not isValid(surface)
        assert surface not in _active_canvases(loop)
        surface.close()  # Same operation rendercanvas performs during shutdown.
    finally:
        viewer.destroy()
        QCoreApplication.sendPostedEvents(None,QEvent.DeferredDelete)
        app.processEvents()


def test_failed_native_initialization_closes_registered_canvas(monkeypatch, native_app):
    from rendercanvas.qt import loop
    from rendercanvas.contexts.wgpucontext import WgpuContextToScreen
    from any3dview.errors import GPUUnavailableError
    app=native_app
    viewer=QtWebGPUViewer(width=160,height=120)
    original=viewer.surface
    before=set(_active_canvases(loop))
    def fail(*args,**kwargs):raise RuntimeError('injected configure failure')
    monkeypatch.setattr(WgpuContextToScreen,'configure',fail)
    try:
        with pytest.raises(GPUUnavailableError,match='injected configure failure'):
            viewer.set_present_method('native')
        assert viewer.surface is original
        assert set(_active_canvases(loop))==before
        QCoreApplication.sendPostedEvents(None,QEvent.DeferredDelete)
        assert set(_active_canvases(loop))==before
    finally:
        viewer.destroy()
        QCoreApplication.sendPostedEvents(None,QEvent.DeferredDelete)
        app.processEvents()
