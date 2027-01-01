"""Optional Qt hosts for the shared retained viewer, imported only on request."""
from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path
from threading import Lock
from types import SimpleNamespace

import numpy as np
from PySide6.QtCore import QCoreApplication, QEvent, QObject, QPointF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QOpenGLContext, QPen, QPolygonF, QSurfaceFormat
from PySide6.QtWidgets import QWidget, QVBoxLayout
from PySide6.QtOpenGLWidgets import QOpenGLWidget

from .core import Point3D, parse_color, _interpolate_thickness_color
from .appearance import scalar_color,scalar_line_pieces
from .errors import FaceColorUpdateError, GPUUnavailableError
from .retained_viewer import RetainedViewer, GPU_CAPABILITIES, _FrameProjection, _surface_outline_loops


_UPDATE_EVENT_TYPE = QEvent.Type(QEvent.registerEventType())

# Upper bound on retained software preparations; the oldest entries are
# evicted first so the cache cannot grow with transient scenes.
_SOFTWARE_PREP_LIMIT = 1024


class _UpdateEvent(QEvent):
    """Owner-thread wakeup posted by the shared scheduler's notifier."""

    def __init__(self):
        super().__init__(_UPDATE_EVENT_TYPE)


class _UpdateNotifier(QObject):
    """Drain queued viewer updates when the scheduler posts a wakeup.

    The scheduler invokes its notifier hook from any thread; postEvent is
    Qt's thread-safe handoff and delivers customEvent on the owner thread.
    """

    def __init__(self, owner, parent=None):
        super().__init__(parent)
        self._owner = owner
        # Coalescing flag: many submissions before the owner thread runs
        # its event loop produce one wakeup, and the flag is only cleared
        # when processing starts, so work submitted during a drain still
        # posts a fresh wakeup.  The lock makes the flag safe from any
        # submitting thread.
        self._pending = False
        self._wake_lock = Lock()

    def wake(self):
        with self._wake_lock:
            if self._pending:
                return
            self._pending = True
        try:
            QCoreApplication.postEvent(self, _UpdateEvent())
        except Exception:
            # A failed post must not leave the coalescing flag stuck:
            # the next successful submission has to be able to retry.
            with self._wake_lock:
                self._pending = False
            raise

    def customEvent(self, event):
        if event.type() is not _UPDATE_EVENT_TYPE:
            return
        with self._wake_lock:
            self._pending = False
        owner = self._owner
        if owner._closed:
            return
        owner._poll_updates()


# Most admitted triangles the packed outline fast path converts; larger
# batches go to the generic algorithm before any array is allocated, which
# bounds the transient copies (a few int64 arrays of at most this length).
_PACKED_OUTLINE_MAX_TRIANGLES = 131072


def _packed_outline_loops(mesh, triangles, groups=None, vertex_ids=None):
    """Exact fast path of ``_surface_outline_loops`` for regular batches, else None.

    Admits only the production shape: ``triangles`` is a list of 1..cap
    Python ints (``_PACKED_OUTLINE_MAX_TRIANGLES``), ``mesh.triangles`` is a
    plain uint32 ndarray of shape (n, 3) and the mapping (``groups`` or
    ``mesh.triangle_to_element``), when present, is a plain 1-D integral
    ndarray of length n. Subclasses and other types are never converted.

    Recognises only (a) consecutive quad-fan pairs (b,b+1,b+2),(b,b+2,b+3)
    sharing one group, each pair in its own group, whose generic loop is
    (b,b+1,b+2,b+3); and (b) triangles of distinct vertices, each in its own
    group, whose generic loop is the sorted vertex triple. Any doubt returns
    None and the caller uses the generic algorithm.
    """
    if vertex_ids is not None:
        return None
    # Admission is checked on the cheap Python inputs first, so nothing large
    # is allocated for oversized, malformed or custom inputs.
    if (type(triangles) is not list
            or not (0 < len(triangles) <= _PACKED_OUTLINE_MAX_TRIANGLES)
            or not all(type(slot) is int for slot in triangles)):
        return None
    table = mesh.triangles
    if (type(table) is not np.ndarray or table.dtype != np.uint32
            or table.ndim != 2 or table.shape[1] != 3):
        return None
    count = len(table)
    if min(triangles) < 0 or max(triangles) >= count:
        return None
    mapping = groups if groups is not None else mesh.triangle_to_element
    if mapping is not None and (type(mapping) is not np.ndarray or mapping.ndim != 1
                                or mapping.dtype.kind not in "iu" or len(mapping) != count):
        return None
    admitted = np.array(triangles, dtype=np.int64)
    owner = admitted if mapping is None else mapping[admitted]
    corners = table[admitted].astype(np.int64)
    if len(admitted) % 2 == 0:
        first, second = corners[0::2], corners[1::2]
        base = first[:, 0]
        pair_owner = owner[0::2]
        if ((owner[1::2] == pair_owner).all()
                and (first[:, 1] == base + 1).all() and (first[:, 2] == base + 2).all()
                and (second[:, 0] == base).all() and (second[:, 1] == base + 2).all()
                and (second[:, 2] == base + 3).all()
                and np.unique(pair_owner).size == len(pair_owner)):
            return tuple(map(tuple, (base[:, None] + np.arange(4)).tolist()))
    if ((corners[:, 0] != corners[:, 1]).all() and (corners[:, 1] != corners[:, 2]).all()
            and (corners[:, 0] != corners[:, 2]).all()
            and np.unique(owner).size == len(owner)):
        return tuple(map(tuple, np.sort(corners, axis=1).tolist()))
    return None


class _SoftwareChunkPrep:
    """Camera-invariant retained preparation for one software mesh chunk.

    Holds world-space geometry, per-triangle admission/colors, clipped
    line segments and point admission produced by the same loops the
    uncached painter ran; projection, depth ordering and submission stay
    per-frame so cached and direct paints produce identical pixels.
    """

    __slots__ = ("handle", "signature", "world", "triangles", "colors",
                 "section_polygons", "line_segments", "line_selected",
                 "points", "point_selected", "outline_loops", "field_lines")

    def __init__(self, handle, signature, world, triangles, colors,
                 section_polygons, line_segments, line_selected,
                 points, point_selected):
        self.handle = handle
        self.signature = signature
        self.world = world
        self.triangles = triangles
        self.colors = colors
        self.section_polygons = section_polygons
        self.line_segments = line_segments
        self.line_selected = line_selected
        self.points = points
        self.point_selected = point_selected
        self.outline_loops = ()
        # Lines coloured by a node field: (starts, ends, points that give the
        # depth, whether a piece begins / ends its line, colours, triangle and
        # piece indices of the surfaces the pieces lie on), or None when the
        # chunk has no such lines.
        self.field_lines = None


# Position of the per-face colour tuple in ``_software_prep_signature``.
_FACE_COLOR_SLOT = 8


class _QtGLLoader:
    """Resolve functions through the widget's current Qt context, including EGL."""
    def __init__(self, context):
        self.context = context

    def load_opengl_function(self, name):
        pointer = self.context.getProcAddress(name.encode("ascii"))
        return int(pointer) if pointer else 0

    def __enter__(self):
        pass

    def __exit__(self, *args):
        pass

    def release(self):
        pass  # Qt owns the native context.


class _SoftwareResources:
    """Appearance and semantic masks for the Qt painter backend."""
    pick_dirty = True
    draw_calls = frame_count = geometry_uploads = 0

    def __init__(self):
        self.appearance = {}
        self.masks = {}
        self.chunk_masks = {}
        self.chunk_pickable = {}
        # Global diagnostic revision; preparation compares actual local masks
        # so highlighting one handle does not invalidate every other handle.
        self.mask_revision = 0

    def add_mesh(self, handle, **appearance):
        self.appearance[id(handle)] = appearance
        self.geometry_uploads += 1
        self.mask_revision += 1

    def update_face_colors(self, handle, face_colors, *, rgb=None):
        """Replace retained per-face colour strings; masks stay valid.

        The painter's retained preparation keys on the colour tuple and
        rebuilds only its colour list (see ``_software_chunk_prep``).
        """
        appearance = self.appearance.get(id(handle))
        if appearance is None:
            raise FaceColorUpdateError("mesh handle is not registered with this renderer")
        appearance["face_colors"] = tuple(face_colors)

    def remove_mesh(self, handle):
        self.appearance.pop(id(handle), None)
        self.masks.pop(id(handle), None)
        for key in tuple(self.chunk_masks):
            if key[0] == id(handle):
                self.chunk_masks.pop(key, None)
                self.chunk_pickable.pop(key, None)
        self.mask_revision += 1

    def set_mesh_opacity(self, handle, opacity):
        handle._check()
        appearance = self.appearance.get(id(handle))
        if appearance is None:
            raise ValueError("mesh handle does not belong to this renderer")
        appearance["opacity"] = opacity
        self.mask_revision += 1

    def set_mesh_style(self, handle, **values):
        handle._check()
        appearance = self.appearance.get(id(handle))
        if appearance is None:
            raise ValueError("mesh handle does not belong to this renderer")
        appearance.update(values)
        self.mask_revision += 1
        if "line_width" in values or ("opacity" in values and appearance.get("stipple")):
            self.pick_dirty = True

    def set_semantic_masks(self, handle, **masks):
        self.masks[id(handle)] = masks
        self.mask_revision += 1

    def set_highlighted_elements(self, handle, indices):
        self.masks.setdefault(id(handle), {})["highlighted_elements"] = indices
        self.mask_revision += 1

    def set_chunk_semantic_masks(self, handle, chunk_id, **masks):
        self.chunk_masks[id(handle), chunk_id] = masks
        self.mask_revision += 1

    def clear_chunk_semantic_masks(self, handle, chunk_id):
        self.chunk_masks.pop((id(handle), chunk_id), None)
        self.mask_revision += 1

    def set_chunk_pickable(self, handle, chunk_id, enabled):
        self.chunk_pickable[id(handle), chunk_id] = enabled
        self.mask_revision += 1

    def release(self):
        self.appearance.clear()
        self.masks.clear()
        self.chunk_masks.clear()
        self.chunk_pickable.clear()


class _PainterHud:
    """Painter implementation of the same overlay operations as the GPU HUD."""
    uploads = 0
    def __init__(self):self.painter=None;self.scale=1.0
    def begin(self,viewport,scale=1.0):self.uploads+=1;self.scale=float(scale)
    def render(self,target=None):pass
    def release(self):self.painter=None
    def quad(self,rect,color,alpha=1,**options):
        fill=QColor(color);fill.setAlphaF(alpha)
        self.painter.setPen(Qt.NoPen);self.painter.setBrush(fill)
        s=self.scale
        x0,y0,x1,y1=(value*s for value in rect)
        from PySide6.QtCore import QRectF
        self.painter.drawRect(QRectF(x0,y0,x1-x0,y1-y0))
    def line(self,start,end,color,width=1,**options):
        s=self.scale
        self.painter.setPen(QPen(QColor(color),width*s));self.painter.setBrush(Qt.NoBrush)
        self.painter.drawLine(QPointF(start[0]*s,start[1]*s),QPointF(end[0]*s,end[1]*s))
    def polyline(self,points,color,width=1,closed=False,**options):
        for a,b in zip(points,points[1:]):self.line(a,b,color,width)
        if closed and points:self.line(points[-1],points[0],color,width)
    def rectangle(self,rect,color,width=1,fill=None,fill_alpha=1,**options):
        if fill:self.quad(rect,fill,fill_alpha)
        x0,y0,x1,y1=rect
        self.polyline(((x0,y0),(x1,y0),(x1,y1),(x0,y1)),color,width,True)
    def circle(self,point,radius,color,width=1,**options):
        s=self.scale
        self.painter.setPen(QPen(QColor(color),width*s));self.painter.setBrush(Qt.NoBrush)
        self.painter.drawEllipse(QPointF(point[0]*s,point[1]*s),radius*s,radius*s)
    def text_size(self,text,font=('Segoe UI',9,'')):
        from PySide6.QtGui import QFontMetricsF
        qfont=QFont(font[0],max(1,round(font[1]*self.scale)));qfont.setBold('bold' in font[2])
        metrics=QFontMetricsF(qfont)
        return metrics.horizontalAdvance(str(text))/self.scale,metrics.height()/self.scale
    def text(self,point,text,color,font=("Segoe UI",10,""),anchor="nw",**options):
        s=self.scale
        qfont=QFont(font[0],max(1,round(font[1]*s)));qfont.setBold("bold" in font[2])
        self.painter.setFont(qfont);self.painter.setPen(QColor(color))
        metrics=self.painter.fontMetrics();x,y=point[0]*s,point[1]*s
        if "e" in anchor:x-=metrics.horizontalAdvance(str(text))
        elif "w" not in anchor:x-=metrics.horizontalAdvance(str(text))/2
        if "n" in anchor:y+=metrics.ascent()
        elif "s" not in anchor:y+=(metrics.ascent()-metrics.descent())/2
        self.painter.drawText(QPointF(x,y),str(text))


class _InputSurface:
    def focus_set(self):
        self.setFocus()

    def _event(self, event):
        p = event.position()
        ratio = self.devicePixelRatioF()
        return SimpleNamespace(x=round(p.x()*ratio), y=round(p.y()*ratio),
                               modifiers=event.modifiers())

    def mousePressEvent(self, event):
        self.owner._cancel_hover()
        self.setFocus()
        e = self._event(event)
        if event.button() == Qt.LeftButton:
            gizmo=getattr(self.owner,'_section_gizmo',None)
            if gizmo is not None and gizmo.press(e):event.accept();return
            self.owner._press_select(e)
        else:
            self.owner._press(e, "orbit" if event.button() == Qt.RightButton else "pan")
        event.accept()

    def mouseMoveEvent(self, event):
        e = self._event(event)
        gizmo=getattr(self.owner,'_section_gizmo',None)
        if gizmo is not None and gizmo.motion(e):event.accept();return
        if event.buttons() & Qt.LeftButton:
            self.owner._cancel_hover()
            self.owner._drag_select(e)
        elif event.buttons():
            self.owner._cancel_hover()
            self.owner._motion(e)
        elif self.owner.backend_name == "software":
            self.owner._queue_hover(e)
        else:
            # Hover is optional feedback: keep the latest event and
            # evaluate it at most once per bounded interval instead of
            # running a synchronous GPU pick per move. The timer is not
            # restarted by later moves, so sustained move bursts issue
            # at most one read per interval. Exact clicks bypass this
            # path and stale requests are canceled below.
            self.owner._queue_hover(e, 16, restart=False)
        event.accept()

    def mouseReleaseEvent(self, event):
        gizmo=getattr(self.owner,'_section_gizmo',None)
        if gizmo is not None and gizmo.release():event.accept();return
        if event.button() == Qt.LeftButton:
            self.owner._release_select(self._event(event))
        else:
            self.owner._release(self._event(event))
        event.accept()

    def wheelEvent(self, event):
        self.owner._cancel_hover()
        self.owner._wheel_zoom(event.angleDelta().y()/120)
        event.accept()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Escape:
            self.owner._cancel_interaction()
        else:
            super().keyPressEvent(event)

    def leaveEvent(self, event):
        self.owner._cancel_hover()
        super().leaveEvent(event)

    def hideEvent(self, event):
        self.owner._cancel_hover()
        super().hideEvent(event)

    def focusOutEvent(self, event):
        self.owner._cancel_hover()
        self.owner._cancel_interaction()
        super().focusOutEvent(event)


class _PaintSurface(_InputSurface, QWidget):
    # Repaints the selection gesture over its retained image, so a drag move
    # needs no new scene revision (see QtViewer._redraw_selection_drag).
    retains_scene_for_gesture = True

    def __init__(self, owner):
        super().__init__(owner)
        self.owner = owner
        self._cached_image = None
        self._cached_key = None
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)

    def paintEvent(self, event):
        owner = self.owner
        if owner._closed:
            return
        camera = owner.camera
        # External camera edits also invalidate the cache, even without an
        # explicit redraw. Logical size and DPR determine the raster target.
        # While a marquee/lasso is drawn it (and the gizmo drawn after it) is
        # painted over the cached image, so moving the pointer reuses the
        # rasterized scene.  The split is NOT part of the cache key: a plain
        # frame without a gizmo already equals the scene-only frame (no
        # marquee exists before the drag), so even the first move reuses it.
        # Only a frame that has the gizmo baked in is rebuilt once as a scene
        # frame when a gesture starts; the exact full frame returns afterwards.
        active = getattr(owner, "_gesture_hud_active", None)
        split = bool(active is not None and active())
        key = (owner._software_revision, self.width(), self.height(),
               self.devicePixelRatioF(), camera.position.to_tuple(),
               camera.target.to_tuple(), camera.world_up.to_tuple(),
               camera.fov, camera.near, camera.far, owner.bg)
        has_gizmo = getattr(owner, "_section_gizmo", None) is not None
        kind = getattr(self, "_cached_kind", None)
        if self._cached_image is None or key != self._cached_key:
            usable = False
        elif split:
            usable = kind == "scene" or (kind == "full" and not has_gizmo)
        else:
            usable = kind == "full"
        if not usable:
            kind = "scene" if split else "full"
            ratio = self.devicePixelRatioF()
            image = QImage(max(1,round(self.width()*ratio)),
                           max(1,round(self.height()*ratio)), QImage.Format_RGBA8888)
            image.setDevicePixelRatio(ratio)
            painter = QPainter(image)
            try:
                if split:
                    owner._paint_software(painter, gesture=False)
                else:
                    owner._paint_software(painter)
            finally:
                if painter.isActive():
                    painter.end()
            self._cached_image, self._cached_key = image, key
            self._cached_kind = kind
        painter = QPainter(self)
        try:
            painter.drawImage(QPointF(0,0), self._cached_image)
            if split:
                self._paint_gesture(painter)
        finally:
            if painter.isActive():
                painter.end()

    def _paint_gesture(self, painter):
        """Draw the marquee and gizmo over the cached scene (device-pixel HUD)."""
        owner = self.owner
        painter.save()
        try:
            painter.setRenderHint(QPainter.Antialiasing)
            ratio = self.devicePixelRatioF()
            painter.scale(1/ratio, 1/ratio)
            owner._hud.painter = painter
            owner._render_gesture_hud(owner.viewport_size)
        finally:
            owner._hud.painter = None
            painter.restore()


def _gl_surface_format():
    """Keep renderer requirements while honoring the application's swap policy."""
    fmt = QSurfaceFormat()
    fmt.setSwapInterval(QSurfaceFormat.defaultFormat().swapInterval())
    fmt.setVersion(3, 3)
    fmt.setProfile(QSurfaceFormat.CoreProfile)
    from .gpu.quality import msaa_samples
    samples = msaa_samples()
    if samples > 1:
        fmt.setSamples(samples)
    fmt.setDepthBufferSize(24)
    return fmt


def _capture_gl_info(context):
    """Cache identifying GL strings once, while the context is current."""
    try:
        info = context.info
        return {"vendor": str(info.get("GL_VENDOR", "")),
                "renderer": str(info.get("GL_RENDERER", "")),
                "version": str(info.get("GL_VERSION", ""))}
    except Exception:
        return {}


class _GLSurface(_InputSurface, QOpenGLWidget):
    def __init__(self, owner):
        super().__init__(owner)
        self.owner = owner
        self.error = None
        fmt = _gl_surface_format()
        self.setFormat(fmt)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)

    def initializeGL(self):
        self.error = None
        owner = self.owner
        owner._note_lifecycle("initialize_gl_attempts")
        try:
            context = self.context()
            prior = getattr(owner, "_gl_context", None)
            if prior is context and getattr(owner, "_renderer", None) is not None:
                if getattr(owner, "_gl_ready", False):
                    # Qt re-ran initializeGL on the same live context: the
                    # installed renderer/HUD are still owned and unreleased, so
                    # re-running the constructor path would only install
                    # unreleased replacements over them.
                    owner._note_lifecycle("initialize_gl_repeats")
                    return
                # A previous attempt on this same context failed after ownership
                # was assigned (replay or highlight initialization): partially
                # initialized resources must not be treated as a successful
                # repeat. Release them and rebind the context before rebuilding.
                owner._note_lifecycle("initialize_gl_incomplete_repeats")
                owner._release_gl(context)
                self.makeCurrent()
            if prior is not None and prior is not context:
                owner._note_lifecycle("context_recreations")
                # Reconcile prior ownership before installing replacements:
                # the old token's callback is disconnected and the abandoned
                # resources are dropped. The old context is no longer this
                # surface's context, so _release_gl skips unsafe GL calls
                # and records the abandonment instead of touching the
                # replacement context.
                owner._release_gl(prior)
            import inspect
            import moderngl
            from .gpu.renderer import ModernGLRenderer
            from .gpu.hud import GPUHudRenderer
            renderer = ModernGLRenderer(moderngl.create_context(
                require=330, context=_QtGLLoader(context)))
            try:
                hud = GPUHudRenderer(renderer.ctx)
            except BaseException as error:
                # The context is current here; release the renderer's
                # derived resources so a failing HUD constructor cannot
                # leak them past the ownership token below. The original
                # constructor error is preserved if this cleanup fails.
                try:
                    renderer.release()
                except BaseException as cleanup_error:
                    owner._note_lifecycle("gl_release_failures",
                                           error=cleanup_error)
                raise
            owner._renderer = renderer
            owner._hud = hud
            owner._gl_context = context
            owner._gl_info = _capture_gl_info(renderer.ctx)
            # Store the exact slot and its context so cleanup can
            # disconnect it (Qt's aboutToBeDestroyed lifecycle contract).
            # The closure carries the context token: a stale callback for
            # a replaced context must not release the replacement's
            # resources.
            slot = lambda: owner._release_gl(context)
            owner._gl_destroy_slot = (context, slot)
            context.aboutToBeDestroyed.connect(slot)
            # Qt can recreate the context when the widget is reparented.
            # Re-upload retained snapshots rather than losing the visible scene.
            accepted=inspect.signature(renderer.add_mesh).parameters
            for entry in owner._display_entries().values():
                renderer.add_mesh(entry["handle"],**{k:v for k,v in entry["appearance"].items() if k in accepted})
            owner._apply_highlight_masks()
            owner._gl_ready = True
        except Exception as error:
            self.error = error
            if not getattr(self.owner,"_initializing",True):
                self._defer_render_failure()

    def _defer_render_failure(self):
        # Context recreation can recover this surface (or replace it) before
        # the queued callback runs. Keep the identity of the failed attempt.
        owner, error = self.owner, self.error
        QTimer.singleShot(0, lambda: owner._render_failed(self, error))

    def paintGL(self):
        if self.error is not None or self.owner._closed:
            return
        try:
            owner = self.owner
            renderer = owner._renderer
            owner._sync_pixel_ratio()
            target = renderer.ctx.detect_framebuffer(self.defaultFramebufferObject())
            renderer.render(owner.camera, owner.viewport_size,
                            target=target, section_plane=owner._section_plane,
                            clear_color=tuple(c/255 for c in (parse_color(owner.bg) or (255,255,255)))+(1,),
                            light=owner._light, shading_enabled=owner._shading_enabled,
                            occlude_lines=owner._occlude_lines,
                            show_mesh_lines=owner.show_mesh_lines,
                            selection_color=owner._highlight_fill)
            owner._render_hud(owner.viewport_size, target=target)
        except Exception as error:
            self.error = error
            self._defer_render_failure()


class QtViewer(RetainedViewer, QWidget):
    """QWidget satisfying ViewerBackend through shared retained behavior."""
    render_error = Signal(str)
    backend_changed = Signal(str)
    # Drag/region selection projects regular meshes in exact stacked blocks.
    _batched_projection = True
    def __init__(self, parent=None, *, backend="software", **options):
        QWidget.__init__(self, parent)
        allowed = {k: options[k] for k in ("width", "height", "bg", "interactive_fps", "shading", "interaction_profile") if k in options}
        self.initialize_state(**allowed)
        self._backend = backend
        # Explicit GL ownership: the token is the Qt context that the
        # current renderer/HUD resources were allocated under; it is set
        # only once both are constructed. Cached GL strings and counters
        # are passive diagnostics and own no GL state.
        self._gl_context = None
        self._gl_ready = False
        self._gl_destroy_slot = None
        self._gl_info = {}
        self._lifecycle_counters = {"initialize_gl_attempts": 0,
            "context_recreations": 0, "gl_release_attempts": 0,
            "gl_release_failures": 0, "destroy_calls": 0}
        self._lifecycle_errors = []
        self._initializing = True
        self._timers = set()
        self._software_revision = 0
        self._hover_timer = None
        self._pending_hover = None
        self._software_prep = {}
        self._update_notifier = None
        self._host = self
        self._renderer = _SoftwareResources()
        self._hud = _PainterHud() if backend == "software" else None
        self.surface = _GLSurface(self) if backend == "gpu" else _PaintSurface(self)
        self.canvas = self.surface
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.surface)
        self.resize(self.width, self.height)
        if backend == "gpu":
            # Probe a real widget context before returning a usable backend.
            self.surface.resize(self.width, self.height)
            self.surface.show()
            try:
                self.surface.grabFramebuffer()
            except Exception as error:
                # Roll back the half-constructed viewer before the failure
                # escapes, mirroring the invalid-context branch below.
                self.destroy()
                raise GPUUnavailableError(str(error), diagnostics=(type(error).__name__, str(error)))
            if not self.surface.isValid() or self.surface.error is not None:
                error = self.surface.error or RuntimeError("Qt OpenGL context is unavailable")
                self.destroy()
                raise GPUUnavailableError(str(error), diagnostics=(type(error).__name__, str(error)))
        self._start_update_pump()
        self._initializing = False

    @property
    def backend_name(self):
        return self._backend

    @property
    def capabilities(self):
        if self._backend == "gpu":
            return GPU_CAPABILITIES
        return replace(GPU_CAPABILITIES, gpu=False, integer_picking=False,
                       shader_deformation=False, line_occlusion=False,
                       stippled_transparency=False, smooth_normals=False)

    def _note_lifecycle(self, event, error=None):
        """Count a lifecycle event; retain bounded evidence of failures."""
        counters = getattr(self, "_lifecycle_counters", None)
        if counters is not None:
            counters[event] = counters.get(event, 0) + 1
        if error is not None:
            errors = getattr(self, "_lifecycle_errors", None)
            if errors is not None:
                errors.append(f"{type(error).__name__}: {error}")
                del errors[:-8]

    def diagnostic_snapshot(self):
        """Passive, JSON-compatible lifecycle diagnostics for this viewer.

        Reads only cached state and Qt's isValid(); it never renders,
        makes the context current, switches backends, queries live GL,
        enumerates processes, touches project data or mutates ownership.
        """
        context = getattr(self, "_gl_context", None)
        valid = False
        if context is not None:
            try:
                valid = bool(context.isValid())
            except RuntimeError:
                valid = False  # Deleted Qt object.
        info = getattr(self, "_gl_info", None) or {}
        return {
            "schema": "any3dview.qt.lifecycle",
            "version": 1,
            "active_backend": self._backend,
            "closed": bool(self._closed),
            "context_valid": valid,
            "context_ready": bool(getattr(self, "_gl_ready", False)),
            "gl_vendor": str(info.get("vendor", "")),
            "gl_renderer": str(info.get("renderer", "")),
            "gl_version": str(info.get("version", "")),
            "lifecycle_counters": dict(getattr(self, "_lifecycle_counters", None) or {}),
            "lifecycle_errors": list(getattr(self, "_lifecycle_errors", None) or ()),
        }

    def _queue_hover(self, event, interval=120, restart=True):
        if self._closed:
            return
        # Hover is optional feedback. Coalesce pointer transit so leaving for
        # a control does not enqueue an obsolete CPU selection-index build.
        # The latest event always wins. A restarting interval debounces the
        # software path; the GPU path starts a bounded non-restarting
        # interval only when inactive, so steady move bursts produce at
        # most one read per interval.
        self._pending_hover = (self.surface, SimpleNamespace(x=event.x, y=event.y))
        if self._hover_timer is None:
            self._hover_timer = QTimer(self)
            self._hover_timer.setSingleShot(True)
            self._hover_timer.timeout.connect(self._deliver_hover)
            self._timers.add(self._hover_timer)
        if restart or not self._hover_timer.isActive():
            self._hover_timer.start(interval)

    def _cancel_hover(self):
        self._pending_hover = None
        if self._hover_timer is not None:
            self._hover_timer.stop()

    def _deliver_hover(self):
        pending, self._pending_hover = self._pending_hover, None
        if pending is None or self._closed:
            return
        surface, event = pending
        if surface is self.surface and surface.underMouse() and not self._drag and not self._selection_dragging:
            self._hover_select(event)

    def _start_update_pump(self):
        if self._closed or self._update_poll_id is not None:
            return
        # Drain work that arrived before a wakeup existed; a callback
        # failure here escapes the constructor with no notifier armed.
        self._poll_updates()
        if self._closed:
            return
        notifier = _UpdateNotifier(self, self)
        self._update_notifier = notifier
        self._update_poll_id = notifier
        # The scheduler invokes this hook from any submitting thread; the
        # notifier coalesces pending wakeups into one owner-thread event,
        # so no idle polling timer is needed.
        self._update_scheduler.set_notifier(notifier.wake)
        # A submission racing setup gets no wakeup; drain once more so
        # it cannot wait for the next submit.
        self._poll_updates()

    def _poll_updates(self):
        if self._closed:
            return
        completed = self._update_scheduler.drain()
        if completed:
            self.redraw()

    def after(self, delay, callback):
        timer = QTimer(self)
        timer.setSingleShot(True)
        self._timers.add(timer)
        def run():
            self._timers.discard(timer)
            timer.deleteLater()
            if not self._closed:
                callback()
        timer.timeout.connect(run)
        timer.start(delay)
        return timer

    def after_cancel(self, timer):
        timer.stop()
        self._timers.discard(timer)
        timer.deleteLater()

    def _native_pixel_ratio(self):
        return float(self.surface.devicePixelRatioF())

    def framebuffer_size(self):
        ratio = self.surface.devicePixelRatioF()
        return max(1, round(self.surface.width()*ratio)), max(1, round(self.surface.height()*ratio))

    def request_redraw(self):
        self._software_revision += 1
        self.surface.update()

    def _redraw_selection_drag(self):
        """Repaint a moved marquee/lasso without invalidating retained scenes.

        Only surfaces that paint the gesture over their own retained image
        (software image cache, WebGPU readback frame) take the cheap path; a
        plain update() leaves ``_software_revision`` alone, so the cached scene
        is reused. Every other change still goes through ``redraw``, and the
        redraw ending or cancelling the drag invalidates as before.
        """
        if self._closed or self._suspend_redraw:
            return
        if getattr(self.surface, "retains_scene_for_gesture", False):
            self.surface.update()
        else:
            self.redraw()

    def cancel_redraw(self):
        pass  # Qt coalesces update requests; closed state prevents drawing.

    def make_current(self):
        if self._closed:
            raise RuntimeError("Cannot update a closed Qt viewer")
        if self._backend == "gpu":
            self.surface.makeCurrent()

    def swap_buffers(self):
        pass  # QOpenGLWidget owns composition and presentation.

    def _mesh_changed(self, handle, change):
        self.make_current()
        result = super()._mesh_changed(handle, change)
        if change in ("remove", "topology"):
            # Removed meshes and vanished chunks must not retain world
            # arrays in the software preparation cache.
            self._prune_software_prep()
        return result

    def _apply_highlight_masks(self):
        self.make_current()
        return super()._apply_highlight_masks()

    def _restore_live_renderer(self):
        self.make_current()
        result = super()._restore_live_renderer()
        self._prune_software_prep()
        return result

    def _show_animation_frame(self, index):
        self.make_current()
        result = super()._show_animation_frame(index)
        # Superseded animation frames must not leave obsolete handles
        # and world arrays cached for the software painter.
        self._prune_software_prep()
        return result

    def _press_select(self, event):
        self.surface.setFocus()
        # Qt supplies the exact modifiers at press. Windows Tk's Mod1
        # convention would discard a real Qt Alt drag.
        flags = event.modifiers
        self._selection_modifiers = (
            bool(flags & Qt.ShiftModifier),
            bool(flags & Qt.ControlModifier),
            bool(flags & Qt.AltModifier),
        )
        self._selection_operation = self._operation_from_modifiers(*self._selection_modifiers)
        point = (int(event.x), int(event.y))
        self._selection_press = self._selection_current = point
        self._selection_points = [point]
        self._selection_dragging = False
        if self._interaction_profile == "legacy":
            self._press(event, "pan")
        elif self._selection_config.click_on_press:
            hits = self._emit_click(point, self._selection_operation)
            self._selection_press_hit_keys = frozenset(hit.key for hit in hits)

    def stop_animation(self):
        was_playing = self._is_playing_animation or bool(self._animation_handles)
        self._is_playing_animation = False
        if self._animation_after_id is not None:
            self.after_cancel(self._animation_after_id)
            self._animation_after_id = None
        if was_playing:
            self._restore_live_renderer()
            if self._animation_live_hud is not None:
                live=self._animation_live_hud
                self._world_text=[dict(value) for value in live["world_text"]]
                self._thickness_legend=None if live["legend"] is None else dict(live["legend"])
                for key in ("highlighted_tags","preselected_key","preselection_from_hit","highlight_fill","highlight_outline"):
                    setattr(self,"_"+key,live[key])
                self._animation_live_hud=None
            self._apply_highlight_masks()
            self.redraw()

    def capture_image(self):
        from PIL import Image
        image = self.surface.grabFramebuffer() if self._backend == "gpu" else self.surface.grab().toImage()
        image = image.convertToFormat(QImage.Format.Format_RGBA8888)
        return Image.frombytes("RGBA", (image.width(), image.height()), bytes(image.constBits()), "raw", "RGBA", image.bytesPerLine())

    def _release_gl(self, context=None):
        """Release GL resources owned by this viewer's tracked context.

        The optional token is the Qt context whose aboutToBeDestroyed
        fired; a stale callback for a replaced context must not release
        the replacement's resources. Qt owns the native context: only
        derived resources are released, and only after the surface's
        context and Qt's thread-current context are verified to be the
        owned token; a valid replacement context is never released into.
        """
        if self._backend != "gpu":
            return
        owner_context = getattr(self, "_gl_context", None)
        if owner_context is None:
            return  # No GL resources were allocated, or already released.
        if context is not None and context is not owner_context:
            return
        # Qt's lifecycle contract: disconnect the exact stored slot (and
        # its context) during cleanup so a later aboutToBeDestroyed
        # cannot re-enter release for resources that are already gone;
        # a stale entry for another context is left untouched.
        slot_entry = getattr(self, "_gl_destroy_slot", None)
        if slot_entry is not None and slot_entry[0] is owner_context:
            try:
                owner_context.aboutToBeDestroyed.disconnect(slot_entry[1])
            except Exception:
                pass  # Already disconnected, or the Qt object is gone.
            self._gl_destroy_slot = None
        self._gl_context = None
        self._gl_ready = False
        self._note_lifecycle("gl_release_attempts")
        hud, renderer, surface = self._hud, self._renderer, self.surface
        failures = []
        try:
            valid = bool(surface.isValid()) and bool(owner_context.isValid())
        except Exception:
            valid = False  # Deleted/broken Qt objects; native resources are gone.
        if not valid:
            failures.append("skipped GL release: Qt context unavailable")
        bound = False
        if valid:
            # The surface's context identity is verified BEFORE binding:
            # during initializeGL on a replacement context, makeCurrent
            # would bind the new context and doneCurrent would strip it
            # before moderngl.create_context runs. A replaced surface
            # context is recorded and skipped without any binding.
            try:
                surface_context = surface.context()
            except Exception:
                surface_context = None
            if surface_context is not owner_context:
                failures.append("skipped GL release: surface context is not the owned context")
                valid = False
        if valid:
            try:
                surface.makeCurrent()
                bound = True
            except Exception as error:
                failures.append(f"makeCurrent: {type(error).__name__}: {error}")
                valid = False
        if valid:
            # Binding succeeded; Qt's thread-current context must still be
            # the owned token before any release call is issued.
            try:
                current = QOpenGLContext.currentContext()
            except Exception:
                current = None
            if current is not owner_context:
                failures.append("skipped GL release: current context is not the owned context")
                valid = False
        if valid:
            # Each owner releases independently so one failure cannot skip
            # the others or the doneCurrent pairing.
            for name, resource in (("hud", hud), ("renderer", renderer)):
                if resource is None:
                    continue
                try:
                    resource.release()
                except BaseException as error:
                    failures.append(f"{name}.release: {type(error).__name__}: {error}")
        if bound:
            # The binding succeeded, so unbind it even when release was
            # skipped; a doneCurrent failure must not mask earlier ones.
            try:
                surface.doneCurrent()
            except Exception as error:
                failures.append(f"doneCurrent: {type(error).__name__}: {error}")
        for failure in failures:
            self._note_lifecycle("gl_release_failures", error=RuntimeError(failure))
        self._hud = None
        self._renderer = None

    def _render_failed(self, source=None, failure=None):
        if self._closed or self._backend != "gpu":
            return
        if source is not None and source is not self.surface:
            return
        error = self.surface.error
        if error is None or (source is not None and error is not failure):
            return
        self._backend_diagnostics += (f"Qt rendering failed: {error}",)
        self.setToolTip(self._backend_diagnostics[-1])
        self.render_error.emit(self._backend_diagnostics[-1])
        if getattr(self,"_allow_fallback",False):
            try:
                for entry in self._display_entries().values():
                    handle=entry["handle"]
                    for mesh in (handle.mesh,*(mesh for _key,mesh in handle.chunks)):
                        self._validate_mesh_support(mesh,backend="software")
            except NotImplementedError as refused:
                self._backend_diagnostics += (f"Qt software fallback refused: {refused}",)
                self.setToolTip(self._backend_diagnostics[-1])
                self.render_error.emit(self._backend_diagnostics[-1])
                return
        old=self.surface
        self._release_gl()
        old_available = True
        try:
            old.hide()
        except RuntimeError as error:
            old_available = False
            self._note_lifecycle("deleted_surface_cleanup", error=error)
        if getattr(self,"_allow_fallback",False):
            self._backend="software"
            self._renderer=_SoftwareResources();self._hud=_PainterHud()
            self.surface=_PaintSurface(self);self.canvas=self.surface
            if old_available:
                self.layout().replaceWidget(old,self.surface)
            else:
                self.layout().addWidget(self.surface)
            for entry in self._display_entries().values():
                self._renderer.add_mesh(entry["handle"],**entry["appearance"])
            self._apply_highlight_masks()
            self.surface.show();self.redraw()
            self.backend_changed.emit("software")
            if old_available:
                old.deleteLater()

    def destroy(self):
        if self._closed:
            return
        counters = getattr(self, "_lifecycle_counters", None)
        if counters is not None:
            counters["destroy_calls"] = counters.get("destroy_calls", 0) + 1
        failures = []
        def attempt(name, callback):
            try:
                callback()
            except Exception as error:
                failures.append(f"{name}: {type(error).__name__}: {error}")
        attempt("stop_animation", self.stop_animation)
        self._closed = True
        attempt("cancel_hover", self._cancel_hover)
        attempt("clear_prep_cache", lambda: getattr(self, "_software_prep", {}).clear())
        attempt("close_scheduler", self._update_scheduler.close)
        for timer in tuple(self._timers):
            attempt("cancel_timer", lambda timer=timer: self.after_cancel(timer))
            self._timers.discard(timer)
        attempt("_release_gl", self._release_gl)
        renderer = self._renderer
        if renderer is not None:
            # Never bypass the GL ownership/context guard after failed cleanup.
            # Before initialization the GPU host owns only this software placeholder.
            if getattr(self, "_backend", "software") == "software" or isinstance(renderer, _SoftwareResources):
                attempt("renderer.release", renderer.release)
            else:
                failures.append("skipped leftover GL renderer release: context ownership unverified")
        attempt("hide", self.hide)
        attempt("deleteLater", self.deleteLater)
        note = getattr(self, "_note_lifecycle", None)
        if note is not None:
            for failure in failures:
                note("destroy_failures", error=RuntimeError(failure))

    def closeEvent(self, event):
        self.destroy()
        event.accept()

    def _prune_software_prep(self):
        """Drop cached preparations that no longer match displayed chunks.

        Removed handles, vanished chunks and superseded animation
        frames must not retain world arrays; only chunks referenced by
        the current display entries stay cached.
        """
        cache = self._software_prep
        if not cache:
            return
        keep = set()
        for entry in self._display_entries().values():
            handle = entry["handle"]
            if handle.removed or not handle.visible:
                continue
            if entry.get("appearance", {}).get("depth_only"):
                continue
            keep.add((id(handle), None))
            for chunk_id, _mesh in handle.chunks:
                keep.add((id(handle), chunk_id))
        for key in tuple(cache):
            if key not in keep:
                del cache[key]

    def _software_prep_signature(self, entry, handle, chunk_id=None):
        appearance = entry["appearance"]
        mask = (self._renderer.masks.get(id(handle), {}) if chunk_id is None
                else self._renderer.chunk_masks.get((id(handle),chunk_id), {}))
        # Semantic passes republish masks for every handle, including unchanged
        # ones. Snapshot values rather than mapping/array identity or a global
        # revision. All channels participate, including lines and points.
        masks = tuple((name, tuple(sorted({int(value) for value in values})))
                      for name, values in sorted(mask.items()) if len(values))
        return (
            handle.generations,
            masks,
            tuple(int(value) for value in handle.selected_elements),
            None if self._effective_section is None else self._effective_section.key,
            self._highlight_fill,
            handle.appearance.scalar_range,
            id(handle.appearance.colormap),
            appearance.get("color"),
            appearance.get("face_colors"),
            appearance.get("invalid_color"),
            appearance.get("mesh_lines"),
        )

    def _software_chunk_prep(self, entry, handle, chunk_id, mesh, section):
        """Build or reuse the camera-invariant preparation for one chunk.

        The retained record is invalidated by its signature (handle
        generations, local semantic-mask values, section plane, highlight
        fill and static color style); projection and submission stay
        per frame, so cached and direct paints give identical pixels.
        """
        signature = (id(mesh), self._software_prep_signature(entry, handle, chunk_id))
        key = (id(handle), chunk_id)
        prep = self._software_prep.get(key)
        if prep is not None and prep.handle is handle and prep.signature == signature:
            return prep
        if (prep is not None and prep.handle is handle
                and prep.signature[0] == signature[0]
                and prep.signature[1][:_FACE_COLOR_SLOT] == signature[1][:_FACE_COLOR_SLOT]
                and prep.signature[1][_FACE_COLOR_SLOT + 1:] == signature[1][_FACE_COLOR_SLOT + 1:]
                and prep.signature[1][_FACE_COLOR_SLOT] and signature[1][_FACE_COLOR_SLOT]):
            # Only the per-face colours changed (update_face_colors): keep the
            # world arrays, admission, section polygons, lines, points and
            # outlines, and rebuild just the colour list.
            prep.colors = self._software_recolor(entry, handle, chunk_id, mesh, prep.triangles)
            prep.signature = signature
            return prep
        appearance = dict(entry["appearance"],scalar_range=handle.appearance.scalar_range,colormap=handle.appearance.colormap)
        positions = mesh.positions
        if mesh.displacements is not None:
            positions = positions + handle.deformation_scale*mesh.displacements
        world = positions @ handle.transform[:3,:3].T + handle.transform[:3,3]
        mask = self._renderer.masks.get(id(handle), {}) if chunk_id is None else self._renderer.chunk_masks.get((id(handle),chunk_id), {})
        hidden = set(mask.get("hidden_elements", ()))
        highlighted = set(mask.get("selected_elements", ())) | set(handle.selected_elements)
        preselected = set(mask.get("preselected_elements", ()))
        colors = appearance.get("face_colors")
        scalars = mesh.element_scalars if mesh.element_scalars is not None else mesh.node_scalars
        scalar_limits = None
        if scalars is not None and not colors:
            finite = scalars[np.isfinite(scalars)]
            scalar_limits = (appearance.get("scalar_range") or (float(finite.min()),float(finite.max()))) if len(finite) else (0.,1.)
        triangles, triangle_colors = [], []
        section_polygons = [] if section is not None else None
        for index, triangle in enumerate(mesh.triangles):
            element = int(mesh.triangle_to_element[index]) if mesh.triangle_to_element is not None else index
            if mesh.active_elements is not None and not mesh.active_elements[element]:
                continue
            if element in hidden:
                continue
            if section is not None:
                section_polygons.append(np.array([p.to_tuple() for p in section.clip_polygon(world[triangle])]))
            color = self._highlight_fill if element in highlighted else (colors[index if len(colors)==mesh.triangle_count else element] if colors else appearance["color"])
            if scalars is not None and not colors and element not in highlighted:
                value=float(scalars[element]) if mesh.element_scalars is not None else float(np.mean(scalars[triangle]))
                color=scalar_color(value,*scalar_limits,appearance.get('colormap')) if np.isfinite(value) else appearance["invalid_color"]
            if element in preselected and element not in highlighted:color="#ffd166"
            triangles.append(index)
            triangle_colors.append(color)
        line_segments, line_selected = [], []
        field_lines = None
        if mesh.lines is not None and len(mesh.lines) and mesh.node_scalars is not None and mesh.element_scalars is None:
            field_lines = self._software_field_lines(mesh, world, mask, appearance, triangles)
        elif mesh.lines is not None and not appearance.get("mesh_lines"):
            hidden_lines=set(mask.get("hidden_lines",()))
            selected_lines=set(mask.get("selected_lines",()))
            for index,(a,b) in enumerate(mesh.lines):
                if index in hidden_lines:continue
                segment=(Point3D(*world[a]),Point3D(*world[b]))
                if self._effective_section is not None:segment=self._effective_section.clip_segment(*segment)
                if segment is None:continue
                line_segments.append((segment[0].to_tuple(), segment[1].to_tuple()))
                line_selected.append(index in selected_lines)
        points, point_selected = [], []
        if mesh.point_indices is not None:
            hidden_points=set(mask.get("hidden_points",()))
            selected_points=set(mask.get("selected_points",()))
            for index,i in enumerate(mesh.point_indices):
                if index in hidden_points:continue
                if self._effective_section is not None and not self._effective_section.contains(world[i]):continue
                points.append(int(i))
                point_selected.append(index in selected_points)
        prep = _SoftwareChunkPrep(handle, signature, world, triangles, triangle_colors,
                                   section_polygons, line_segments, line_selected,
                                   points, point_selected)
        outline_groups = self._outline_groups(entry, chunk_id, mesh)
        outline_ids = entry.get("outline_vertex_ids") if chunk_id is None else None
        prep.outline_loops = _packed_outline_loops(mesh, triangles, outline_groups, outline_ids)
        if prep.outline_loops is None:
            prep.outline_loops = tuple(_surface_outline_loops(mesh, triangles, outline_groups, outline_ids))
        prep.field_lines = field_lines
        cache = self._software_prep
        cache.pop(key, None)
        cache[key] = prep
        while len(cache) > _SOFTWARE_PREP_LIMIT:
            cache.pop(next(iter(cache)))
        return prep

    def _software_field_lines(self, mesh, world, mask, appearance, shown):
        """World-space pieces of the lines a node field colours, as on the GPU.

        Also returns which of the ``shown`` triangles have which line as an
        edge: such a line is painted after the triangles it belongs to.
        """
        values = mesh.node_scalars
        finite = values[np.isfinite(values)]
        limits = (appearance.get("scalar_range") or (float(finite.min()),float(finite.max()))) if len(finite) else (0.,1.)
        ends = np.asarray(mesh.lines)
        line, low, high, colors = scalar_line_pieces(
            values[ends[:,0]], values[ends[:,1]], *limits, appearance.get("colormap"))
        start = world[ends[:,0]]
        along = world[ends[:,1]]-start
        starts = start[line]+low[:,None]*along[line]
        stops = start[line]+high[:,None]*along[line]
        invalid = appearance["invalid_color"]
        selected = set(mask.get("selected_lines",()))
        colors = [self._highlight_fill if index in selected else color or invalid
                  for index, color in zip(line.tolist(), colors)]
        hidden = np.fromiter(mask.get("hidden_lines",()), dtype=np.int64)
        keep = ~np.isin(line, hidden)
        section = self._effective_section
        if section is not None:
            for piece in np.flatnonzero(keep):
                clipped = section.clip_segment(Point3D(*starts[piece]),Point3D(*stops[piece]))
                if clipped is None:
                    keep[piece] = False
                else:
                    starts[piece], stops[piece] = clipped[0].to_tuple(), clipped[1].to_tuple()
        # Triangle edges that are drawn as lines: (triangle, line) pairs.
        count = max(len(world), 1)
        shown = np.asarray(shown, dtype=np.int64)
        triangles = np.asarray(mesh.triangles, dtype=np.int64).reshape((-1,3))[shown]
        keys = np.sort(ends.astype(np.int64), axis=1)@(count,1)
        sides = np.sort(triangles[:,[[0,1],[1,2],[2,0]]], axis=2)@(count,1)
        order = np.argsort(keys, kind="stable")
        low_side = np.searchsorted(keys[order], sides.ravel(), side="left")
        repeats = np.searchsorted(keys[order], sides.ravel(), side="right")-low_side
        of_triangle = np.repeat(np.repeat(shown,3), repeats)
        of_line = order[np.repeat(low_side, repeats)+np.arange(len(of_triangle))
                        -np.repeat(np.cumsum(repeats)-repeats, repeats)]
        line = line[keep]
        starts, stops = starts[keep], stops[keep]
        change = line[1:] != line[:-1]
        first, last = np.append(True, change)[:len(line)], np.append(change, True)[:len(line)]
        return (starts, stops, first, last,
                [color for color, kept in zip(colors, keep.tolist()) if kept],
                of_triangle, of_line, line)

    def _software_recolor(self, entry, handle, chunk_id, mesh, triangles):
        """Per-triangle colours for admitted ``triangles`` with face colours set.

        Mirrors the colour choice of the full preparation loop above for the
        face-colour case (where scalar colouring does not apply), so a
        recoloured preparation paints exactly what a fresh one would.
        """
        colors = entry["appearance"]["face_colors"]
        mask = self._renderer.masks.get(id(handle), {}) if chunk_id is None else self._renderer.chunk_masks.get((id(handle),chunk_id), {})
        highlighted = set(mask.get("selected_elements", ())) | set(handle.selected_elements)
        preselected = set(mask.get("preselected_elements", ()))
        by_triangle = len(colors) == mesh.triangle_count
        mapping = mesh.triangle_to_element
        fill = self._highlight_fill
        result = []
        for index in triangles:
            element = int(mapping[index]) if mapping is not None else index
            if element in highlighted:
                color = fill
            else:
                color = colors[index if by_triangle else element]
                if element in preselected:
                    color = "#ffd166"
            result.append(color)
        return result

    def _paint_software(self, painter, *, gesture=True):
        self._prune_software_prep()
        pixel_ratio = self.pixel_ratio
        painter.setRenderHint(QPainter.Antialiasing)
        ratio = self.surface.devicePixelRatioF()
        painter.scale(1/ratio, 1/ratio)
        width, height = self.viewport_size
        painter.fillRect(0, 0, width, height, QColor(self.bg))
        # One camera basis/viewport/scale evaluation serves every projection
        # in the frame; the retained preparation below removes the
        # camera-invariant per-primitive work from repeated frames.
        frame = _FrameProjection(self)
        section = self._effective_section if self._effective_section is not None and self._effective_section.enabled else None
        faces, lines, points, outlines, field_segments = [], [], [], [], []
        for entry in self._display_entries().values():
            handle = entry["handle"]
            if handle.removed or not handle.visible:
                continue
            appearance = dict(entry["appearance"],scalar_range=handle.appearance.scalar_range,colormap=handle.appearance.colormap)
            if appearance.get("depth_only"):
                continue
            for chunk_id, mesh in [(None, handle.mesh), *handle.chunks]:
                prep = self._software_chunk_prep(entry, handle, chunk_id, mesh, section)
                world = prep.world
                screen_all, visible_all = self._project_world_points(world, frame)
                visible_triangles = []
                face_depths = None if prep.field_lines is None else np.full(len(mesh.triangles), np.inf)
                complete = section is None and visible_all.all()
                projected = None
                if complete and prep.triangles and len(world) <= 3 * len(prep.triangles):
                    # Reuse one Qt vertex across adjacent fills and outlines.
                    # Avoid converting a large, mostly hidden mesh this way.
                    projected = [QPointF(x, y) for x, y, _ in screen_all.tolist()]
                    z = screen_all[:, 2].tolist()
                    indices = mesh.triangles[prep.triangles].tolist()
                    for position, (a, b, c) in enumerate(indices):
                        depth = (z[a] + z[b] + z[c]) / 3
                        screen = QPolygonF([projected[a], projected[b], projected[c]])
                        faces.append((depth, screen, prep.colors[position], appearance))
                        if face_depths is not None:
                            face_depths[prep.triangles[position]] = depth
                else:
                    if section is None and prep.triangles:
                        triangle_visible = visible_all[np.asarray(mesh.triangles)].all(axis=1)
                    for position, index in enumerate(prep.triangles):
                        if section is not None:
                            verts = prep.section_polygons[position]
                            screen, visible = self._project_world_points(verts, frame)
                            if len(screen)<3 or not visible.all():
                                continue
                        else:
                            if not triangle_visible[index]:
                                continue
                            screen = screen_all[mesh.triangles[index]]
                        visible_triangles.append(index)
                        faces.append((sum(p[2] for p in screen)/len(screen), screen, prep.colors[position], appearance))
                        if face_depths is not None:
                            face_depths[index] = faces[-1][0]
                if prep.field_lines is not None:
                    # The lines carry the field; plain outlines of the same
                    # edges would hide its colours. Lines are sorted by depth
                    # with the surfaces, so nearer surfaces hide them; an edge
                    # is painted after the triangles it belongs to.
                    if self.show_mesh_lines or not appearance.get("mesh_lines"):
                        starts, stops, first, last, colors, of_triangle, of_line, line = prep.field_lines
                        a_screen, a_visible = self._project_world_points(starts, frame)
                        b_screen, b_visible = self._project_world_points(stops, frame)
                        depths = 0.5*(a_screen[:,2]+b_screen[:,2])
                        if len(of_line):
                            nearest = np.full(len(mesh.lines), np.inf)
                            np.minimum.at(nearest, of_line, face_depths[of_triangle])
                            depths = np.minimum(depths, nearest[line])
                        on_top = appearance.get("line_overlay") or not self._occlude_lines
                        # Pieces are drawn with flat ends, so that a wide line
                        # does not run on into its neighbour's colour. The ends
                        # of the line reach half a width out, as for other
                        # lines; inside it a piece starts a pixel early, on top
                        # of the previous one, which closes the seam.
                        along = b_screen[:,:2]-a_screen[:,:2]
                        length = np.hypot(along[:,0], along[:,1])
                        along = along/np.where(length > 0, length, 1.0)[:,None]
                        half = 0.5*appearance["line_width"]*pixel_ratio
                        a_screen[:,:2] -= along*np.where(first, half, 1.0)[:,None]
                        b_screen[:,:2] += along*np.where(last, half, 0.0)[:,None]
                        for i in np.flatnonzero(a_visible & b_visible):
                            screen = (tuple(a_screen[i]), tuple(b_screen[i]))
                            if on_top:
                                lines.append((*screen, dict(appearance, line_color=colors[i], flat_ends=True)))
                            else:
                                field_segments.append((float(depths[i]), 1, screen, colors[i], appearance))
                elif self.show_mesh_lines and (appearance.get("mesh_lines") or entry.get("outline_groups") is None):
                    if complete:
                        # All admitted triangles are inside near/far: reuse their
                        # exact semantic boundaries and this frame's projection.
                        pairs = (edge for loop in prep.outline_loops
                                 for edge in ([loop] if len(loop) == 2 else zip(loop, (*loop[1:], loop[0]))))
                        if projected is not None:
                            outlines.extend(((z[a] + z[b]) / 2, QPolygonF([projected[a], projected[b]]), appearance)
                                            for a, b in pairs)
                            segments = ()
                        else:
                            segments = ((tuple(screen_all[a]), tuple(screen_all[b])) for a, b in pairs)
                    else:
                        segments = self._surface_outline_segments(entry, chunk_id, mesh, visible_triangles, world, frame)
                    for screen in segments:
                        outlines.append((sum(point[2] for point in screen) / len(screen), screen, appearance))
                for segment, selected in zip(prep.line_segments, prep.line_selected):
                    a,b=(self._project_point_with_frame(Point3D(*p), frame) for p in segment)
                    if a is not None and b is not None:
                        style=dict(appearance)
                        if selected:style["line_color"]=self._highlight_fill
                        lines.append((a,b,style))
                for node, selected in zip(prep.points, prep.point_selected):
                    if not visible_all[node]:continue
                    style=dict(appearance)
                    if selected:style["point_color"]=self._highlight_fill
                    points.append((tuple(screen_all[node]),style))
        surfaces = [(depth, 0, screen, color, appearance) for depth, screen, color, appearance in faces]
        surfaces.extend((depth, 1, screen, None, appearance) for depth, screen, appearance in outlines)
        surfaces.extend(field_segments)
        # Painter styles repeat across thousands of section facets. Retain
        # exact values for this paint only; geometry, order and draw operations
        # remain unchanged, including fill/outline antialiasing boundaries.
        pens, brushes = {}, {}
        antialias, pen_key, brush_key = True, None, None
        # Keep the software painter's depth ordering: nearer fills must cover
        # more distant boundaries. At equal depth, fill before its own outline.
        for _, kind, screen, color, appearance in sorted(surfaces, key=lambda surface: (-float(f"{surface[0]:.12g}"), surface[1])):
            polygon = screen if isinstance(screen, QPolygonF) else QPolygonF([QPointF(*point[:2]) for point in screen])
            if kind == 0:
                # Antialiasing each tessellation triangle independently leaves
                # pale seams where their partially covered edge pixels meet.
                if antialias:
                    painter.setRenderHint(QPainter.Antialiasing, False)
                    antialias = False
                fill_key = (color, appearance["opacity"])
                if brush_key != fill_key:
                    fill = brushes.get(fill_key)
                    if fill is None:
                        fill=QColor(color); fill.setAlphaF(appearance["opacity"])
                        brushes[fill_key] = fill
                    painter.setBrush(fill)
                    brush_key = fill_key
                if pen_key != Qt.NoPen:
                    painter.setPen(Qt.NoPen)
                    pen_key = Qt.NoPen
                painter.drawPolygon(polygon)
            else:
                if not antialias:
                    painter.setRenderHint(QPainter.Antialiasing, True)
                    antialias = True
                if brush_key != Qt.NoBrush:
                    painter.setBrush(Qt.NoBrush)
                    brush_key = Qt.NoBrush
                style_key = (color or appearance["line_color"], appearance["line_width"]*pixel_ratio, color is not None)
                if pen_key != style_key:
                    pen = pens.get(style_key)
                    if pen is None:
                        pen=QPen(QColor(style_key[0]),style_key[1])
                        if style_key[2]:pen.setCapStyle(Qt.FlatCap)
                        pens[style_key]=pen
                    painter.setPen(pen)
                    pen_key = style_key
                painter.drawPolyline(polygon)
        if not antialias:
            painter.setRenderHint(QPainter.Antialiasing, True)
        for a,b,appearance in lines:
            style_key = (appearance["line_color"],appearance["line_width"]*pixel_ratio,bool(appearance.get("flat_ends")))
            if pen_key != style_key:
                pen = pens.get(style_key)
                if pen is None:
                    pen=QPen(QColor(style_key[0]),style_key[1])
                    if style_key[2]:pen.setCapStyle(Qt.FlatCap)
                    pens[style_key]=pen
                painter.setPen(pen)
                pen_key = style_key
            painter.drawLine(QPointF(*a[:2]),QPointF(*b[:2]))
        for p,appearance in points:
            fill_key = (appearance["point_color"], None)
            if brush_key != fill_key:
                fill = brushes.get(fill_key)
                if fill is None:
                    fill=QColor(appearance["point_color"]);brushes[fill_key]=fill
                painter.setBrush(fill)
                brush_key = fill_key
            if pen_key != Qt.NoPen:
                painter.setPen(Qt.NoPen)
                pen_key = Qt.NoPen
            r=appearance["point_size"]*pixel_ratio/2
            painter.drawEllipse(QPointF(*p[:2]),r,r)
        self._hud.painter=painter
        try:
            if gesture:
                self._render_hud(self.viewport_size)
            else:
                self._render_hud(self.viewport_size, gesture=False)
        finally:
            self._hud.painter=None  # never leave a dangling painter, even on error
        self._renderer.frame_count+=1
        self._renderer.draw_calls=len(faces)+len(lines)+len(points)+len(field_segments)
        painter.end()

class QtViewerHostAdapter:
    toolkit_name = "qt"

    def create_viewer(self, parent, *, backend, **options):
        diagnostics = []
        gpu_api = os.environ.get("ANY3DVIEW_GPU_API", "").casefold()
        if backend != "webgpu" and gpu_api not in {"", "opengl", "webgpu"}:
            raise ValueError(f"unsupported ANY3DVIEW_GPU_API={gpu_api!r}")
        disabled = os.environ.get("ANY3DVIEW_DISABLE_GPU", "").casefold() in {"1","true","yes"}
        if disabled and (backend == "webgpu" or gpu_api == "webgpu" and backend in {"auto", "gpu"}):
            raise GPUUnavailableError("explicit WebGPU initialization disabled", diagnostics=("ANY3DVIEW_DISABLE_GPU is enabled",))
        if disabled:
            diagnostics.append("ANY3DVIEW_DISABLE_GPU is enabled")
            if backend == "gpu":
                raise GPUUnavailableError("explicit GPU initialization disabled", diagnostics=tuple(diagnostics))
        if not disabled and (backend == "webgpu" or backend in {"auto", "gpu"} and gpu_api == "webgpu"):
            # Explicit experimental API opt-in never silently changes native API
            # or falls back to CPU/OpenGL when admission fails.
            try:
                from .qt_webgpu import QtWebGPUViewer
            except ImportError as error:
                raise GPUUnavailableError("WebGPU dependencies unavailable; install ANY3dView[webgpu]",diagnostics=(str(error),)) from error
            return QtWebGPUViewer(parent, **options)
        if backend in {"auto","gpu"} and not disabled:
            try:
                viewer=QtViewer(parent, backend="gpu", **options)
                viewer._allow_fallback=backend=="auto"
                return viewer
            except Exception as error:
                if backend == "gpu":
                    raise
                diagnostics.extend((type(error).__name__,str(error)))
        viewer = QtViewer(parent, backend="software", **options)
        viewer._backend_diagnostics = tuple(diagnostics)
        return viewer
