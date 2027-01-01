"""Toolkit-neutral retained viewer behavior shared by desktop hosts."""

from __future__ import annotations

import math
from numbers import Real
import os
from copy import deepcopy
import sys
import time
from dataclasses import replace
from typing import Any, Callable, Iterable, Optional, Sequence

import numpy as np

from .arrays import MeshArrays
from .capabilities import ViewerCapabilities
from .clipping import SectionPlane
from .contracts import Pick, ViewerState
from .core import (
    Camera3D,
    Point3D,
    _flatten_numeric_values,
    _interpolate_thickness_color,
    as_point,
    parse_color,
)
from .errors import FaceColorUpdateError, GPUUnavailableError
from .face_colors import normalize_face_colors
from .ownership import ModelOwner, PackedOwnerTable, _repeat_triangle_rows
from .retained import MeshHandle
from .semantic import SemanticRef, VisibilityState, semantic_refs
from .scheduler import ViewerScheduler
from .shading import Light
from . import shapes as shapes_module
from .shapes import Mesh
from .selection import (
    PickBinding,
    PickOwner,
    ProjectedPrimitive,
    ProjectedSelectionIndex,
    SelectionConfig,
    SelectionDepth,
    SelectionEvent,
    SelectionGesture,
    SelectionHit,
    SelectionOperation,
    SelectionFilter,
    SelectionTool,
)
GPU_CAPABILITIES = ViewerCapabilities(
    gpu=True,
    dynamic_arrays=True,
    node_scalar_field=True,
    element_scalar_field=True,
    shader_deformation=True,
    active_element_mask=True,
    incremental_chunks=True,
    integer_picking=True,
    through_selection=True,
    clipping_planes=True,
    transparency=True,
    # ChangeSet coalescing belongs to the renderer-neutral GeometryLayer;
    # neither concrete backend consumes ChangeSet objects directly.
    geometry_changeset=False,
    software_fallback=True,
    legacy_primitives=True,
    text_hud=True,
    legends=True,
    camera_controls=True,
    work_plane_projection=True,
    hover_selection=True,
    region_selection=True,
    lasso_selection=True,
    animation=True,
    image_capture=True,
    line_occlusion=True,
    stippled_transparency=True,
    smooth_normals=True,
    semantic_selection=True,
    semantic_visibility=True,
    viewer_commands=True,
    command_history=True,
    face_color_update=True,
)

_DEFAULT_VISIBILITY = VisibilityState()


def _surface_outline_loops(mesh, triangles, groups=None, vertex_ids=None):
    """Recover boundaries from indexed topology, never coordinates or owner tags.

    Only explicit polygon/element grouping removes an internal edge.  In its
    absence every input triangle is a separate surface element. ``vertex_ids``
    preserves the original indexed identity when shading splits triangle
    corners; equal coordinates alone never establish shared topology.
    """
    mapping = groups if groups is not None else mesh.triangle_to_element
    edges = {}
    representatives={}
    if vertex_ids is not None and len(vertex_ids)!=len(mesh.positions):vertex_ids=None
    for triangle in triangles:
        group = int(mapping[triangle]) if mapping is not None else int(triangle)
        counts = edges.setdefault(group, {})
        indices = mesh.triangles[triangle]
        if vertex_ids is not None:
            for index in indices:representatives.setdefault(int(vertex_ids[index]),int(index))
            indices=vertex_ids[indices]
        for a, b in zip(indices, np.roll(indices, -1)):
            edge = tuple(sorted((int(a), int(b))))
            counts[edge] = counts.get(edge, 0) + 1
    for counts in edges.values():
        boundary = {edge for edge, count in counts.items() if count != 2}
        adjacency = {}
        for a, b in boundary:
            adjacency.setdefault(a, []).append(b)
            adjacency.setdefault(b, []).append(a)
        # A nonmanifold boundary has no unambiguous ring. Preserve its actual
        # edges rather than invent a closing segment through the surface.
        if any(len(neighbors) != 2 for neighbors in adjacency.values()):
            yield from (tuple(representatives.get(index,index) for index in edge) for edge in sorted(boundary))
            continue
        while boundary:
            a, b = min(boundary)
            boundary.remove((a, b))
            ring = [a, b]
            while ring[-1] != ring[0]:
                current = ring[-1]
                following = next(value for value in adjacency[current] if value != ring[-2])
                boundary.remove(tuple(sorted((current, following))))
                ring.append(following)
            yield tuple(representatives.get(index,index) for index in ring[:-1])


def _expand_surface_normals(points,triangles,crease,lines):
    from .normals import expand_with_smooth_normals
    identity=np.asarray(triangles,dtype=np.uint32).reshape(-1).copy()
    old_count=len(points)
    points,triangles,normals,lines=expand_with_smooth_normals(points,triangles,crease,lines)
    if len(points)>len(identity):
        used=np.zeros(old_count,dtype=bool);used[identity]=True
        identity=np.concatenate((identity,np.flatnonzero(~used).astype(np.uint32)))
    return points,triangles,normals,lines,identity


_CPU_POINT_STACK_LIMIT = 50_000
# The screen-space outline needs a pure-Python projection of every primitive
# (about 25 microseconds each, rebuilt after each camera change).  Keep that
# inside one frame budget; larger scenes are highlighted by the GPU masks.
_CPU_OUTLINE_LIMIT = 2_500


class _FrameProjection:
    """Camera projection constants computed once per painted frame.

    Software painting projects every vertex, segment and outline through the
    same camera state; capturing the basis, viewport and projection scale up
    front keeps per-primitive work free of repeated Point3D algebra.
    """

    __slots__ = ("width", "height", "framebuffer", "basis", "origin",
                 "forward", "scale", "aspect", "near", "far")

    def __init__(self, viewer):
        camera = viewer.camera
        right, up, forward = camera.basis()
        self.width, self.height = viewer.viewport_size
        self.framebuffer = viewer._host.framebuffer_size()
        self.basis = np.asarray((right.to_tuple(), up.to_tuple(), forward.to_tuple()))
        self.origin = np.asarray(camera.position.to_tuple())
        self.forward = np.asarray(forward.to_tuple())
        self.scale = 1.0 / math.tan(camera.fov * 0.5)
        self.aspect = self.width / self.height
        self.near = float(camera.near)
        self.far = float(camera.far)


def _arrays_equal(first, second) -> bool:
    """Exact array equality where None matches only None."""
    if first is second:
        return True
    if first is None or second is None:
        return False
    first = np.asarray(first)
    second = np.asarray(second)
    return first.shape == second.shape and bool(np.array_equal(first, second))


def _immutable_array(value) -> bool:
    """Only byte-backed arrays are safe to share across captured frames.

    A mere writeable=False flag on owned memory can be reversed by callers.
    """
    while isinstance(value, np.ndarray):
        if value.flags.writeable:
            return False
        value = value.base
    return isinstance(value, bytes)


def _animation_snapshot(mesh, previous=None):
    """Freeze a frame and reuse already-proven equal immutable field arrays.

    Equality work happens at capture, not on every playback transition. New
    mutable inputs are still compared by value; changing topology/normals or
    replacing a frame remains subject to the normal compatibility checks.
    """
    values = {}
    for name in mesh.__dataclass_fields__:
        value = getattr(mesh, name)
        old = None if previous is None else getattr(previous, name)
        if value is None:
            values[name] = None
        elif old is not None and old.dtype == value.dtype and _immutable_array(old) and _arrays_equal(value, old):
            values[name] = old
        else:
            values[name] = np.frombuffer(value.tobytes(order="C"), dtype=value.dtype).reshape(value.shape)
    return MeshArrays(**values)


def _value_shapes_compatible(first, second) -> bool:
    """Shape guard for in-place value updates; None transitions pass."""
    if first is None or second is None:
        return True
    return np.asarray(first).shape == np.asarray(second).shape


# Topology arrays and static mesh data (normals have no update API) must
# be exactly equal for an animation frame to reuse a live handle; value
# arrays only need matching shapes (None may transition).
_ANIMATION_TOPOLOGY_FIELDS = (
    "triangles", "lines", "point_indices", "triangle_to_element",
    "line_to_element", "element_ids", "normals",
)
_ANIMATION_VALUE_FIELDS = (
    "displacements", "node_scalars", "element_scalars", "active_elements",
)
# Static appearance must match exactly for reuse; scalar range and palette
# are dynamic and flow through the handle's appearance mutator instead.
_ANIMATION_STATIC_APPEARANCE_KEYS = (
    "color", "line_color", "point_color", "point_outline", "line_width",
    "point_size", "opacity", "cull_backface", "line_overlay", "point_overlay",
    "lit", "stipple", "stipple_phase", "pickable", "depth_only", "layer",
    "mesh_lines", "face_colors", "back_color", "invalid_color",
)
_ANIMATION_RENDERER_APPEARANCE_KEYS = frozenset(_ANIMATION_STATIC_APPEARANCE_KEYS) | {
    "scalar_range", "colormap",
}


def _picking_generations(generations) -> tuple[int, ...]:
    """Generations that the projected selection index consumes."""
    return (
        generations.topology,
        generations.position,
        generations.displacement,
        generations.active,
        generations.selection,
        generations.transform,
    )



def _grouped_polygon_boundaries(points, faces, groups):
    """Display identity only: cancel exact shared edges within declared groups."""
    _, identities = np.unique(points, axis=0, return_inverse=True)
    edges = {}
    for face, group in zip(faces, groups):
        if len(face) < 3:
            continue
        for a,b in zip(face, (*face[1:],face[0])):
            ia,ib=int(identities[a]),int(identities[b])
            key=(int(group),min(ia,ib),max(ia,ib))
            edges.setdefault(key,[]).append((a,b))
    boundary=[values[0] for values in edges.values() if len(values)!=2]
    return identities.astype(np.uint32), np.asarray(boundary,dtype=np.uint32).reshape((-1,2))


class AnnotationGroup:
    """A removable lifetime for meshes and text added inside its context.

    The group owns only newly submitted annotations; removing it is idempotent
    and never clears pre-existing scene contents. It is not a scene snapshot.
    """
    def __init__(self, viewer):
        self.viewer = viewer
        self.handles = []
        self._texts = []
        self.removed = False

    def __enter__(self):
        if self.removed:
            raise RuntimeError("removed annotation group cannot be reused")
        self.viewer._annotation_groups.append(self)
        return self

    def __exit__(self, kind, value, traceback):
        self.viewer._annotation_groups.pop()
        if kind is not None:
            self.remove()
        return False

    def remove(self):
        if self.removed:
            return
        self.removed = True
        for handle in self.handles:
            if not handle.removed:
                handle.remove()
        identities = {id(text) for text in self._texts}
        self.viewer._world_text[:] = [text for text in self.viewer._world_text if id(text) not in identities]
        self.handles.clear()
        self._texts.clear()
        self.viewer.redraw()


class RetainedViewer:

    """Shared retained scene, camera and interaction behavior; hosts provide scheduling."""

    def initialize_state(self, width=800, height=600, bg="white", interactive_fps=40, shading=True, interaction_profile="legacy"):
        self.camera = Camera3D()
        self.width = max(1, int(width))
        self.height = max(1, int(height))
        self.bg = str(bg)
        self._light = Light()
        self._interactive_fps = max(1, int(interactive_fps))
        self._shading_enabled = bool(shading)
        self._occlude_lines = True
        self.show_mesh_lines = True
        self._show_axis_indicator = True
        self.show_axis_ruler = False
        self._interaction_profile = "legacy"
        self.set_interaction_profile(interaction_profile)
        self._thickness_legend: Optional[dict[str, Any]] = None
        self._world_text: list[dict[str, Any]] = []
        self._section_plane: Optional[SectionPlane] = None
        self._section_box = None
        self._entries: dict[int, dict[str, Any]] = {}
        self._selection_callback: Optional[Callable[[SelectionEvent], None]] = None
        self._selection_hover_callback: Optional[Callable[[Optional[SelectionHit]], None]] = None
        self._pick_callback: Optional[Callable[[Pick], None]] = None
        self._hover_callback: Optional[Callable[[Optional[Pick]], None]] = None
        self._pick_prefix = ""
        self._pick_radius = 4
        self._hover_key: Optional[str] = None
        self._highlighted_tags: frozenset[str] = frozenset()
        self._highlight_fill = "#ff8c00"
        self._highlight_outline = "#b45309"
        self._preselected_key: Optional[str] = None
        self._preselection_from_hit = False
        self._selection_config = SelectionConfig()
        self._semantic_selection: tuple[SemanticRef, ...] = ()
        self._visibility_state = VisibilityState()
        self._selection_index: Optional[ProjectedSelectionIndex] = None
        self._selection_index_key: object = None
        self._mouse = (0, 0)
        self._drag = ""
        self._wheel_finish_after_id: Optional[str] = None
        # Scene diagonal for the fixed wheel step; set by fit_to_scene.
        self._wheel_zoom_scale: Optional[float] = None
        self._selection_press: Optional[tuple[int, int]] = None
        self._selection_current: Optional[tuple[int, int]] = None
        self._selection_points: list[tuple[int, int]] = []
        self._selection_dragging = False
        self._selection_press_hit_keys: frozenset[str] = frozenset()
        self._selection_operation = SelectionOperation.REPLACE
        self._selection_modifiers = (False, False, False)
        self._tracked_modifiers = {"shift": False, "ctrl": False, "alt": False}
        self._cycle_candidates: tuple[SelectionHit, ...] = ()
        self._cycle_anchor: Optional[tuple[int, int]] = None
        self._cycle_time = 0.0
        self._cycle_index = -1
        self._legacy_item_counter = 0
        self._animation_cache: list[dict[str, Any]] = []
        self._animation_frame_index = 0
        self._animation_after_id: Optional[str] = None
        self._is_playing_animation = False
        self._animation_handles: list[MeshHandle] = []
        self._animation_entries: dict[int, dict[str, Any]] = {}
        self._animation_frame_active = False
        self._animation_live_hud: Optional[dict[str, Any]] = None
        self._opaque_occluders: list[MeshHandle] = []
        self._closed = False
        self._suspend_redraw = False
        self._backend_diagnostics: tuple[str, ...] = ()
        self._update_scheduler = ViewerScheduler()
        self._update_poll_id: Optional[str] = None

    def submit_update(
        self,
        callback: Callable[..., Any],
        /,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        """Queue an immutable update payload for the owning Tk thread."""

        self._update_scheduler.submit(callback, *args, **kwargs)


    def _poll_updates(self) -> None:
        if self._closed:
            return
        completed = self._update_scheduler.drain()
        if completed:
            self.redraw()
        # Poll worker updates promptly; rendering remains demand-driven.
        self._update_poll_id = self.after(2, self._poll_updates)


    @property
    def backend_name(self) -> str:
        return "gpu"


    @property
    def event_widget(self) -> object:
        return self._host.surface


    def _native_pixel_ratio(self) -> float:
        """Device pixels per logical pixel reported by the toolkit (1 by default)."""

        return 1.0

    @property
    def pixel_ratio(self) -> float:
        """Device pixels per logical pixel used to scale lines, points and the HUD.

        ``ANY3DVIEW_PIXEL_RATIO`` overrides the toolkit's value, which is useful
        for checking a HiDPI layout on a standard display.
        """

        requested = os.environ.get("ANY3DVIEW_PIXEL_RATIO", "").strip()
        try:
            if requested:
                value = float(requested)
            else:
                # Toolkits report dpi / 96 (1.0005 at "96.05 dpi"); snap to the
                # quarter steps operating systems offer (100%, 125%, 150%...).
                value = round(float(self._native_pixel_ratio()) * 4.0) / 4.0
        except (TypeError, ValueError):
            value = 1.0
        return min(8.0, max(0.5, value)) if value == value else 1.0

    def _sync_pixel_ratio(self) -> float:
        """Tell the renderer the current ratio before it draws or picks."""

        ratio = self.pixel_ratio
        renderer = getattr(self, "_renderer", None)
        if renderer is not None and getattr(renderer, "pixel_ratio", ratio) != ratio:
            renderer.pixel_ratio = ratio
            renderer.pick_dirty = True
        return ratio

    @property
    def viewport_size(self) -> tuple[int, int]:
        width, height = self._host.framebuffer_size()
        if width <= 1 or height <= 1:
            return self.width, self.height
        return width, height


    def export_view_state(self) -> ViewerState:
        camera = self.camera
        point = lambda value: Point3D(value.x, value.y, value.z)
        plane = self._section_plane
        plane_copy = None if plane is None else SectionPlane(
            point(plane.normal), plane.offset, plane.enabled
        )
        return ViewerState(
            camera_position=point(camera.position),
            camera_target=point(camera.target),
            camera_world_up=point(camera.world_up),
            fov=float(camera.fov),
            near=float(camera.near),
            far=float(camera.far),
            section_plane=plane_copy,
            section_box=getattr(self,"_section_box",None),
            contours=getattr(self,"_contours",None),
            selection_outline=getattr(self,"_selection_outline",(True,False)),
            shadows=getattr(self,"_shadows",("Off",.5)),
            cut_caps=getattr(self,"_cut_caps",(False,True)),
            present_method=getattr(self,"_present_method","bitmap"),
            background=self.bg,
            shading_enabled=self._shading_enabled,
            occlude_lines=self._occlude_lines,
            mesh_lines=self.show_mesh_lines,
            axis_indicator=self._show_axis_indicator,
            axis_ruler=self.show_axis_ruler,
            interaction_profile=self._interaction_profile,
            semantic_selection=self._semantic_selection,
            visibility=self._visibility_state,
            light=deepcopy(self._light),
            selection_config=self._selection_config,
        )


    def apply_view_state(self, state: ViewerState, *, redraw: bool = True) -> None:
        if not isinstance(state, ViewerState):
            raise TypeError("state must be ViewerState")
        if not (0.0 < state.near < state.far):
            raise ValueError("viewer state requires 0 < near < far")
        if not (0.0 < state.fov < math.pi):
            raise ValueError("viewer state fov must be between 0 and pi")
        world_up = as_point(state.camera_world_up).normalized()
        if world_up.length() <= 1.0e-12:
            raise ValueError("viewer state camera_world_up must be non-zero")
        profile = str(state.interaction_profile).strip().lower()
        if profile not in {"legacy", "commercial"}:
            raise ValueError("interaction profile must be 'legacy' or 'commercial'")
        self.camera.world_up = world_up
        self.camera.near = float(state.near)
        self.camera.far = float(state.far)
        self.camera.fov = float(state.fov)
        self.camera.set_target(as_point(state.camera_target))
        self.camera.set_position(as_point(state.camera_position))
        self._section_plane = state.section_plane
        self._section_box = state.section_box
        self.bg = str(state.background)
        self._shading_enabled = bool(state.shading_enabled)
        self._occlude_lines = bool(state.occlude_lines)
        self.show_mesh_lines = bool(state.mesh_lines)
        self._show_axis_indicator = bool(state.axis_indicator)
        self.show_axis_ruler = bool(state.axis_ruler)
        self.set_interaction_profile(profile)
        if state.light is not None:
            self._light = deepcopy(state.light)
        if state.selection_config is not None:
            self._selection_config = state.selection_config
        self._semantic_selection = semantic_refs(state.semantic_selection)
        self._visibility_state = state.visibility
        self._renderer.pick_dirty = True
        self._selection_index = None
        if redraw:
            self.redraw()


    def project_point(self, point: object) -> Optional[tuple[float, float, float]]:
        value = as_point(point)
        width, height = self.viewport_size
        projected = self.camera.project_point(value, width, height)
        if projected is None:
            return None
        _right, _up, forward = self.camera.basis()
        depth = (value - self.camera.position).dot(forward)
        return float(projected[0]), float(projected[1]), float(depth)


    def _project_world_points(self, world, frame):
        """Vectorized project_point over a world-space point array.

        Returns ``(screen, visible)`` where screen rows are ``(x, y, depth)``
        and visible marks rows strictly between the camera's near and far
        planes, matching project_point's ``None`` contract.
        """
        camera = (np.asarray(world, dtype=float).reshape((-1, 3)) - frame.origin) @ frame.basis.T
        depth = camera[:, 2]
        visible = (depth > frame.near) & (depth < frame.far)
        safe = np.where(visible, depth, 1.0)
        x = (camera[:, 0] * frame.scale / frame.aspect / safe + 1.0) * 0.5 * frame.width
        y = (1.0 - camera[:, 1] * frame.scale / safe) * 0.5 * frame.height
        return np.stack((x, y, depth), axis=1), visible

    def _project_point_with_frame(self, point, frame):
        """Single-point projection reusing frame-local camera state."""
        value = as_point(point)
        camera = (np.asarray(value.to_tuple()) - frame.origin) @ frame.basis.T
        depth = float(camera[2])
        if depth <= frame.near or depth >= frame.far:
            return None
        return (
            float((camera[0] * frame.scale / frame.aspect / depth + 1.0) * 0.5 * frame.width),
            float((1.0 - camera[1] * frame.scale / depth) * 0.5 * frame.height),
            depth,
        )

    def project_points(
        self, points: Iterable[object]
    ) -> tuple[Optional[tuple[float, float, float]], ...]:
        return tuple(self.project_point(point) for point in points)


    def screen_ray(self, x: float, y: float) -> tuple[Point3D, Point3D]:
        width, height = self.viewport_size
        return self.camera.screen_ray(x, y, width, height)


    def unproject_to_plane(
        self,
        x: float,
        y: float,
        plane_point: object,
        plane_normal: object,
    ) -> Optional[Point3D]:
        width, height = self.viewport_size
        return self.camera.unproject_to_plane(
            x, y, width, height, as_point(plane_point), as_point(plane_normal)
        )


    @property
    def capabilities(self) -> ViewerCapabilities:
        return GPU_CAPABILITIES


    @property
    def backend_diagnostics(self) -> tuple[str, ...]:
        """Why this backend is not the one (or not as capable as the one) requested.

        Includes quality features the renderer had to give up at run time, such
        as order-independent transparency or multisampling, so a degradation is
        reported rather than silent.
        """

        renderer_notes = getattr(getattr(self, "_renderer", None), "diagnostics", ())
        return self._backend_diagnostics + tuple(
            note for note in renderer_notes if note not in self._backend_diagnostics
        )


    @property
    def section_plane(self) -> Optional[SectionPlane]:
        return self._section_plane


    @property
    def light(self) -> Light:
        return self._light


    @property
    def interaction_profile(self) -> str:
        return self._interaction_profile


    @property
    def selection_config(self) -> SelectionConfig:
        return self._selection_config


    @property
    def semantic_selection(self) -> tuple[SemanticRef, ...]:
        return self._semantic_selection


    @property
    def visibility_state(self) -> VisibilityState:
        return self._visibility_state


    def set_semantic_selection(self, values: Sequence[SemanticRef]) -> None:
        self._semantic_selection = semantic_refs(values)
        self._renderer.pick_dirty = True
        self._selection_index = None
        self._apply_highlight_masks()


    def set_visibility_state(self, state: VisibilityState) -> None:
        if not isinstance(state, VisibilityState):
            raise TypeError("state must be VisibilityState")
        self._visibility_state = state
        self._renderer.pick_dirty = True
        self._selection_index = None
        self._selection_index_key = None
        self._apply_highlight_masks()


    def _semantic_binding_visible(self, binding: Optional[PickBinding]) -> bool:
        # Called once per projected primitive: do not build a default state
        # per call (a getattr default is evaluated even when unused).
        state = getattr(self, "_visibility_state", None) or _DEFAULT_VISIBILITY
        if state.is_default:
            return True
        return state.accepts(() if binding is None else binding.owners)


    def set_light(
        self,
        direction: Optional[Point3D] = None,
        ambient: Optional[float] = None,
        diffuse: Optional[float] = None,
        specular: Optional[float] = None,
        shininess: Optional[float] = None,
        follow_camera: Optional[bool] = None,
        enabled: Optional[bool] = None,
    ) -> None:
        if direction is not None:
            value = as_point(direction).normalized()
            if value.length() > 0.0:
                self._light.direction = value
        if ambient is not None:
            self._light.ambient = float(ambient)
        if diffuse is not None:
            self._light.diffuse = float(diffuse)
        if specular is not None:
            self._light.specular = float(specular)
        if shininess is not None:
            self._light.shininess = max(1.0, float(shininess))
        if follow_camera is not None:
            self._light.follow_camera = bool(follow_camera)
        if enabled is not None:
            self._light.enabled = bool(enabled)
        self.redraw()


    def set_shading(self, enabled: bool = True) -> None:
        self._shading_enabled = bool(enabled)
        self.redraw()


    def set_occlude_lines(self, enabled: bool = True) -> None:
        self._occlude_lines = bool(enabled)
        self._renderer.pick_dirty = True
        self._selection_index = None
        self.redraw()


    def set_background(self, color: str) -> None:
        self.bg = str(color)
        self.redraw()


    def set_mesh_lines(self, visible: bool = True) -> None:
        self.show_mesh_lines = bool(visible)
        self._renderer.pick_dirty = True
        self._selection_index = None
        self.redraw()


    def set_axis_indicator(self, visible: bool = True) -> None:
        self._show_axis_indicator = bool(visible)
        self.redraw()


    def set_axis_ruler(self, visible: bool = True) -> None:
        self.show_axis_ruler = bool(visible)
        self.redraw()


    def set_interaction_profile(self, profile: str) -> None:
        value = str(profile).strip().lower()
        if value not in {"legacy", "commercial"}:
            raise ValueError("interaction profile must be 'legacy' or 'commercial'")
        self._interaction_profile = value


    @property
    def renderer_diagnostics(self) -> dict[str, int]:
        return {
            "draw_calls": self._renderer.draw_calls,
            "frame_count": self._renderer.frame_count,
            "geometry_uploads": self._renderer.geometry_uploads,
            "palette_updates": getattr(self._renderer,"palette_updates",0),
            "appearance_updates": getattr(self._renderer,"appearance_updates",0),
            "retained_meshes": len(self._entries),
            "hud_uploads": self._hud.uploads,
        }


    def _display_entries(self) -> dict[int, dict[str, Any]]:
        """Entries backing the currently visible live or animation frame."""

        if getattr(self, "_animation_frame_active", False):
            return self._animation_entries
        return self._entries


    def _display_primitive_count(self, limit: Optional[int] = None) -> int:
        total = 0
        for entry in self._display_entries().values():
            handle = entry["handle"]
            for _chunk_id, mesh in [(None, handle.mesh), *handle.chunks]:
                total += (
                    mesh.triangle_count
                    + (0 if mesh.lines is None else len(mesh.lines))
                    + (0 if mesh.point_indices is None else len(mesh.point_indices))
                )
                if limit is not None and total > limit:
                    return total
        return total


    def _cancel_interaction(self, _event: Optional[object] = None) -> None:
        gizmo=getattr(self,"_section_gizmo",None)
        if gizmo is not None:gizmo.cancel()
        visible_interaction = bool(self._drag or self._selection_dragging)
        self._drag = ""
        self._selection_press = None
        self._selection_current = None
        self._selection_points = []
        self._selection_dragging = False
        self._selection_press_hit_keys = frozenset()
        self._selection_operation = SelectionOperation.REPLACE
        self._selection_modifiers = (False, False, False)
        # Idle focus transfer changes no pixels. In a software host an
        # unconditional redraw here delays the newly focused control.
        if visible_interaction:
            self.redraw()


    def _focus_out(self, event: object) -> None:
        for key in self._tracked_modifiers:
            self._tracked_modifiers[key] = False
        self._cancel_interaction(event)


    def _press(self, event: object, mode: str) -> None:
        self._mouse = (int(event.x), int(event.y))
        self._drag = mode


    def _motion(self, event: object) -> None:
        x, y = int(event.x), int(event.y)
        dx, dy = x - self._mouse[0], y - self._mouse[1]
        self._mouse = (x, y)
        if self._drag == "orbit":
            self.camera.orbit(-0.008 * dx, 0.008 * dy)
        elif self._drag == "pan":
            width, height = self._host.framebuffer_size()
            self.camera.pan_view_pixels(dx, dy, width, height)
        self._renderer.pick_dirty = True
        self._selection_index = None
        self.redraw()


    def _release(self, _event: object) -> None:
        self._drag = ""


    def _zoom(self, factor: float) -> None:
        self.camera.zoom(factor)
        self._renderer.pick_dirty = True
        self._selection_index = None
        self.redraw()
        self._schedule_wheel_finish()


    #: Fraction of the scene diagonal moved per wheel notch.
    wheel_zoom_step_fraction: float = 0.05

    def _wheel_zoom(self, notches: float) -> None:
        """Fixed-step wheel zoom: ``notches`` > 0 moves the camera forward.

        Each notch moves the camera the same world distance, independent of
        how close it is to the orbit target; the target is pushed ahead of
        the camera when reached. The step is a fraction of the scene size
        measured by the last :meth:`fit_to_scene`, so wheel input never
        scans geometry. Before any fit, the step is fixed at a tenth of the
        camera distance at the first wheel event and kept until a fit.
        """

        notches = float(notches)
        if not math.isfinite(notches) or notches == 0.0:
            return
        scale = getattr(self, "_wheel_zoom_scale", None)
        if scale is None:
            scale = self._wheel_zoom_scale = (
                2.0 * self.camera.distance
            )
        step = max(self.camera.near * 2.0, self.wheel_zoom_step_fraction * scale)
        self.camera.dolly(notches * step, min_distance=step)
        self._renderer.pick_dirty = True
        self._selection_index = None
        self.redraw()
        self._schedule_wheel_finish()


    def _schedule_wheel_finish(self) -> None:
        if self._wheel_finish_after_id is not None:
            try:
                self.after_cancel(self._wheel_finish_after_id)
            except RuntimeError:
                pass
        self._wheel_finish_after_id = self.after(120, self._finish_wheel_zoom)


    def _finish_wheel_zoom(self) -> None:
        """Restore precise screen-space overlays after wheel input settles."""

        self._wheel_finish_after_id = None
        if not self._closed:
            self.redraw()


    def _on_modifier_key(self, event: object) -> None:
        keysym = str(getattr(event, "keysym", "")).lower()
        pressed = str(getattr(event, "type", "")) in {"2", "KeyPress"}
        if keysym.startswith("shift"):
            self._tracked_modifiers["shift"] = pressed
        elif keysym.startswith("control"):
            self._tracked_modifiers["ctrl"] = pressed
        elif keysym.startswith(("alt", "option", "meta")):
            self._tracked_modifiers["alt"] = pressed


    @staticmethod
    def _windows_alt_is_down() -> bool:
        try:
            import ctypes

            return bool(ctypes.windll.user32.GetKeyState(0x12) & 0x8000)
        except (AttributeError, OSError):  # pragma: no cover - unusual runtime
            return True


    def _event_modifiers(self, event: object) -> tuple[bool, bool, bool]:
        state = int(getattr(event, "state", 0) or 0)
        shift = bool(state & 0x0001)
        ctrl = bool(state & 0x0004)
        if sys.platform == "win32":
            # Tk's low Mod1 bit is present on ordinary Windows mouse events;
            # only the high bit, confirmed against the physical key, is Alt.
            alt = bool(state & 0x20000) and self._windows_alt_is_down()
        else:
            alt = bool(state & (0x0008 | 0x20000))
        if sys.platform == "darwin":
            shift = shift or self._tracked_modifiers["shift"]
            ctrl = ctrl or self._tracked_modifiers["ctrl"]
            alt = alt or self._tracked_modifiers["alt"]
        return shift, ctrl, alt


    @staticmethod
    def _operation_from_modifiers(
        shift: bool, ctrl: bool, alt: bool
    ) -> SelectionOperation:
        if alt:
            return SelectionOperation.REMOVE
        if ctrl:
            return SelectionOperation.TOGGLE
        if shift:
            return SelectionOperation.ADD
        return SelectionOperation.REPLACE


    def _drag_select(self, event: object) -> None:
        if self._interaction_profile == "legacy":
            point = (int(event.x), int(event.y))
            self._selection_current = point
            if self._selection_press is not None:
                self._selection_dragging = math.hypot(
                    point[0] - self._selection_press[0],
                    point[1] - self._selection_press[1],
                ) >= self._selection_config.drag_threshold_px * self.pixel_ratio
            self._motion(event)
            return
        if self._selection_press is None or self._selection_config.tool is SelectionTool.SINGLE:
            return
        point = (int(event.x), int(event.y))
        self._selection_current = point
        if not self._selection_dragging:
            self._selection_dragging = math.hypot(
                point[0] - self._selection_press[0], point[1] - self._selection_press[1]
            ) >= self._selection_config.drag_threshold_px * self.pixel_ratio
        if self._selection_dragging and self._selection_config.tool is SelectionTool.LASSO:
            previous = self._selection_points[-1]
            if math.hypot(point[0] - previous[0], point[1] - previous[1]) >= 3.0:
                self._selection_points.append(point)
        if self._selection_dragging:
            self._redraw_selection_drag()


    def _release_select(self, event: object) -> None:
        if self._interaction_profile == "legacy":
            start = self._selection_press
            dragged = self._selection_dragging
            self._release(event)
            self._selection_press = None
            self._selection_current = None
            self._selection_dragging = False
            if start is not None and not dragged:
                self._emit_click(
                    (int(event.x), int(event.y)), self._selection_operation
                )
            self._selection_operation = SelectionOperation.REPLACE
            self._selection_modifiers = (False, False, False)
            return
        start = self._selection_press
        if start is None:
            return
        end = (int(event.x), int(event.y))
        operation = self._selection_operation
        if self._selection_dragging:
            if self._selection_config.tool is SelectionTool.LASSO:
                points = tuple((*self._selection_points, end))
                hits = self.query_lasso(points)
                if self._selection_press_hit_keys:
                    hits = tuple(
                        hit for hit in hits
                        if hit.key not in self._selection_press_hit_keys
                    )
                value = SelectionEvent(
                    SelectionGesture.LASSO, operation, hits=hits,
                    start=start, end=end, points=points,
                )
            else:
                crossing = bool(self._selection_config.directional and end[0] < start[0])
                hits = self.query_rectangle(start, end, crossing=crossing)
                if self._selection_press_hit_keys:
                    hits = tuple(
                        hit for hit in hits
                        if hit.key not in self._selection_press_hit_keys
                    )
                value = SelectionEvent(
                    SelectionGesture.CROSSING if crossing else SelectionGesture.WINDOW,
                    operation, hits=hits, start=start, end=end,
                )
            if self._selection_callback is not None:
                self._selection_callback(value)
        elif not self._selection_config.click_on_press:
            self._emit_click(end, operation)
        self._selection_press = None
        self._selection_current = None
        self._selection_points = []
        self._selection_dragging = False
        self._selection_press_hit_keys = frozenset()
        self._selection_operation = SelectionOperation.REPLACE
        self._selection_modifiers = (False, False, False)
        self.redraw()


    def _emit_click(
        self, point: tuple[int, int], operation: SelectionOperation
    ) -> tuple[SelectionHit, ...]:
        now = time.monotonic()
        repeat_anchor = (
            self._cycle_anchor is not None
            and math.hypot(point[0] - self._cycle_anchor[0], point[1] - self._cycle_anchor[1])
            <= self._selection_config.cycle_radius_px * self.pixel_ratio
            and (now - self._cycle_time) * 1000.0
            <= self._selection_config.cycle_timeout_ms
        )
        query_config = (
            replace(self._selection_config, depth=SelectionDepth.THROUGH)
            if repeat_anchor and self._display_primitive_count(_CPU_POINT_STACK_LIMIT)
            > _CPU_POINT_STACK_LIMIT
            else self._selection_config
        )
        previous_candidates = self._cycle_candidates
        candidates = self.query_point(*point, config=query_config)
        same = (
            candidates == self._cycle_candidates
            and repeat_anchor
        )
        expanded_stack = bool(
            repeat_anchor
            and len(previous_candidates) == 1
            and len(candidates) > 1
            and previous_candidates[0].key == candidates[0].key
        )
        if expanded_stack:
            self._cycle_index = 1
        elif same and candidates:
            self._cycle_index = (self._cycle_index + 1) % len(candidates)
        else:
            self._cycle_index = 0 if candidates else -1
        self._cycle_candidates = candidates
        self._cycle_anchor = point
        self._cycle_time = now
        hits = () if self._cycle_index < 0 else (candidates[self._cycle_index],)
        if self._selection_callback is not None:
            self._selection_callback(SelectionEvent(
                SelectionGesture.CLICK, operation, hits=hits, candidates=candidates,
                start=point, end=point, cycle_index=max(0, self._cycle_index),
                cycle_total=len(candidates),
            ))
        if self._pick_callback is not None:
            if self._pick_prefix:
                hit = next(
                    (value for value in candidates if value.key.startswith(self._pick_prefix)),
                    None,
                )
            else:
                hit = hits[0] if hits else None
            modifiers = getattr(self, "_selection_modifiers", None)
            if modifiers is None:
                modifiers = (
                    operation is SelectionOperation.ADD,
                    operation is SelectionOperation.TOGGLE,
                    operation is SelectionOperation.REMOVE,
                )
            self._pick_callback(Pick(
                "" if hit is None else hit.key,
                -1 if hit is None else hit.item,
                point[0], point[1],
                *modifiers,
            ))
        return hits


    def _hover_select(self, event: object) -> None:
        if self._selection_dragging or self._drag:
            return
        # Hover needs only the front primitive.  Without a legacy tag prefix
        # the cached GPU ID target answers it at any scene size, so the CPU
        # depth-stack index is not rebuilt after every camera change.
        hits = self.query_point(
            int(event.x), int(event.y), front_only=not self._pick_prefix
        )
        hit = hits[0] if hits else None
        key = None if hit is None else hit.key
        if key == self._hover_key:
            return
        self._hover_key = key
        self._set_hit_preselection(key)
        if self._selection_hover_callback is not None:
            self._selection_hover_callback(hit)
        if self._hover_callback is not None:
            legacy_hit = (
                next(
                    (value for value in hits if value.key.startswith(self._pick_prefix)),
                    None,
                )
                if self._pick_prefix else hit
            )
            self._hover_callback(None if legacy_hit is None else Pick(
                legacy_hit.key, legacy_hit.item, int(event.x), int(event.y)
            ))


    def set_selection_callback(
        self, callback: Optional[Callable[[SelectionEvent], None]]
    ) -> None:
        self._selection_callback = callback


    def configure_selection(
        self,
        callback: Optional[Callable[[SelectionEvent], None]],
        *,
        hover_callback: Optional[Callable[[Optional[SelectionHit]], None]] = None,
        config: Optional[SelectionConfig] = None,
        **_options: object,
    ) -> None:
        """Configure semantic selection while retaining the software API shape."""

        self._selection_callback = callback
        self._selection_hover_callback = hover_callback
        if config is not None:
            if not isinstance(config, SelectionConfig):
                raise TypeError("config must be SelectionConfig")
            self._selection_config = config


    def update_selection_config(self, **changes: Any) -> SelectionConfig:
        self._selection_config = replace(self._selection_config, **changes)
        self._cycle_candidates = ()
        self._cycle_anchor = None
        return self._selection_config


    def set_pick_callback(
        self,
        callback: Optional[Callable[[Pick], None]],
        *,
        prefix: str = "",
        radius: Optional[int] = None,
    ) -> None:
        self._pick_callback = callback
        self._pick_prefix = str(prefix)
        if radius is not None:
            self._pick_radius = max(0, int(radius))


    def set_hover_callback(
        self, callback: Optional[Callable[[Optional[Pick]], None]]
    ) -> None:
        self._hover_callback = callback
        self._hover_key = None


    def pick_at(self, x: int, y: int) -> Optional[str]:
        selection_filter = (
            SelectionFilter(key_prefixes=(self._pick_prefix,))
            if self._pick_prefix else None
        )
        hits = self.query_point(x, y, selection_filter=selection_filter,
                                radius=self._pick_radius)
        return hits[0].key if hits else None


    def _apply_highlight_masks(self) -> None:
        selected_keys = set(self._highlighted_tags)
        selected_keys.update(
            self._semantic_key(value)
            for value in getattr(self, "_semantic_selection", ())
        )
        preselected_key = (
            self._preselected_key
            if self._preselected_key not in selected_keys
            else None
        )
        for entry in self._display_entries().values():
            handle: MeshHandle = entry["handle"]
            if handle.removed:
                continue
            entry_tags = set(entry.get("tags", ()))
            masks = self._semantic_masks_for_mesh(
                handle.mesh,
                entry.get("owners"),
                entry.get("owner_resolver"),
                entry,
                entry_tags,
                selected_keys,
                preselected_key,
            )
            if hasattr(self._renderer, "set_semantic_masks"):
                self._renderer.set_semantic_masks(handle, **masks)
            else:  # compatibility with 0.4 renderer doubles
                self._renderer.set_highlighted_elements(
                    handle,
                    np.union1d(masks["selected_elements"], masks["preselected_elements"]),
                )
            chunk_caches = entry.setdefault("chunk_semantics", {})
            current_chunks = set()
            for chunk_id, mesh, owners, resolver in handle.chunk_records:
                current_chunks.add(chunk_id)
                cache = chunk_caches.setdefault(chunk_id, {})
                chunk_masks = self._semantic_masks_for_mesh(
                    mesh,
                    owners,
                    resolver,
                    cache,
                    entry_tags,
                    selected_keys,
                    preselected_key,
                )
                chunk_resolvable = owners is not None or bool(entry_tags)
                if hasattr(self._renderer, "set_chunk_pickable"):
                    self._renderer.set_chunk_pickable(
                        handle, chunk_id, chunk_resolvable
                    )
                if (
                    (chunk_resolvable or not self._visibility_state.is_default)
                    and hasattr(self._renderer, "set_chunk_semantic_masks")
                ):
                    self._renderer.set_chunk_semantic_masks(
                        handle, chunk_id, **chunk_masks
                    )
                elif hasattr(self._renderer, "clear_chunk_semantic_masks"):
                    self._renderer.clear_chunk_semantic_masks(handle, chunk_id)
            for stale_id in set(chunk_caches) - current_chunks:
                chunk_caches.pop(stale_id, None)
        self.redraw()


    # Uncached selected application keys above this count use the bulk path.
    _BULK_SEMANTIC_KEY_THRESHOLD = 8

    def _semantic_masks_for_mesh(
        self,
        mesh: MeshArrays,
        table: object,
        resolver: Optional[Callable[..., object]],
        cache: dict[str, Any],
        entry_tags: set[str],
        selected_keys: set[str],
        preselected_key: Optional[str],
    ) -> dict[str, np.ndarray]:
        """Build compact masks for one primary mesh or incremental chunk."""

        selected, preselected, hidden = (
            {"elements": [], "lines": [], "points": []} for _ in range(3)
        )
        if isinstance(table, PackedOwnerTable):
            # Pure application tables have an exact, bounded public-key set.
            # Model-domain rows may resolve dynamically, so keep their full
            # selected-key path. Compute per call to follow semantic updates.
            mesh_selected_keys = selected_keys
            pure = not np.any(table.domains == 0)
            if pure:
                available_keys = set(table.string_keys)
                numeric_rows = (table.domains == 1) & (table.string_slots == np.iinfo(np.uint32).max)
                numeric_keys = {int(value) for value in table.numeric_ids[numeric_rows]}
                mesh_selected_keys = selected_keys & available_keys
                for key in selected_keys - mesh_selected_keys:
                    try:
                        if int(key) in numeric_keys:
                            mesh_selected_keys.add(key)
                    except (TypeError, ValueError):
                        pass
            # Bulk lookups are shared by the three primitive kinds of this call.
            bulk = None  # (keys, row mask, exact keys) shared across kinds
            for primitive_kind, suffix in (
                ("triangle", "elements"),
                ("line", "lines"),
                ("point", "points"),
            ):
                semantic = cache.setdefault(f"semantic_{suffix}", {})
                hit_values = cache.setdefault(f"hit_{suffix}", {})
                uncached: list[str] = []
                for key in mesh_selected_keys:
                    values = semantic.get(key)
                    if values is None:
                        uncached.append(key)
                    elif len(values):
                        selected[suffix].append(values)
                if pure and len(uncached) > self._BULK_SEMANTIC_KEY_THRESHOLD:
                    # Many selected application keys (drag selection): resolve
                    # them together instead of one scan per key. The key list
                    # is iterated in the same order for each kind, so equal
                    # lists reuse the row mask.
                    if bulk is None or bulk[0] != uncached:
                        bulk = (uncached, *self._selected_application_rows(table, uncached))
                    values = self._primitives_for_owner_rows(
                        mesh, table, bulk[1], primitive_kind
                    )
                    if values is not None:  # None: unsupported CSR, use per key
                        if len(values):
                            selected[suffix].append(values)
                        uncached = bulk[2]
                for key in uncached:
                    values = self._semantic_primitives_for_key(
                        mesh, table, resolver, key, primitive_kind
                    )
                    semantic[key] = values
                    if len(values):
                        selected[suffix].append(values)
                if preselected_key is not None:
                    values = hit_values.get(preselected_key)
                    if (
                        values is None
                        and getattr(self, "_preselection_from_hit", False)
                    ):
                        values = np.empty(0, dtype=np.uint32)
                    if values is None:
                        values = semantic.get(preselected_key)
                    if values is None:
                        values = self._semantic_primitives_for_key(
                            mesh, table, resolver, preselected_key, primitive_kind
                        )
                        semantic[preselected_key] = values
                    if len(values):
                        preselected[suffix].append(values)
                hidden_values = self._hidden_primitives_for_visibility(
                    mesh, table, resolver, primitive_kind
                )
                if len(hidden_values):
                    hidden[suffix].append(hidden_values)

        counts = {
            "elements": mesh.element_count,
            "lines": 0 if mesh.lines is None else len(mesh.lines),
            "points": 0 if mesh.point_indices is None else len(mesh.point_indices),
        }
        if entry_tags & selected_keys:
            for suffix, count in counts.items():
                if count:
                    selected[suffix].append(np.arange(count, dtype=np.uint32))
        if preselected_key is not None and preselected_key in entry_tags:
            for suffix, count in counts.items():
                if count:
                    preselected[suffix].append(np.arange(count, dtype=np.uint32))

        visibility = getattr(self, "_visibility_state", VisibilityState())
        if not isinstance(table, PackedOwnerTable) and not visibility.is_default:
            hidden_tag_keys = {
                self._semantic_key(value) for value in visibility.hidden
            }
            isolated_tag_keys = {
                self._semantic_key(value) for value in visibility.isolated
            }
            hide_entry = bool(entry_tags & hidden_tag_keys)
            if visibility.isolated or visibility.isolated_kinds:
                hide_entry = hide_entry or not bool(entry_tags & isolated_tag_keys)
            if hide_entry:
                for suffix, count in counts.items():
                    if count:
                        hidden[suffix].append(np.arange(count, dtype=np.uint32))

        def combined(parts: list[np.ndarray]) -> np.ndarray:
            return (
                np.unique(np.concatenate(parts)).astype(np.uint32, copy=False)
                if parts else np.empty(0, dtype=np.uint32)
            )

        masks = {
            f"selected_{suffix}": combined(selected[suffix])
            for suffix in ("elements", "lines", "points")
        }
        masks.update({
            f"preselected_{suffix}": combined(preselected[suffix])
            for suffix in ("elements", "lines", "points")
        })
        masks.update({
            f"hidden_{suffix}": combined(hidden[suffix])
            for suffix in ("elements", "lines", "points")
        })
        return masks


    @staticmethod
    def _semantic_key(value: SemanticRef) -> str:
        return (
            f"{value.model_id}:{value.kind}:{value.key}"
            if value.source == "model"
            else str(value.key)
        )


    def _hidden_primitives_for_visibility(
        self,
        mesh: MeshArrays,
        table: PackedOwnerTable,
        resolver: Optional[Callable[..., object]],
        primitive_kind: str,
    ) -> np.ndarray:
        state = getattr(self, "_visibility_state", VisibilityState())
        if state.is_default:
            return np.empty(0, dtype=np.uint32)
        explicitly_hidden = np.zeros(table.owner_count, dtype=np.uint8)
        isolated = np.zeros(table.owner_count, dtype=np.uint8)
        for row in range(table.owner_count):
            try:
                ref = SemanticRef.from_owner(table.owner(row, resolver))
            except (TypeError, ValueError):
                continue
            explicitly_hidden[row] = (
                ref in state.hidden or ref.kind in state.hidden_kinds
            )
            isolated[row] = (
                ref in state.isolated or ref.kind in state.isolated_kinds
            )
        indices = getattr(table, f"{primitive_kind}_indices")
        offsets = getattr(table, f"{primitive_kind}_offsets")
        primitive_count = max(0, len(offsets) - 1)
        if primitive_count == 0:
            return np.empty(0, dtype=np.uint32)
        counts = np.diff(offsets.astype(np.int64, copy=False))
        primitives = np.repeat(np.arange(primitive_count, dtype=np.int64), counts)
        explicit_counts = (
            np.bincount(
                primitives,
                weights=explicitly_hidden[indices],
                minlength=primitive_count,
            )
            if len(indices) else np.zeros(primitive_count)
        )
        hidden_values = explicit_counts > 0
        if state.isolated or state.isolated_kinds:
            isolated_counts = (
                np.bincount(
                    primitives,
                    weights=isolated[indices],
                    minlength=primitive_count,
                )
                if len(indices) else np.zeros(primitive_count)
            )
            hidden_values |= isolated_counts == 0
        values = np.flatnonzero(hidden_values).astype(np.uint32, copy=False)
        if primitive_kind == "triangle" and mesh.triangle_to_element is not None:
            values = mesh.triangle_to_element[values]
        return np.unique(values).astype(np.uint32, copy=False)


    @staticmethod
    def _semantic_primitives_for_key(
        mesh: MeshArrays,
        table: PackedOwnerTable,
        resolver: Optional[Callable[..., object]],
        key: str,
        primitive_kind: str,
    ) -> np.ndarray:
        """Resolve one semantic key with a single vectorized ownership scan.

        The previous eager inverse compared every unique owner against the
        complete primitive map, which became quadratic for one-owner-per-FE-
        element scenes.  Hits populate this cache in O(1); an application-set
        key that has not been hit pays one O(n) packed-array scan.
        """

        indices = getattr(table, f"{primitive_kind}_indices")
        offsets = getattr(table, f"{primitive_kind}_offsets")
        if not len(indices):
            return np.empty(0, dtype=np.uint32)
        rows: list[int] = []
        try:
            string_slot = table.string_keys.index(str(key))
        except ValueError:
            string_slot = -1
        if string_slot >= 0:
            mask = (table.domains == 1) & (table.string_slots == string_slot)
            rows.extend(np.flatnonzero(mask).tolist())
        try:
            numeric_key = int(key)
        except (TypeError, ValueError):
            numeric_key = -1
        if numeric_key >= 0:
            mask = (
                (table.domains == 1)
                & (table.string_slots == np.iinfo(np.uint32).max)
                & (table.numeric_ids == numeric_key)
            )
            rows.extend(np.flatnonzero(mask).tolist())
        # Model/resolver identities need their public string representation;
        # resolve rows lazily only when the packed application columns did not
        # identify the requested key. Application rows have already been
        # checked exactly by their packed columns. Reconstructing them on a
        # miss only scans unrelated edge/point batches for a selected face.
        if not rows:
            for row in np.flatnonzero(table.domains == 0).tolist():
                owner = table.owner(row, resolver)
                owner_key = (
                    owner.key if isinstance(owner, PickOwner)
                    else f"{owner.model_id}:{owner.kind}:{owner.id}"
                )
                if owner_key == key:
                    rows.append(row)
        if not rows:
            return np.empty(0, dtype=np.uint32)
        counts = np.diff(offsets.astype(np.int64, copy=False))
        primitives = np.repeat(np.arange(len(counts), dtype=np.int64), counts)
        matches = np.isin(indices, np.asarray(rows, np.uint32))
        owned_primitives = primitives[matches]
        if primitive_kind == "triangle":
            mapping = (
                np.arange(mesh.triangle_count, dtype=np.uint32)
                if mesh.triangle_to_element is None else mesh.triangle_to_element
            )
            owned_primitives = owned_primitives[owned_primitives < len(mapping)]
            owned_primitives = mapping[owned_primitives]
        return np.unique(owned_primitives).astype(np.uint32, copy=False)


    @staticmethod
    def _selected_application_rows(
        table: PackedOwnerTable,
        keys: Sequence[str],
    ) -> tuple[np.ndarray, list[str]]:
        """Mark every application owner row matched by any of ``keys``.

        Uses the same matching rules as ``_semantic_primitives_for_key``: a
        string owner matches its exact key and a numeric owner matches
        ``int(key) >= 0``. Returns the boolean row mask plus keys whose integer
        value does not fit the packed uint64 column; those must keep using the
        exact per-key path. Only valid for tables without model-domain rows.
        """

        none = np.iinfo(np.uint32).max
        wanted = {str(key) for key in keys}
        # Only the first occurrence of a string owns its slot, like index().
        slot_selected = np.zeros(len(table.string_keys), dtype=bool)
        seen: set[str] = set()
        for slot, value in enumerate(table.string_keys):
            if value not in seen:
                seen.add(value)
                slot_selected[slot] = value in wanted
        numeric: set[int] = set()
        exact_keys: list[str] = []
        for key in keys:
            try:
                value = int(key)
            except (TypeError, ValueError):
                continue
            if value < 0:
                continue
            if value >= 1 << 64:
                exact_keys.append(key)
            else:
                numeric.add(value)
        rows = np.zeros(table.owner_count, dtype=bool)
        application = table.domains == 1
        if slot_selected.any():
            string_rows = (
                application
                & (table.string_slots != none)
                & (table.string_slots < len(slot_selected))
            )
            rows[string_rows] = slot_selected[table.string_slots[string_rows]]
        if numeric:
            numeric_rows = application & (table.string_slots == none)
            rows |= numeric_rows & np.isin(
                table.numeric_ids, np.fromiter(numeric, dtype=np.uint64, count=len(numeric))
            )
        return rows, exact_keys


    @staticmethod
    def _primitives_for_owner_rows(
        mesh: MeshArrays,
        table: PackedOwnerTable,
        rows: np.ndarray,
        primitive_kind: str,
    ) -> Optional[np.ndarray]:
        """Return sorted unique mask values of primitives owned by ``rows``.

        One pass over the packed indices plus a binary search (searchsorted)
        per matching entry, then a sort for uniqueness. The array lengths
        bound memory usage regardless of the index values. Returns ``None`` for an invalid or unsupported layout
        (non-integer dtypes, wrong shapes, offsets not starting at 0, ending at
        ``len(indices)`` or non-decreasing, indices outside ``rows``) so the
        caller keeps the per-key behavior.
        """

        indices = getattr(table, f"{primitive_kind}_indices")
        offsets = getattr(table, f"{primitive_kind}_offsets")
        if not (
            isinstance(indices, np.ndarray) and isinstance(offsets, np.ndarray)
            and isinstance(rows, np.ndarray)
            and indices.ndim == 1 and offsets.ndim == 1 and rows.ndim == 1
            and indices.dtype.kind in "iu" and offsets.dtype.kind in "iu"
            and rows.dtype == np.bool_
            and len(offsets) >= 1 and len(rows) == table.owner_count
            and int(offsets[0]) == 0 and int(offsets[-1]) == len(indices)
            and bool(np.all(offsets[1:] >= offsets[:-1]))
        ):
            return None
        if not len(indices):
            return np.empty(0, dtype=np.uint32)
        if int(indices.min()) < 0 or int(indices.max()) >= len(rows):
            return None
        positions = np.flatnonzero(rows[indices])
        owned = np.searchsorted(offsets, positions, side="right") - 1
        if primitive_kind == "triangle":
            if mesh.triangle_to_element is None:
                owned = owned[owned < mesh.triangle_count]
            else:
                mapping = mesh.triangle_to_element
                owned = mapping[owned[owned < len(mapping)]]
        return np.unique(owned).astype(np.uint32, copy=False)


    @staticmethod
    def _cache_hit_elements(
        handle: MeshHandle,
        entry: dict[str, Any],
        primitive_kind: str,
        primitive: int,
        owners: Sequence[PickOwner],
        *,
        chunk_id: object = None,
    ) -> None:
        if not owners:
            return
        if chunk_id is None:
            mesh = handle.mesh
            cache = entry
        else:
            chunks = dict(handle.chunks)
            mesh = chunks.get(chunk_id)
            if mesh is None:
                return
            cache = entry.setdefault("chunk_semantics", {}).setdefault(
                chunk_id, {}
            )
        limits = {
            "triangle": mesh.triangle_count,
            "line": 0 if mesh.lines is None else len(mesh.lines),
            "point": 0 if mesh.point_indices is None else len(mesh.point_indices),
        }
        if primitive_kind not in limits or primitive < 0 or primitive >= limits[primitive_kind]:
            return
        value_index = (
            int(mesh.triangle_to_element[int(primitive)])
            if primitive_kind == "triangle" and mesh.triangle_to_element is not None
            else int(primitive)
        )
        suffix = {"triangle": "elements", "line": "lines", "point": "points"}[
            primitive_kind
        ]
        semantic = cache.setdefault(f"hit_{suffix}", {})
        value = np.asarray((value_index,), dtype=np.uint32)
        for owner in owners:
            previous = semantic.get(owner.key)
            semantic[owner.key] = (
                value
                if previous is None
                else np.union1d(previous, value).astype(np.uint32, copy=False)
            )


    def set_highlight(
        self,
        tags: Iterable[str],
        fill: Optional[str] = None,
        outline: Optional[str] = None,
    ) -> None:
        self._highlighted_tags = frozenset(str(tag) for tag in tags)
        if fill is not None:
            self._highlight_fill = str(fill)
        if outline is not None:
            self._highlight_outline = str(outline)
        self._apply_highlight_masks()


    def clear_highlight(self) -> None:
        self.set_highlight(())


    def highlighted_tags(self) -> frozenset[str]:
        return self._highlighted_tags


    def set_preselection(self, key: Optional[str]) -> None:
        self._preselected_key = None if key is None else str(key)
        self._preselection_from_hit = False
        self._apply_highlight_masks()


    def _set_hit_preselection(self, key: Optional[str]) -> None:
        """Apply the one picked primitive without scanning packed owner tables."""

        self._preselected_key = None if key is None else str(key)
        self._preselection_from_hit = key is not None
        self._apply_highlight_masks()


    @property
    def preselected_key(self) -> Optional[str]:
        return self._preselected_key


    @staticmethod
    def _near_clip(polygon: np.ndarray, near: float) -> np.ndarray:
        if len(polygon) == 0:
            return polygon
        result: list[np.ndarray] = []
        for index, current in enumerate(polygon):
            following = polygon[(index + 1) % len(polygon)]
            current_inside = current[2] >= near
            following_inside = following[2] >= near
            if current_inside:
                result.append(current)
            if current_inside != following_inside:
                amount = (near - current[2]) / (following[2] - current[2])
                result.append(current + amount * (following - current))
        return np.asarray(result, dtype=np.float64).reshape((-1, 3))


    @staticmethod
    def _far_clip(polygon: np.ndarray, far: float) -> np.ndarray:
        if len(polygon) == 0:
            return polygon
        result: list[np.ndarray] = []
        for index, current in enumerate(polygon):
            following = polygon[(index + 1) % len(polygon)]
            current_inside = current[2] <= far
            following_inside = following[2] <= far
            if current_inside:
                result.append(current)
            if current_inside != following_inside:
                amount = (far - current[2]) / (following[2] - current[2])
                result.append(current + amount * (following - current))
        return np.asarray(result, dtype=np.float64).reshape((-1, 3))


    @staticmethod
    def _packed_binding(table, resolver, primitive_kind, primitive) -> Optional[PickBinding]:
        """The packed row's binding; None when it has no owners or is unreadable.

        Never a tag or mesh fallback, so a non-None result depends only on
        the row's owner indices (and is safe to share between equal rows).
        """
        try:
            owners = table.owners_for(primitive_kind, primitive, resolver)
        except IndexError:
            return None
        converted = tuple(
            owner
            if isinstance(owner, PickOwner)
            else PickOwner(
                f"{owner.model_id}:{owner.kind}:{owner.id}",
                f"geometry.{owner.kind}",
                owner.priority,
                owner,
            )
            for owner in owners
        )
        return PickBinding(converted) if converted else None

    def _selection_binding(
        self,
        handle: MeshHandle,
        entry: dict[str, Any],
        primitive_kind: str,
        primitive: int,
        *,
        chunk_id: object = None,
    ) -> Optional[PickBinding]:
        if chunk_id is None:
            table = entry.get("owners")
            resolver = entry.get("owner_resolver")
        else:
            try:
                table, resolver = handle.chunk_ownership(chunk_id)
            except KeyError:
                return None
        if isinstance(table, PackedOwnerTable):
            binding = self._packed_binding(table, resolver, primitive_kind, primitive)
            if binding is not None:
                return binding
        tags = tuple(entry.get("tags", ()))
        if tags:
            return PickBinding(
                tuple(PickOwner(tag, "tag") for tag in sorted(tags))
            )
        if chunk_id is not None:
            # Chunk-local identity must be supplied explicitly; a local index
            # alone is not stable across replacement and must not be exposed.
            return None
        identity = None
        mesh = handle.mesh
        if primitive_kind == "line" and mesh.line_to_element is not None and mesh.element_ids is not None:
            identity = int(mesh.element_ids[int(mesh.line_to_element[primitive])])
        return PickBinding((PickOwner(f"mesh:{id(handle)}:{primitive_kind}:{primitive}",f"mesh.{primitive_kind}",identity=identity),))


    def _selection_key(self, viewport: tuple[int, int]) -> tuple[object, ...]:
        camera = self.camera
        return (
            viewport,
            camera.position.to_tuple(),
            camera.target.to_tuple(),
            # world_up fixes the camera roll and so the projection basis.
            camera.world_up.to_tuple(),
            camera.fov,
            camera.near,
            camera.far,
            getattr(self, "show_mesh_lines", True),
            getattr(self, "_occlude_lines", True),
            None if self._effective_section is None else self._effective_section.key,
            getattr(self, "_visibility_state", VisibilityState()),
            tuple(
                (
                    identifier,
                    # The projected index consumes geometry, visibility
                    # and ownership only; scalar/appearance-only changes
                    # must not rebuild it.
                    _picking_generations(entry["handle"].generations),
                    entry["handle"].visible,
                    entry["handle"].removed,
                    entry["handle"].deformation_scale,
                )
                for identifier, entry in self._display_entries().items()
            ),
        )


    def _projected_selection_index(self) -> ProjectedSelectionIndex:
        viewport = self._host.framebuffer_size()
        key = self._selection_key(viewport)
        if self._selection_index is not None and key == self._selection_index_key:
            return self._selection_index
        width, height = viewport
        right, up, forward = self.camera.basis()
        basis = np.asarray(
            (right.to_tuple(), up.to_tuple(), forward.to_tuple()), dtype=np.float64
        )
        origin = np.asarray(self.camera.position.to_tuple(), dtype=np.float64)
        scale = 0.5 * height / math.tan(self.camera.fov * 0.5)
        near, far = float(self.camera.near), float(self.camera.far)
        plane = self._effective_section
        projected: list[ProjectedPrimitive] = []
        primitive_id = 0
        # Stacked block math only without an enabled section; every other
        # table (clipped scenes, ragged or lazy rows) takes the row path of
        # the same ``_projected_rows`` generator.
        batched = self._batched_projection and not (plane is not None and plane.enabled)
        frame = (origin, basis.T, scale, near, far, width, height)

        for entry in self._display_entries().values():
            handle: MeshHandle = entry["handle"]
            if handle.removed or not handle.visible:
                continue
            for chunk_id, mesh in [(None, handle.mesh), *handle.chunks]:
                positions = mesh.positions
                if mesh.displacements is not None and handle.deformation_scale:
                    positions = positions + handle.deformation_scale * mesh.displacements
                transform = handle.transform
                world = positions @ transform[:3, :3].T + transform[:3, 3]
                primitive_id = self._project_surfaces(
                    "triangle", handle, entry, mesh, chunk_id, world, frame,
                    plane, batched, projected, primitive_id,
                )
                if mesh.lines is not None and (
                    getattr(self, "show_mesh_lines", True)
                    or not entry.get("appearance", {}).get("mesh_lines", False)
                ):
                    primitive_id = self._project_surfaces(
                        "line", handle, entry, mesh, chunk_id, world, frame,
                        plane, batched, projected, primitive_id,
                    )
                if mesh.point_indices is not None:
                    for point, node in enumerate(mesh.point_indices):
                        position = world[int(node)]
                        if plane is not None and plane.enabled and not plane.contains(position):
                            continue
                        camera_point = ((position[None, :] - origin) @ basis.T)[0]
                        if not near <= camera_point[2] < far:
                            continue
                        binding = (
                            self._selection_binding(
                                handle,
                                entry,
                                "point",
                                point,
                                chunk_id=chunk_id,
                            )
                            if entry.get("appearance", {}).get("pickable", True)
                            else None
                        )
                        if not self._semantic_binding_visible(binding):
                            continue
                        projected.append(
                            ProjectedPrimitive(
                                primitive_id,
                                "point",
                                self._projected_points(camera_point[None, :], frame),
                                (
                                    near
                                    if entry.get("appearance", {}).get("point_overlay", False)
                                    else float(camera_point[2]),
                                ),
                                binding,
                                radius=3.5,
                                layer=float(entry.get("layer", 0)),
                                item=int(entry.get("item", -1)),
                            )
                        )
                        primitive_id += 1
        self._selection_index = self._make_selection_index(projected, width, height)
        self._selection_index_key = key
        return self._selection_index


    def _make_selection_index(
        self, projected: list[ProjectedPrimitive], width: int, height: int
    ) -> ProjectedSelectionIndex:
        """Index the projected primitives; backends may adjust them first."""
        return ProjectedSelectionIndex(projected, width, height)


    # Hosts that opt in (QtViewer) project regular triangle and line tables in
    # stacked float64 blocks. Results equal the scalar loop; see below.
    _batched_projection = False
    _PROJECTION_BLOCK = 8192


    @staticmethod
    def _projected_points(camera_values: np.ndarray, frame: tuple) -> tuple:
        _origin, _basis, scale, _near, _far, width, height = frame
        return tuple(
            (
                0.5 * width + float(point[0] * scale / point[2]),
                0.5 * height - float(point[1] * scale / point[2]),
            )
            for point in camera_values
        )


    @staticmethod
    def _clip_camera_segment(segment: np.ndarray, near: float, far: float):
        """Near then far clip of one camera-space segment (None: rejected)."""
        first_inside = segment[0, 2] >= near
        second_inside = segment[1, 2] >= near
        if not first_inside and not second_inside:
            return None
        if first_inside != second_inside:
            amount = (near - segment[0, 2]) / (segment[1, 2] - segment[0, 2])
            intersection = segment[0] + amount * (segment[1] - segment[0])
            segment[0 if not first_inside else 1] = intersection
        first_inside = segment[0, 2] <= far
        second_inside = segment[1, 2] <= far
        if not first_inside and not second_inside:
            return None
        if first_inside != second_inside:
            amount = (far - segment[0, 2]) / (segment[1, 2] - segment[0, 2])
            intersection = segment[0] + amount * (segment[1] - segment[0])
            segment[0 if not first_inside else 1] = intersection
        return segment


    def _packed_csr_rows(self, handle, entry, kind, chunk_id):
        """``(table, offsets, indices)`` when equal rows may share a binding.

        Only the plain packed, resolver-free path with the stock
        ``_selection_binding`` and structurally standard CSR arrays (1-D,
        unsigned) qualifies. Nothing is scanned: the caller bounds-checks each
        row and shares only a genuine packed binding, so a row that falls back
        (tags, mesh identity, unreadable owners) is never cached.
        """
        if "_selection_binding" in vars(self) or (
            type(self)._selection_binding is not RetainedViewer._selection_binding
        ):
            return None
        if chunk_id is None:
            table = entry.get("owners")
            resolver = entry.get("owner_resolver")
        else:
            try:
                table, resolver = handle.chunk_ownership(chunk_id)
            except KeyError:
                return None
        if type(table) is not PackedOwnerTable or resolver is not None:
            return None
        if kind not in ("triangle", "line"):
            return None
        offsets = getattr(table, f"{kind}_offsets")
        indices = getattr(table, f"{kind}_indices")
        for array in (offsets, indices):
            if not (isinstance(array, np.ndarray) and array.ndim == 1 and array.dtype.kind == "u"):
                return None
        return table, offsets, indices


    def _project_surfaces(
        self, kind, handle, entry, mesh, chunk_id, world, frame, plane,
        batched, projected, primitive_id,
    ) -> int:
        """Append the triangles or lines of one mesh; return the next ordinal.

        ``_projected_rows`` decides which rows survive and supplies their
        screen points and depths; binding, visibility and ordinals are
        handled here once for every table kind and projection route.
        """
        triangle = kind == "triangle"
        table = mesh.triangles if triangle else mesh.lines
        appearance = entry.get("appearance", {})
        columns = 3 if triangle else 2
        # The one regularity check of this table kind.
        regular = (
            batched
            and isinstance(table, np.ndarray)
            and table.ndim == 2
            and table.shape[1] == columns
            and table.dtype.kind in "iu"
        )
        mesh_outline = not triangle and appearance.get("mesh_lines", False)
        bound = appearance.get("pickable", True) and not mesh_outline
        # A mesh outline never has a binding and is skipped by every
        # selection query and by the highlight HUD, so its geometry is never
        # needed; it still consumes its ordinals. Unpickable lines that are
        # not mesh outlines keep their segments: the HUD draws them for
        # their entry tags.
        inert = regular and mesh_outline
        if inert and not self._semantic_binding_visible(None):
            return primitive_id
        rows = self._projected_rows(
            kind, table, mesh, world, frame, plane, regular,
            appearance.get("cull_backface", True) if triangle else False,
            geometry=not inert,
        )
        if inert:
            return primitive_id + sum(1 for _ in rows)
        near = frame[3]
        overlay = not triangle and (
            appearance.get("line_overlay", False)
            or not getattr(self, "_occlude_lines", True)
        )
        layer = float(entry.get("layer", 0))
        item = int(entry.get("item", -1))
        packed = (
            self._packed_csr_rows(handle, entry, kind, chunk_id)
            if bound and regular
            else None
        )
        last_key = last_binding = None
        for row, points, depths in rows:
            binding = None
            if bound:
                key = None
                if packed is not None and 0 <= row < len(packed[1]) - 1:
                    start, stop = int(packed[1][row]), int(packed[1][row + 1])
                    if 0 <= start < stop <= len(packed[2]):
                        key = packed[2][start:stop].tobytes()
                if key is not None and key == last_key:
                    # Equal owner rows of adjacent triangles: reuse the
                    # immutable binding instead of rebuilding identical owners.
                    binding = last_binding
                else:
                    if key is not None:
                        binding = self._packed_binding(packed[0], None, kind, row)
                    # Only a genuine packed binding is ever remembered.
                    last_key, last_binding = (key, binding) if binding is not None else (None, None)
                    if binding is None:
                        binding = self._selection_binding(
                            handle, entry, kind, row, chunk_id=chunk_id
                        )
            if not self._semantic_binding_visible(binding):
                continue
            if triangle:
                primitive = ProjectedPrimitive(
                    primitive_id, "polygon", points, depths, binding,
                    layer=layer, item=item,
                )
            else:
                primitive = ProjectedPrimitive(
                    primitive_id, "segment", points,
                    (near, near) if overlay else depths, binding,
                    radius=2.5, layer=layer, item=item,
                )
            projected.append(primitive)
            primitive_id += 1
        return primitive_id


    def _projected_rows(
        self, kind, table, mesh, world, frame, plane, regular, cull, *, geometry=True
    ):
        """Yield ``(row, points, depths)`` for each surviving triangle or line.

        One clip/cull definition serves every route. ``regular`` tables are
        projected in bounded blocks of stacked float64 arithmetic in the
        scalar operation order: rows wholly between near and far need no
        clipping and the rest run the shared clip. Any other table (enabled
        section, ragged or lazily traversed rows) is visited row by row, and
        a row is yielded before the next is fetched. Rows of inactive
        elements are dropped before any transform. With ``geometry`` false
        only the surviving rows are reported (points and depths are None).
        """
        origin, basis_t, scale, near, far, width, height = frame
        triangle = kind == "triangle"
        mapping = mesh.triangle_to_element if triangle else mesh.line_to_element
        active = mesh.active_elements
        if active is not None and (triangle or mapping is not None):
            active = np.asarray(active)
            if mapping is not None:
                mapping = np.asarray(mapping)
        else:
            active = None

        def live(rows):
            """Activity of the elements of ``rows`` (an index or an array)."""
            return np.asarray(active[rows if mapping is None else mapping[rows]], dtype=bool)

        def clip(camera):
            """Clip one camera-space row to (points, depths); None: dropped."""
            if triangle:
                polygon = self._far_clip(self._near_clip(camera, near), far)
                if len(polygon) < 3:
                    return None
                points = self._projected_points(polygon, frame)
                if cull:
                    # OpenGL's counter-clockwise front face becomes clockwise
                    # after conversion to top-left screen coordinates.
                    total = sum(
                        points[index][0] * points[(index + 1) % len(points)][1]
                        - points[(index + 1) % len(points)][0] * points[index][1]
                        for index in range(len(points))
                    )
                    if total >= -1.0e-9:
                        return None
            else:
                polygon = self._clip_camera_segment(np.array(camera), near, far)
                if polygon is None:
                    return None
                points = self._projected_points(polygon, frame)
            return points, tuple(float(value) for value in polygon[:, 2])

        if not regular:
            clipping = plane is not None and plane.enabled
            for row, indices in enumerate(table):
                if active is not None and not live(row):
                    continue
                corners = world[indices]
                if clipping:
                    clipped = (
                        plane.clip_polygon(corners)
                        if triangle
                        else plane.clip_segment(corners[0], corners[1])
                    )
                    if clipped is None:
                        continue
                    corners = np.asarray(
                        [point.to_tuple() for point in clipped], dtype=np.float64
                    ).reshape((-1, 3))
                result = clip((corners - origin) @ basis_t)
                if result is not None:
                    yield row, *(result if geometry else (None, None))
            return
        count = len(table)
        for start in range(0, count, self._PROJECTION_BLOCK):
            stop = min(count, start + self._PROJECTION_BLOCK)
            ids = np.arange(start, stop)
            block = table[start:stop]
            if active is not None:
                flags = live(ids)
                if not flags.any():
                    continue
                if not flags.all():
                    ids = ids[flags]
                    block = table[ids]
            camera = (world[block] - origin) @ basis_t
            z = camera[:, :, 2]
            with np.errstate(all="ignore"):
                inside = (z >= near).all(axis=1) & (z <= far).all(axis=1)
                keep = ~inside
                if geometry or cull:
                    sx = 0.5 * width + camera[:, :, 0] * scale / z
                    sy = 0.5 * height - camera[:, :, 1] * scale / z
                if cull:
                    area = (
                        (sx[:, 0] * sy[:, 1] - sx[:, 1] * sy[:, 0])
                        + (sx[:, 1] * sy[:, 2] - sx[:, 2] * sy[:, 1])
                    ) + (sx[:, 2] * sy[:, 0] - sx[:, 0] * sy[:, 2])
                    keep |= ~(area >= -1.0e-9)
                else:
                    keep |= inside
            chosen = np.flatnonzero(keep)
            if not len(chosen):
                continue
            if geometry:
                sx_list, sy_list, z_list = sx.tolist(), sy.tolist(), z.tolist()
            inside_list = inside.tolist()
            for position, row in zip(chosen.tolist(), ids[chosen].tolist()):
                if not inside_list[position]:
                    result = clip(camera[position])
                    if result is not None:
                        yield row, *(result if geometry else (None, None))
                elif geometry:
                    yield (
                        row,
                        tuple(zip(sx_list[position], sy_list[position])),
                        tuple(z_list[position]),
                    )
                else:
                    yield row, None, None




    def _gpu_point_hits(
        self,
        x: int,
        y: int,
        selection_filter: SelectionFilter,
        radius: int = 0,
        *,
        peel_fallback: bool = True,
    ) -> Optional[tuple[SelectionHit, ...]]:
        """Resolve the front pixel from the cached integer ID/depth target.

        When the front owner is rejected by the filter and nothing eligible
        remains in the ID target, ``None`` asks the caller to peel the depth
        stack on the CPU.  Callers that cannot afford a Python projection of
        the whole scene pass ``peel_fallback=False`` and receive ``()``.
        """

        renderer = getattr(self, "_renderer", None)
        host = getattr(self, "_host", None)
        if renderer is None or host is None or not hasattr(renderer, "pick"):
            return None
        self._sync_pixel_ratio()
        host.make_current()
        viewport = host.framebuffer_size()
        remaining_kinds = {"triangle", "line", "point"}
        owners: tuple[PickOwner, ...] = ()
        filtered_front = False
        chunk_id: object = None
        while remaining_kinds:
            picker = getattr(renderer, "pick_detail", renderer.pick)
            picked = picker(
                int(x), int(y), self.camera, viewport, self._effective_section,
                show_mesh_lines=self.show_mesh_lines,
                occlude_lines=self._occlude_lines,
                radius=radius,
                primitive_kinds=tuple(sorted(remaining_kinds)),
            )
            if picked is None:
                # A rejected owner of a class may still have an eligible
                # same-class primitive behind it. The ID target cannot peel
                # that depth stack, so signal the caller's CPU through-index
                # fallback only for this explicitly filtered edge case.
                return None if (filtered_front and peel_fallback) else ()
            if len(picked) == 4:
                handle, primitive_kind, primitive, chunk_id = picked
            else:  # compatibility with 0.4 renderer doubles
                handle, primitive_kind, primitive = picked
                chunk_id = None
            entry = self._display_entries().get(id(handle))
            if entry is None or not entry.get("appearance", {}).get("pickable", True):
                return ()
            binding = self._selection_binding(
                handle,
                entry,
                primitive_kind,
                int(primitive),
                chunk_id=chunk_id,
            )
            owners = tuple(
                owner
                for owner in (() if binding is None else binding.owners)
                if selection_filter.accepts(owner)
            )
            if owners:
                break
            # A filtered overlay annotation is selection-transparent. Rebuild
            # the cached ID target without that primitive class and expose the
            # eligible geometry behind it; the default unfiltered path remains
            # one cached read and never projects primitives in Python.
            filtered_front = True
            remaining_kinds.discard(primitive_kind)
        if not owners:
            return None if (filtered_front and peel_fallback) else ()
        self._cache_hit_elements(
            handle,
            entry,
            primitive_kind,
            int(primitive),
            owners,
            chunk_id=chunk_id,
        )

        depth = 0.0
        mesh = (
            handle.mesh
            if chunk_id is None
            else dict(handle.chunks).get(chunk_id)
        )
        if mesh is None:
            return ()
        indices: Optional[np.ndarray] = None
        if primitive_kind == "triangle" and primitive < mesh.triangle_count:
            indices = mesh.triangles[int(primitive)]
        elif (
            primitive_kind == "line"
            and mesh.lines is not None
            and primitive < len(mesh.lines)
        ):
            indices = mesh.lines[int(primitive)]
        elif (
            primitive_kind == "point"
            and mesh.point_indices is not None
            and primitive < len(mesh.point_indices)
        ):
            indices = mesh.point_indices[int(primitive):int(primitive) + 1]
        if indices is not None and len(indices):
            positions = mesh.positions
            if mesh.displacements is not None and handle.deformation_scale:
                positions = positions + handle.deformation_scale * mesh.displacements
            transform = handle.transform
            world = positions[np.asarray(indices, dtype=np.intp)] @ transform[:3, :3].T
            world += transform[:3, 3]
            centre = world.mean(axis=0)
            forward = np.asarray(self.camera.basis()[2].to_tuple(), np.float64)
            depth = float(np.dot(
                centre - np.asarray(self.camera.position.to_tuple(), np.float64),
                forward,
            ))
        return tuple(
            SelectionHit(
                owner=owner,
                primitive=int(primitive),
                depth=depth,
                visible=True,
                item=int(entry.get("item", -1)),
            )
            for owner in sorted(owners, key=lambda value: (-value.priority, value.key))
        )


    def query_point(
        self,
        x: int,
        y: int,
        *,
        selection_filter: Optional[SelectionFilter] = None,
        radius: Optional[int] = None,
        config: Optional[SelectionConfig] = None,
        front_only: bool = False,
    ) -> tuple[SelectionHit, ...]:
        """Return the hits under a pixel, front first.

        ``front_only`` lets visible-depth hover use the GPU answer at every
        scene size. Through-depth policy still returns the full stack, as does
        the default small-scene query used for click cycling.
        """

        policy = config or self._selection_config
        active_filter = selection_filter or policy.filter
        # The policy default is in logical pixels and scales with the display;
        # an explicitly passed radius is in device pixels, as it always was.
        effective_radius = (
            round(self.pixel_ratio * policy.click_radius_px)
            if radius is None
            else max(0, int(radius))
        )
        gpu_only = policy.depth is SelectionDepth.VISIBLE and (
            front_only
            or self._display_primitive_count(_CPU_POINT_STACK_LIMIT)
            > _CPU_POINT_STACK_LIMIT
        )
        if gpu_only:
            # Rebuilding the projected index costs about 25 microseconds per
            # primitive after every camera change (1.6 s for the 97k primitive
            # barge).  A filtered front surface with nothing eligible visible
            # behind it is simply "no hit" here; only an unavailable ID
            # backend still falls through to the CPU index.
            gpu_hits = self._gpu_point_hits(
                int(x), int(y), active_filter, effective_radius,
                peel_fallback=False,
            )
            if gpu_hits is not None:
                return gpu_hits
        else:
            gpu_hits = self._gpu_point_hits(
                int(x), int(y), active_filter, effective_radius
            )
        hits = self._projected_selection_index().point_hits(
            x, y, active_filter,
            radius=effective_radius,
        )
        if not gpu_hits:
            return hits
        front_keys = {hit.key for hit in gpu_hits}
        return (*gpu_hits, *(hit for hit in hits if hit.key not in front_keys))


    def query_rectangle(
        self,
        start: tuple[int, int] | tuple[int, int, int, int],
        end: Optional[tuple[int, int]] = None,
        *,
        crossing: Optional[bool] = None,
        selection_filter: Optional[SelectionFilter] = None,
        depth: Optional[SelectionDepth] = None,
        config: Optional[SelectionConfig] = None,
    ) -> tuple[SelectionHit, ...]:
        policy = config or self._selection_config
        if end is None:
            if len(start) != 4:
                raise ValueError("rectangle requires start/end points or four coordinates")
            rect = tuple(float(value) for value in start)
            start_point, end_point = rect[:2], rect[2:]
        else:
            start_point, end_point = start, end
            rect = (*start_point, *end_point)
        crossing_value = (
            bool(policy.directional and end_point[0] < start_point[0])
            if crossing is None else bool(crossing)
        )
        return self._projected_selection_index().rectangle_hits(
            rect, selection_filter or policy.filter, crossing=crossing_value,
            depth=policy.depth if depth is None else SelectionDepth(depth)
        )


    def query_lasso(
        self,
        points: Sequence[tuple[int, int]],
        *,
        selection_filter: Optional[SelectionFilter] = None,
        depth: Optional[SelectionDepth] = None,
        config: Optional[SelectionConfig] = None,
    ) -> tuple[SelectionHit, ...]:
        policy = config or self._selection_config
        return self._projected_selection_index().polygon_hits(
            tuple(points), selection_filter or policy.filter,
            depth=policy.depth if depth is None else SelectionDepth(depth)
        )


    def set_mesh_opacity(self, handle: MeshHandle, opacity: float) -> None:
        """Change a live mesh's opacity without replacing arrays or GPU buffers.

        The handle must belong to this viewer and its owning thread. Existing
        face culling, visibility, selection and scalar appearance are preserved.
        """
        if not isinstance(handle, MeshHandle):
            raise TypeError("handle must be MeshHandle")
        handle._check()
        if self._closed:
            raise RuntimeError("viewer has been closed")
        entry = self._entries.get(id(handle))
        if entry is None or entry["handle"] is not handle:
            raise ValueError("mesh handle does not belong to this viewer")
        if isinstance(opacity, (bool, np.bool_)) or not isinstance(opacity, Real):
            raise TypeError("opacity must be a real number")
        opacity = float(opacity)
        if not math.isfinite(opacity) or not 0.0 <= opacity <= 1.0:
            raise ValueError("opacity must be finite and between 0 and 1")
        previous = entry["appearance"]["opacity"]
        if opacity == previous:
            return
        update = getattr(self._renderer, "set_mesh_opacity", None)
        if not callable(update):
            raise NotImplementedError("renderer does not support retained opacity")
        pick_dirty = self._renderer.pick_dirty
        try:
            update(handle, opacity)
            entry["appearance"]["opacity"] = opacity
            self.redraw()
        except BaseException:
            entry["appearance"]["opacity"] = previous
            update(handle, previous)
            self._renderer.pick_dirty = pick_dirty
            raise

    def set_mesh_style(
        self, handle: MeshHandle, *, opacity=..., lit=..., outline=...,
        width=..., color=...,
    ) -> None:
        """Update retained draw style without uploading geometry or scalar fields.

        ``outline`` changes the colour of existing line primitives; it does not
        create edges. Use the handle's visibility API for separate edge groups.
        Scalar range and colormap remain on ``handle.update_appearance``.
        """
        if not isinstance(handle, MeshHandle):
            raise TypeError("handle must be MeshHandle")
        handle._check()
        if self._closed:
            raise RuntimeError("viewer has been closed")
        entry = self._entries.get(id(handle))
        if entry is None or entry["handle"] is not handle:
            raise ValueError("mesh handle does not belong to this viewer")
        values = {}
        for name, value in (("opacity", opacity), ("line_width", width)):
            if value is ...:
                continue
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
                raise TypeError(f"{name} must be a real number")
            value = float(value)
            if not math.isfinite(value) or (not 0 <= value <= 1 if name == "opacity" else value < .5):
                raise ValueError(f"{name} must be finite and " +
                                 ("between 0 and 1" if name == "opacity" else "at least 0.5"))
            values[name] = value
        if lit is not ...:
            if not isinstance(lit, (bool, np.bool_)):
                raise TypeError("lit must be boolean")
            values["lit"] = bool(lit)
        for name, value in (("line_color", outline), ("color", color)):
            if value is ...:
                continue
            if not isinstance(value, str):
                raise TypeError(f"{name} must be a colour string")
            if parse_color(value) is None:
                raise ValueError(f"{name} must be a supported colour")
            values[name] = value
        defaults = {"opacity": 1., "lit": True, "line_width": 1.,
                    "line_color": "#334155", "color": "#9aa7b4"}
        previous = {name: entry["appearance"].get(name, defaults[name]) for name in values}
        values = {name: value for name, value in values.items() if value != previous[name]}
        previous = {name: previous[name] for name in values}
        if not values:
            return
        update = getattr(self._renderer, "set_mesh_style", None)
        if not callable(update):
            raise NotImplementedError("renderer does not support retained style")
        saved = dict(entry["appearance"])
        pick_dirty = self._renderer.pick_dirty
        mask_revision = getattr(self._renderer, "mask_revision", None)
        try:
            update(handle, **values)
            entry["appearance"].update(values)
            self.redraw()
        except BaseException as error:
            entry["appearance"].clear()
            entry["appearance"].update(saved)
            try:
                update(handle, **previous)
            except BaseException as rollback_error:
                raise error from rollback_error
            finally:
                self._renderer.pick_dirty = pick_dirty
                if mask_revision is not None:
                    self._renderer.mask_revision = mask_revision
            raise

    def _mesh_changed(self, handle: MeshHandle, change: str) -> None:
        if change == "remove":
            self._renderer.remove_mesh(handle)
            self._entries.pop(id(handle), None)
        elif change in {"topology", "selection"}:
            entry = self._entries.get(id(handle))
            if entry is not None:
                # A chunk replacement may preserve its ownership, while an
                # ownership-only change uses the selection generation.  Drop
                # both local inverses so neither can retain stale indices.
                entry["chunk_semantics"] = {}
                if not self._animation_frame_active:
                    self._apply_highlight_masks()
        scalar_appearance=False;previous_style=None
        if change == 'appearance':
            entry=self._entries.get(id(handle))
            if entry is not None:
                previous_style=(entry['appearance'].get('scalar_range'),entry['appearance'].get('colormap'))
                current_style=(handle.appearance.scalar_range,handle.appearance.colormap)
                scalar_appearance=previous_style!=current_style
                entry['appearance']['scalar_range'],entry['appearance']['colormap']=current_style
        # Visibility also uses the original appearance generation; only actual
        # scalar style changes are independent of geometry/picking.
        if change!='scalar' and not scalar_appearance:
            self._renderer.pick_dirty = True
            self._selection_index = None
        try:self.redraw()
        except BaseException:
            if scalar_appearance and previous_style is not None:
                entry['appearance']['scalar_range'],entry['appearance']['colormap']=previous_style
            raise


    def _update_handle_face_colors(self, handle: MeshHandle, face_colors: object) -> None:
        """Backend of ``MeshHandle.update_face_colors`` (validated, atomic).

        Only colour state changes: generations, picking/selection caches and
        GPU geometry stay as they are.  While an animation frame is shown the
        live meshes are detached from the renderer, so only the retained
        appearance is updated and the live restore re-uploads it.
        """

        entry = self._entries.get(id(handle))
        if entry is None or entry["handle"] is not handle:
            raise FaceColorUpdateError("mesh handle is not registered with this viewer")
        appearance = entry["appearance"]
        if not appearance.get("face_colors"):
            raise FaceColorUpdateError(
                "cannot update face colours of a mesh registered without face colours"
            )
        mesh = handle.mesh
        strings, rgb = normalize_face_colors(face_colors)
        if len(strings) not in (mesh.triangle_count, mesh.element_count):
            raise FaceColorUpdateError(
                f"face colour count {len(strings)} matches neither the triangle count "
                f"{mesh.triangle_count} nor the element count {mesh.element_count}"
            )
        if not self._animation_frame_active:
            update = getattr(self._renderer, "update_face_colors", None)
            if update is None:
                raise NotImplementedError(
                    f"{self.backend_name} renderer does not support in-place face colour updates"
                )
            self._host.make_current()
            update(handle, strings, rgb=rgb)
        appearance["face_colors"] = strings
        entry["face_colors"] = strings
        self.redraw()


    def _validate_mesh_support(self, mesh: MeshArrays, *, backend: Optional[str] = None) -> None:
        selected = self.backend_name if backend is None else backend
        if selected != "gpu" and mesh.lines is not None and len(mesh.lines):
            # The software painter interpolates node fields along unmapped lines.  It has no per-element colour, activity or
            # visibility for lines, so a field on lines that belong to elements would be drawn wrongly.
            if mesh.line_to_element is not None and (mesh.element_scalars is not None or mesh.active_elements is not None
                                                     or mesh.node_scalars is not None):
                raise NotImplementedError(f"{selected} backend does not support fields on lines mapped to elements")

    def add_mesh_arrays(
        self,
        mesh: MeshArrays,
        *,
        color: str = "#9aa7b4",
        outline: str = "",
        width: int = 1,
        layer: int = 5,
        cull_backface: bool = True,
        opacity: float = 1.0,
        stipple: str = "",
        back_color: str = "",
        tags: str = "",
        lit: bool = True,
        two_sided_shell: bool = False,
        face_colors: Optional[Sequence[str]] = None,
        scalar_range: Optional[tuple[float, float]] = None,
        colormap: object = None,
        invalid_color: str = "#808080",
        owners: Optional[PackedOwnerTable] = None,
        owner_resolver: Optional[Callable[..., object]] = None,
        line_color: Optional[str] = None,
        line_width: Optional[int] = None,
        point_color: str = "#2563eb",
        point_outline: str = "",
        point_size: int = 6,
        draw_overlay: bool = False,
        pickable: bool = True,
        depth_only: bool = False,
        **_appearance: object,
    ) -> MeshHandle:
        """Register retained arrays using the shared backend signature."""

        return self._add_mesh_arrays(
            mesh,
            color=color,
            outline=outline,
            width=width,
            layer=layer,
            cull_backface=cull_backface,
            opacity=opacity,
            stipple=stipple,
            back_color=back_color,
            tags=tags,
            lit=lit,
            two_sided_shell=two_sided_shell,
            face_colors=face_colors,
            scalar_range=scalar_range,
            colormap=colormap,
            invalid_color=invalid_color,
            owners=owners,
            owner_resolver=owner_resolver,
            line_color=line_color,
            line_width=line_width,
            point_color=point_color,
            point_outline=point_outline,
            point_size=point_size,
            draw_overlay=draw_overlay,
            pickable=pickable,
            depth_only=depth_only,
            **_appearance,
        )


    def _add_mesh_arrays(
        self,
        mesh: MeshArrays,
        *,
        color: str = "#9aa7b4",
        outline: str = "",
        width: int = 1,
        layer: int = 5,
        cull_backface: bool = True,
        opacity: float = 1.0,
        stipple: str = "",
        back_color: str = "",
        tags: str = "",
        lit: bool = True,
        two_sided_shell: bool = False,
        face_colors: Optional[Sequence[str]] = None,
        scalar_range: Optional[tuple[float, float]] = None,
        colormap: object = None,
        invalid_color: str = "#808080",
        point_color: str = "#2563eb",
        point_outline: str = "",
        point_size: int = 6,
        owners: Optional[PackedOwnerTable] = None,
        owner_resolver: Optional[Callable[..., object]] = None,
        line_color: Optional[str] = None,
        line_width: Optional[int] = None,
        draw_overlay: bool = False,
        pickable: bool = True,
        depth_only: bool = False,
        **_appearance: object,
    ) -> MeshHandle:
        if not isinstance(mesh, MeshArrays):
            raise TypeError("mesh must be MeshArrays")
        if owners is not None and not isinstance(owners, PackedOwnerTable):
            raise TypeError("owners must be a PackedOwnerTable")
        if owners is not None:
            mapped = len(owners.triangle_offsets) - 1
            if mapped not in (0, mesh.triangle_count):
                raise ValueError("triangle owner mappings must match triangle count")
        if face_colors is not None and len(face_colors) not in (
            0, mesh.triangle_count, mesh.element_count
        ):
            raise ValueError("face_colors must match triangle or element count")
        handle = MeshHandle(mesh,on_change=self._mesh_changed,validate_mesh=self._validate_mesh_support,scalar_range=scalar_range,colormap=colormap,on_face_colors=self._update_handle_face_colors)
        effective_line_color = str(line_color or outline or "#334155")
        effective_line_width = float(width if line_width is None else line_width)
        appearance = {
            "color": str(color),
            "line_color": effective_line_color,
            "point_color": str(point_color),
            "line_width": effective_line_width,
            "point_size": float(point_size),
            "opacity": float(opacity),
            "cull_backface": bool(cull_backface and not two_sided_shell and not back_color),
            "line_overlay": bool(draw_overlay),
            "point_overlay": bool(_appearance.get("_point_overlay", False)),
            "lit": bool(lit),
            "stipple": str(stipple),
            "stipple_phase": int(_appearance.get("stipple_phase", 0)),
            "pickable": bool(pickable),
            "depth_only": bool(depth_only),
            "layer": int(layer),
            "mesh_lines": bool(_appearance.get("_mesh_outline", False)),
            "face_colors": None if face_colors is None else tuple(str(v) for v in face_colors),
            "scalar_range": handle.appearance.scalar_range,
            "colormap": handle.appearance.colormap,
            "back_color": str(back_color),
            "invalid_color": str(invalid_color),
            "point_outline": str(point_outline),
        }
        self._legacy_item_counter += 1
        self._entries[id(handle)] = {
            "handle": handle,
            "owners": owners,
            "owner_resolver": owner_resolver,
            "appearance": appearance,
            "layer": int(layer),
            "tags": frozenset(str(tags).split()),
            "item": self._legacy_item_counter,
            "face_colors": None if face_colors is None else tuple(face_colors),
            # Filled lazily from integer-pick hits or one vectorized lookup per
            # application-requested key; never construct an O(n^2) inverse.
            "semantic_elements": {},
            "hit_elements": {},
            "semantic_lines": {},
            "hit_lines": {},
            "semantic_points": {},
            "hit_points": {},
            "chunk_semantics": {},
            "outline_groups": _appearance.get("_outline_groups"),
            "outline_vertex_ids": _appearance.get("_outline_vertex_ids"),
            "outline_topology": mesh.triangles,
        }
        try:
            self._host.make_current()
            self._renderer.add_mesh(handle, **{
                key: value for key, value in appearance.items()
                if key in {
                    "color", "line_color", "point_color", "point_outline", "line_width", "point_size",
                    "opacity", "cull_backface", "line_overlay", "point_overlay", "lit", "stipple",
                    "stipple_phase",
                    "pickable", "scalar_range", "colormap",
                    "depth_only",
                    "layer",
                    "mesh_lines",
                    "face_colors", "back_color", "invalid_color",
                }
            })
        except BaseException:
            self._entries.pop(id(handle),None)
            try:self._renderer.remove_mesh(handle)
            except BaseException:pass
            raise
        self.redraw()
        self._selection_index = None
        groups = getattr(self, "_annotation_groups", ())
        for group in groups:
            group.handles.append(handle)
        return handle


    def add_layer(self, layer: object) -> object:
        attach = getattr(layer, "attach", None)
        if not callable(attach):
            raise TypeError("layer must provide attach(viewer)")
        return attach(self)


    @staticmethod
    def _coerce_binding(value: object, tags: str = "") -> Optional[PickBinding]:
        if value is None:
            key = next((tag for tag in str(tags).split() if tag), "")
            return None if not key else PickBinding.one(key)
        if isinstance(value, PickBinding):
            return value
        if isinstance(value, PickOwner):
            return PickBinding((value,))
        if isinstance(value, str):
            return PickBinding.one(value)
        try:
            return PickBinding(tuple(
                owner if isinstance(owner, PickOwner) else PickOwner(*owner)
                for owner in value  # type: ignore[union-attr]
            ))
        except (TypeError, ValueError) as error:
            raise TypeError("binding must be PickBinding, PickOwner, or owner iterable") from error


    def _legacy_mesh_batch(
        self,
        vertices: Iterable[object],
        faces: Iterable[Sequence[int]],
        *,
        color: str,
        outline: str,
        width: int,
        layer: int,
        cull_backface: bool,
        opacity: float,
        stipple: str,
        tags: str,
        lit: bool,
        two_sided_shell: bool,
        bindings: Optional[Sequence[Optional[PickBinding]]],
        back_color: str = "",
        face_colors: Optional[Sequence[str]] = None,
        smooth_angle: Optional[float] = None,
        polygon_groups=None,
    ) -> None:
        # Numeric polygon batches already contain coordinates. Avoid allocating
        # a Point3D and tuple per vertex; retain the legacy coercion for None,
        # Point3D values, generators and other supported point iterables.
        point_values = None
        numeric_vertices = (
            type(vertices) is np.ndarray and vertices.dtype.kind in "biuf"
        ) or (
            type(vertices) in (list, tuple) and all(
                (type(row) is np.ndarray and row.ndim == 1
                 and row.shape == (3,) and row.dtype.kind in "biuf")
                or (type(row) in (list, tuple) and len(row) == 3
                    and all(type(value) in (bool, int, float) for value in row))
                for row in vertices
            )
        )
        if numeric_vertices:
            try:
                candidate = np.asarray(vertices)
            except (TypeError, ValueError):
                candidate = None
            if (candidate is not None and candidate.ndim == 2
                    and candidate.shape[1] == 3 and candidate.dtype.kind in "biuf"):
                point_values = candidate
        points = (
            np.array(point_values, dtype=np.float64, copy=True) if point_values is not None else
            np.asarray([as_point(value).to_tuple() for value in vertices], np.float64)
        )
        face_values = [tuple(int(index) for index in face) for face in faces]
        triangles: list[tuple[int, int, int]] = []
        triangle_bindings: list[Optional[PickBinding]] = []
        triangle_colors: list[str] = []
        outline_groups: list[int] = []
        edges: list[tuple[int, int]] = []
        for face_index, face in enumerate(face_values):
            if len(face) < 3:
                continue
            binding = None if bindings is None else bindings[face_index]
            face_color = None if face_colors is None else face_colors[face_index]
            for index in range(1, len(face) - 1):
                triangles.append((face[0], face[index], face[index + 1]))
                outline_groups.append(face_index if polygon_groups is None else polygon_groups[face_index])
                triangle_bindings.append(binding)
                if face_color is not None:
                    triangle_colors.append(str(face_color))
            if outline:
                edges.extend(
                    (face[index - 1], face[index])
                    for index in range(len(face))
                )
        if not triangles and not edges:
            return
        lines = None
        if edges:
            # A uint64 pair key preserves lexicographic endpoint order exactly.
            # Canonicalize and deduplicate in NumPy instead of sorting every
            # two-item Python tuple and inserting it into a Python set.
            edge_array = np.asarray(edges, np.uint32).reshape((-1, 2))
            low = edge_array.min(axis=1).astype(np.uint64)
            high = edge_array.max(axis=1).astype(np.uint64)
            keys = np.unique((low << np.uint64(32)) | high)
            lines = np.column_stack((keys >> np.uint64(32), keys & np.uint64(0xffffffff))).astype(np.uint32)
        triangle_array = np.asarray(triangles, np.uint32).reshape((-1, 3))
        normals = None
        outline_vertex_ids=None
        if polygon_groups is not None:
            outline_vertex_ids, grouped_lines = _grouped_polygon_boundaries(points,face_values,polygon_groups)
            if outline:
                lines = grouped_lines
        if smooth_angle is not None and len(triangle_array):
            original_ids = outline_vertex_ids
            points, triangle_array, normals, lines, outline_vertex_ids = _expand_surface_normals(
                points, triangle_array, float(smooth_angle), lines
            )
            if original_ids is not None:
                outline_vertex_ids = original_ids[outline_vertex_ids]
        arrays = MeshArrays(points, triangle_array, lines=lines, normals=normals)
        owners = None
        if any(binding is not None for binding in triangle_bindings):
            owners = PackedOwnerTable.from_owners(
                triangles=triangle_bindings,
                lines=[None] * (0 if lines is None else len(lines)),
            )
        effective_two_sided = bool(
            two_sided_shell or stipple or float(opacity) < 0.97
        )
        self.add_mesh_arrays(
            arrays,
            color=color,
            outline=outline,
            width=width,
            layer=layer,
            cull_backface=bool(cull_backface and not effective_two_sided),
            opacity=opacity,
            stipple=stipple,
            tags=tags,
            lit=lit,
            two_sided_shell=effective_two_sided,
            owners=owners,
            line_color=outline or color,
            line_width=width,
            back_color=back_color,
            face_colors=None if not triangle_colors else tuple(triangle_colors),
            _mesh_outline=bool(outline),
            _outline_groups=np.asarray(outline_groups, dtype=np.uint32),
            _outline_vertex_ids=outline_vertex_ids,
        )


    def add_line(
        self,
        start: Point3D,
        end: Point3D,
        color: str = "black",
        width: int = 1,
        layer: int = 30,
        draw_overlay: bool = False,
        tags: str = "",
        binding: object = None,
    ) -> None:
        owner = self._coerce_binding(binding, tags)
        arrays = MeshArrays(
            np.asarray((as_point(start).to_tuple(), as_point(end).to_tuple()), np.float64),
            np.empty((0, 3), np.uint32),
            lines=np.asarray(((0, 1),), np.uint32),
        )
        owners = None if owner is None else PackedOwnerTable.from_owners(lines=(owner,))
        self.add_mesh_arrays(
            arrays, color=color, line_color=color, line_width=width, layer=layer,
            tags=tags, owners=owners, draw_overlay=draw_overlay,
        )


    def annotation_group(self) -> AnnotationGroup:
        """Capture newly added meshes/text for independent later removal."""
        if not hasattr(self, "_annotation_groups"):
            self._annotation_groups = []
        return AnnotationGroup(self)

    def add_text(
        self,
        point: Point3D,
        text: str,
        color: str = "black",
        font: tuple[str, int, str] = ("Segoe UI", 9, "bold"),
        anchor: str = "center",
        layer: int = 35,
        draw_overlay: bool = True,
        callout: bool = False,
        callout_key: str = '',
    ) -> None:
        value = {
            "point": as_point(point), "text": str(text), "color": str(color),
            "font": font, "anchor": str(anchor), "layer": int(layer),
            "draw_overlay": bool(draw_overlay),
            "callout": bool(callout), "callout_key": str(callout_key),
        }
        self._world_text.append(value)
        for group in getattr(self, "_annotation_groups", ()):
            group._texts.append(value)
        self.redraw()


    def add_polygon(
        self,
        vertices: Iterable[Point3D],
        color: str = "gray",
        outline: str = "black",
        width: int = 1,
        cull_backface: bool = False,
        layer: int = 5,
        stipple: str = "",
        tags: str = "",
        back_color: str = "",
        two_sided_shell: bool = False,
        opacity: Optional[float] = None,
        lit: bool = True,
        binding: object = None,
    ) -> None:
        points = list(vertices)
        self._legacy_mesh_batch(
            points, [tuple(range(len(points)))], color=color, outline=outline,
            width=width, layer=layer, cull_backface=cull_backface,
            opacity=1.0 if opacity is None else float(opacity), stipple=stipple,
            tags=tags, lit=lit, two_sided_shell=two_sided_shell,
            bindings=[self._coerce_binding(binding, tags)], back_color=back_color,
        )


    def _numeric_face_batch(
        self, polygons, *, color, outline, width, layer, cull_backface,
        opacity, stipple, tags, lit, two_sided_shell, bindings,
        back_color="", face_colors=None, smooth_angle=None, polygon_groups=None,
    ):
        """Pack disjoint numeric polygons in the legacy fan/outline order.

        Only exact numeric ndarrays admitted by add_faces reach this path.
        Other point protocols retain _legacy_mesh_batch's original coercion.
        """
        if not all(type(polygon) is np.ndarray for polygon in polygons):
            return False
        sizes = np.fromiter(map(len, polygons), dtype=np.int64, count=len(polygons))
        repetitions = np.maximum(sizes - 2, 0)
        triangle_count = int(repetitions.sum())
        # Legacy conversion precedes its empty-primitive return, including
        # floating conversion errors for extended-precision short polygons.
        points = np.asarray(np.concatenate(polygons, axis=0), dtype=np.float64)
        if not triangle_count:
            return True
        offsets = np.empty(len(sizes) + 1, dtype=np.int64)
        offsets[0] = 0
        np.cumsum(sizes, out=offsets[1:])
        if offsets[-1] > np.iinfo(np.uint32).max:
            raise OverflowError("polygon indices exceed uint32 range")
        face_indices = np.repeat(np.arange(len(sizes), dtype=np.uint32), repetitions)
        fan_offsets = np.cumsum(repetitions) - repetitions
        local = (np.arange(triangle_count, dtype=np.int64)
                 - np.repeat(fan_offsets, repetitions) + 1)
        first = offsets[face_indices]
        triangles = np.column_stack((first, first + local, first + local + 1)).astype(np.uint32)
        lines = None
        if outline:
            valid = np.flatnonzero(repetitions)
            lengths = sizes[valid]
            edge_faces = np.repeat(valid, lengths)
            local = (np.arange(int(lengths.sum()), dtype=np.int64)
                     - np.repeat(np.cumsum(lengths) - lengths, lengths))
            first = offsets[edge_faces]
            # Disjoint contiguous vertex ranges make these already sorted,
            # unique edges: (0,1),(0,n-1),(1,2),...,(n-2,n-1).
            left = first + np.maximum(local - 1, 0)
            right = first + np.where(local == 0, 1,
                                    np.where(local == 1, sizes[edge_faces] - 1, local))
            lines = np.column_stack((left, right)).astype(np.uint32)
        normals = None
        outline_vertex_ids=None
        if polygon_groups is not None:
            faces = [tuple(range(int(offsets[i]),int(offsets[i+1]))) for i in range(len(sizes))]
            outline_vertex_ids, grouped_lines = _grouped_polygon_boundaries(points,faces,polygon_groups)
            if outline:
                lines = grouped_lines
        if smooth_angle is not None:
            original_ids = outline_vertex_ids
            points, triangles, normals, lines, outline_vertex_ids = _expand_surface_normals(
                points, triangles, float(smooth_angle), lines)
            if original_ids is not None:
                outline_vertex_ids = original_ids[outline_vertex_ids]
        arrays = MeshArrays(points, triangles, lines=lines, normals=normals)
        active = np.flatnonzero(repetitions)
        if isinstance(bindings, PackedOwnerTable):
            # The Qt WebGPU retained-face entry point validates one row per
            # non-degenerate input polygon. Fan expansion stays canonical.
            polygon_owners = bindings
        else:
            active_bindings = [bindings[int(index)] for index in active]
            polygon_owners = (PackedOwnerTable.from_owners(triangles=active_bindings)
                              if any(binding is not None for binding in active_bindings) else None)
        owners = None if polygon_owners is None else _repeat_triangle_rows(
            polygon_owners, repetitions[active], 0 if lines is None else len(lines))
        colors = None
        if face_colors is not None:
            colors = tuple(np.repeat(np.asarray(face_colors, dtype=object), repetitions))
        effective_two_sided = bool(two_sided_shell or stipple or float(opacity) < 0.97)
        self.add_mesh_arrays(
            arrays, color=color, outline=outline, width=width, layer=layer,
            cull_backface=bool(cull_backface and not effective_two_sided),
            opacity=opacity, stipple=stipple, tags=tags, lit=lit,
            two_sided_shell=effective_two_sided, owners=owners,
            line_color=outline or color, line_width=width, back_color=back_color,
            face_colors=colors, _mesh_outline=bool(outline),
            _outline_groups=face_indices if polygon_groups is None else np.asarray(polygon_groups,dtype=np.uint32)[face_indices],
            _outline_vertex_ids=outline_vertex_ids,
        )
        return True


    def add_faces(
        self,
        polygons: Iterable[object],
        colors: object = "#9aa7b4",
        outline: str = "",
        width: int = 1,
        layer: int = 5,
        cull_backface: bool = False,
        opacity: float = 1.0,
        stipple: str = "",
        back_colors: Optional[Sequence[str]] = None,
        tags: str = "",
        lit: bool = True,
        two_sided_shell: bool = False,
        bindings: object = None,
        smooth_angle: Optional[float] = None,
        outline_groups: Optional[Sequence[object]] = None,
    ) -> None:
        """Add polygons as retained triangle batches.

        ``smooth_angle`` (degrees) shades neighbouring polygons with averaged
        normals wherever their faces differ by no more than that crease angle,
        so tessellated curved surfaces look curved while hard edges stay hard.
        ``None`` keeps flat per-triangle shading.

        ``outline_groups`` optionally supplies one hashable display-surface
        label per polygon. Exact coincident display vertices in the same group
        share outline identity, hiding artificial subdivision edges in normal
        drawing and selection highlights. Geometry arrays and pick ownership
        remain unchanged. Omitting it retains individual polygon boundaries.
        """

        polygon_values = [
            polygon.view() if (type(polygon) is np.ndarray and polygon.ndim == 2
                        and polygon.shape[1] == 3 and polygon.dtype.kind in "biuf")
            else list(polygon)
            for polygon in polygons
        ]  # type: ignore[arg-type]
        # Like the former list of row views, snapshot shape/dtype before
        # normalizing callbacks while retaining live coordinate storage.
        total = len(polygon_values)
        if total == 0:
            return
        group_values = None
        if outline_groups is not None:
            labels = list(outline_groups)
            if len(labels) != total:
                raise ValueError("outline_groups must have one label per polygon")
            ordinals = {}
            try:
                group_values = [ordinals.setdefault(label,len(ordinals)) for label in labels]
            except TypeError:
                raise TypeError("outline_groups labels must be hashable") from None
        color_values = [str(colors)] * total if isinstance(colors, str) else [str(v) for v in colors]  # type: ignore[union-attr]
        if len(color_values) != total:
            raise ValueError(f"colors has {len(color_values)} entries for {total} faces")
        back_values = [""] * total if back_colors is None else [str(v) for v in back_colors]
        if len(back_values) != total:
            raise ValueError(f"back_colors has {len(back_values)} entries for {total} faces")
        if bindings is None or isinstance(bindings, (PickBinding, PickOwner, str)):
            binding_values = [self._coerce_binding(bindings, tags)] * total
        else:
            raw_bindings = list(bindings)
            if len(raw_bindings) != total:
                raise ValueError(f"bindings has {len(raw_bindings)} entries for {total} faces")
            binding_values = [self._coerce_binding(value, tags) for value in raw_bindings]
        # When every face shares one back colour but the front colours vary,
        # build a single batch with per-face colours instead of one batch per
        # distinct colour. On the FEM plate grid the front colours number in
        # the hundreds, so this collapses N GPU batches (each a full set of GL
        # buffers/VAO/textures rebuilt every animation frame) into one.
        if len(set(back_values)) == 1 and len(set(color_values)) > 1:
            if self._numeric_face_batch(
                polygon_values, color=color_values[0], outline=outline, width=width,
                layer=layer, cull_backface=cull_backface, opacity=opacity,
                stipple=stipple, tags=tags, lit=lit, two_sided_shell=two_sided_shell,
                bindings=binding_values, back_color=back_values[0],
                face_colors=color_values, smooth_angle=smooth_angle, polygon_groups=group_values,
            ):
                return
            vertices: list[object] = []
            faces: list[tuple[int, ...]] = []
            for index in range(total):
                offset = len(vertices)
                polygon = polygon_values[index]
                vertices.extend(polygon)
                faces.append(tuple(range(offset, offset + len(polygon))))
            if faces:
                self._legacy_mesh_batch(
                    vertices, faces, color=color_values[0], outline=outline, width=width,
                    layer=layer, cull_backface=cull_backface, opacity=opacity,
                    stipple=stipple, tags=tags, lit=lit,
                    two_sided_shell=two_sided_shell, bindings=binding_values,
                    back_color=back_values[0], face_colors=color_values,
                    smooth_angle=smooth_angle, polygon_groups=group_values,
                )
            return
        groups: dict[tuple[str, str], list[int]] = {}
        for index, key in enumerate(zip(color_values, back_values)):
            groups.setdefault(key, []).append(index)
        for (front, back), indices in groups.items():
            if self._numeric_face_batch(
                [polygon_values[index] for index in indices],
                color=front, outline=outline, width=width,
                layer=layer, cull_backface=cull_backface, opacity=opacity,
                stipple=stipple, tags=tags, lit=lit, two_sided_shell=two_sided_shell,
                bindings=[binding_values[index] for index in indices],
                back_color=back, smooth_angle=smooth_angle,
                polygon_groups=None if group_values is None else [group_values[index] for index in indices],
            ):
                continue
            vertices: list[object] = []
            faces: list[tuple[int, ...]] = []
            group_bindings: list[Optional[PickBinding]] = []
            for index in indices:
                offset = len(vertices)
                polygon = polygon_values[index]
                vertices.extend(polygon)
                faces.append(tuple(range(offset, offset + len(polygon))))
                group_bindings.append(binding_values[index])
            self._legacy_mesh_batch(
                vertices, faces, color=front, outline=outline, width=width,
                layer=layer, cull_backface=cull_backface, opacity=opacity,
                stipple=stipple, tags=tags, lit=lit,
                two_sided_shell=two_sided_shell, bindings=group_bindings,
                back_color=back, smooth_angle=smooth_angle,
                polygon_groups=None if group_values is None else [group_values[index] for index in indices],
            )


    def add_markers(
        self,
        points: Iterable[object],
        colors: object = "#2563eb",
        size: object = 6,
        outline: object = "",
        layer: int = 32,
        tags: str = "",
        bindings: object = None,
    ) -> None:
        values = [as_point(point) for point in points]
        total = len(values)
        if total == 0:
            return

        def expand(value: object, transform: Callable[[object], object], name: str) -> list[object]:
            if isinstance(value, str):
                return [transform(value)] * total
            try:
                result = [transform(item) for item in value]  # type: ignore[union-attr]
            except TypeError:
                result = [transform(value)] * total
            if len(result) != total:
                raise ValueError(f"{name} has {len(result)} entries for {total} markers")
            return result

        color_values = expand(colors, lambda value: str(value), "colors")
        size_values = expand(size, lambda value: max(1, int(value)), "size")
        outline_values = expand(outline, lambda value: str(value), "outline")
        if bindings is None or isinstance(bindings, (PickBinding, PickOwner, str)):
            binding_values = [self._coerce_binding(bindings, tags)] * total
        else:
            raw = list(bindings)
            if len(raw) != total:
                raise ValueError(f"bindings has {len(raw)} entries for {total} markers")
            binding_values = [self._coerce_binding(value, tags) for value in raw]
        groups: dict[tuple[str, int, str], list[int]] = {}
        for index, key in enumerate(zip(color_values, size_values, outline_values)):
            groups.setdefault(key, []).append(index)  # type: ignore[arg-type]
        for (color, marker_size, marker_outline), indices in groups.items():
            positions = np.asarray([values[index].to_tuple() for index in indices], np.float64)
            arrays = MeshArrays(
                positions, np.empty((0, 3), np.uint32),
                point_indices=np.arange(len(indices), dtype=np.uint32),
            )
            selected_bindings = [binding_values[index] for index in indices]
            owners = None if not any(selected_bindings) else PackedOwnerTable.from_owners(points=selected_bindings)
            self.add_mesh_arrays(
                arrays, color=color, point_color=color, point_outline=marker_outline,
                point_size=marker_size, layer=layer, tags=tags, owners=owners,
                _point_overlay=True,
            )


    def add_mesh(
        self,
        vertices: Iterable[object],
        faces: Iterable[Sequence[int]],
        color: str = "#9aa7b4",
        outline: str = "",
        width: int = 1,
        layer: int = 5,
        cull_backface: bool = True,
        opacity: float = 1.0,
        stipple: str = "",
        back_color: str = "",
        tags: str = "",
        lit: bool = True,
        face_colors: Optional[Sequence[str]] = None,
        two_sided_shell: bool = False,
        bindings: object = None,
    ) -> None:
        vertex_values = list(vertices)
        face_values = [tuple(int(index) for index in face) for face in faces]
        total = len(face_values)
        if bindings is None or isinstance(bindings, (PickBinding, PickOwner, str)):
            binding_values = [self._coerce_binding(bindings, tags)] * total
        else:
            raw = list(bindings)
            if len(raw) != total:
                raise ValueError(f"bindings has {len(raw)} entries for {total} faces")
            binding_values = [self._coerce_binding(value, tags) for value in raw]
        colors = [color] * total if face_colors is None else [str(value) for value in face_colors]
        if len(colors) != total:
            raise ValueError(f"face_colors has {len(colors)} entries for {total} faces")
        groups: dict[str, list[int]] = {}
        for index, face_color in enumerate(colors):
            groups.setdefault(face_color, []).append(index)
        for face_color, indices in groups.items():
            self._legacy_mesh_batch(
                vertex_values, [face_values[index] for index in indices],
                color=face_color, outline=outline, width=width, layer=layer,
                cull_backface=cull_backface, opacity=opacity, stipple=stipple,
                tags=tags, lit=lit, two_sided_shell=two_sided_shell,
                bindings=[binding_values[index] for index in indices],
                back_color=back_color,
            )


    def add_shape(
        self,
        mesh: Mesh,
        position: Optional[Point3D] = None,
        axis: Optional[Point3D] = None,
        up: Optional[Point3D] = None,
        **material: Any,
    ) -> None:
        if not isinstance(mesh, Mesh):
            raise TypeError("mesh must be Mesh")
        placed = mesh.placed(origin=position, axis=axis, up_hint=up)
        self.add_mesh(placed.points(), placed.faces, **material)


    def add_box(self, size_x: float = 1.0, size_y: Optional[float] = None,
                size_z: Optional[float] = None, center: Optional[Point3D] = None,
                axis: Optional[Point3D] = None, **material: Any) -> None:
        self.add_shape(shapes_module.box(size_x, size_y, size_z), center, axis, **material)


    def add_box_from_bounds(self, minimum: Point3D, maximum: Point3D,
                            **material: Any) -> None:
        self.add_shape(shapes_module.box_from_bounds(minimum, maximum), **material)


    def add_sphere(self, radius: float = 1.0, center: Optional[Point3D] = None,
                   segments: int = 24, rings: int = 16, **material: Any) -> None:
        self.add_shape(shapes_module.sphere(radius, segments, rings), center, **material)


    def add_cone(self, radius: float = 1.0, height: float = 1.0,
                 center: Optional[Point3D] = None, axis: Optional[Point3D] = None,
                 segments: int = 32, capped: bool = True, **material: Any) -> None:
        self.add_shape(shapes_module.cone(radius, height, segments, capped), center, axis, **material)


    def add_frustum(self, radius_bottom: float = 1.0, radius_top: float = 0.5,
                    height: float = 1.0, center: Optional[Point3D] = None,
                    axis: Optional[Point3D] = None, segments: int = 32,
                    height_segments: int = 1, capped: bool = True,
                    **material: Any) -> None:
        self.add_shape(shapes_module.frustum(radius_bottom, radius_top, height, segments,
                                             height_segments, capped), center, axis, **material)


    def add_tube(self, outer_radius: float = 1.0, inner_radius: float = 0.7,
                 height: float = 1.0, center: Optional[Point3D] = None,
                 axis: Optional[Point3D] = None, segments: int = 32,
                 height_segments: int = 1, capped: bool = True,
                 **material: Any) -> None:
        self.add_shape(shapes_module.tube(outer_radius, inner_radius, height, segments,
                                          height_segments, capped), center, axis, **material)


    def add_torus(self, major_radius: float = 1.0, minor_radius: float = 0.25,
                  center: Optional[Point3D] = None, axis: Optional[Point3D] = None,
                  segments: int = 36, rings: int = 18, **material: Any) -> None:
        self.add_shape(shapes_module.torus(major_radius, minor_radius, segments, rings),
                       center, axis, **material)


    def add_pyramid(self, base_radius: float = 1.0, height: float = 1.0,
                    center: Optional[Point3D] = None, axis: Optional[Point3D] = None,
                    sides: int = 4, capped: bool = True, **material: Any) -> None:
        self.add_shape(shapes_module.pyramid(base_radius, height, sides, capped),
                       center, axis, **material)


    def add_wedge(self, size_x: float = 1.0, size_y: float = 1.0,
                  size_z: float = 1.0, center: Optional[Point3D] = None,
                  axis: Optional[Point3D] = None, **material: Any) -> None:
        self.add_shape(shapes_module.wedge(size_x, size_y, size_z), center, axis, **material)


    def add_prism(self, profile: Sequence[tuple[float, float]], height: float = 1.0,
                  center: Optional[Point3D] = None, axis: Optional[Point3D] = None,
                  capped: bool = True, **material: Any) -> None:
        self.add_shape(shapes_module.prism(profile, height, capped), center, axis, **material)


    def add_extrusion(self, profile: Sequence[tuple[float, float]],
                      path: Sequence[Point3D], capped: bool = True,
                      up: Optional[Point3D] = None, **material: Any) -> None:
        self.add_shape(shapes_module.extrusion(profile, path, capped, up), **material)


    def add_disk(self, outer_radius: float = 1.0, inner_radius: float = 0.0,
                 center: Optional[Point3D] = None, axis: Optional[Point3D] = None,
                 segments: int = 32, **material: Any) -> None:
        material.setdefault("cull_backface", False)
        self.add_shape(shapes_module.disk(outer_radius, inner_radius, segments), center, axis, **material)


    def add_plane(self, size_x: float = 1.0, size_y: float = 1.0,
                  center: Optional[Point3D] = None, axis: Optional[Point3D] = None,
                  nx: int = 1, ny: int = 1, **material: Any) -> None:
        material.setdefault("cull_backface", False)
        self.add_shape(shapes_module.plane(size_x, size_y, nx, ny), center, axis, **material)


    def add_arrow(self, start: Point3D, end: Point3D,
                  shaft_radius: Optional[float] = None,
                  head_radius: Optional[float] = None,
                  head_length: Optional[float] = None, segments: int = 16,
                  **material: Any) -> None:
        material.setdefault("color", "#b45309")
        self.add_shape(shapes_module.arrow(start, end, shaft_radius, head_radius,
                                           head_length, segments), **material)


    def add_beam(self, start: Point3D, end: Point3D, kind: str = "T",
                 web_height: float = 0.2, web_thickness: float = 0.01,
                 flange_width: float = 0.1, flange_thickness: float = 0.015,
                 up: Optional[Point3D] = None, capped: bool = True,
                 **material: Any) -> None:
        self.add_shape(shapes_module.beam(start, end, kind, web_height, web_thickness,
                                          flange_width, flange_thickness, up, capped), **material)


    def add_grid(self, size_x: float = 10.0, size_y: float = 10.0,
                 step: float = 1.0, z: float = 0.0,
                 center: Optional[Point3D] = None, color: str = "#c9d2dc",
                 width: int = 1, layer: int = 2) -> None:
        segments = shapes_module.grid_lines(size_x, size_y, step, z, center)
        positions: list[tuple[float, float, float]] = []
        lines: list[tuple[int, int]] = []
        for start, end in segments:
            index = len(positions)
            positions.extend((start.to_tuple(), end.to_tuple()))
            lines.append((index, index + 1))
        if positions:
            self.add_mesh_arrays(
                MeshArrays(np.asarray(positions, np.float64), np.empty((0, 3), np.uint32),
                           lines=np.asarray(lines, np.uint32)),
                color=color, line_color=color, line_width=width, layer=layer,
            )


    def set_thickness_legend(
        self,
        values: Sequence[float],
        unit: str = "mm",
        title: str = "Plate thickness",
        width: int = 170,
        value_range: Optional[tuple[float, float]] = None,
        colors: Optional[Sequence[str]] = None,
        font_size: int = 10,
    ) -> None:
        clean = sorted({float(value) for value in values if math.isfinite(float(value))})
        if not clean and value_range is None:
            self.clear_thickness_legend()
            return
        minimum, maximum = (
            (clean[0], clean[-1]) if value_range is None
            else (float(value_range[0]), float(value_range[1]))
        )
        if maximum < minimum:
            minimum, maximum = maximum, minimum
        color_values: list[str] = []
        if colors is not None and len(colors) == len(values):
            lookup = {float(value): str(color) for value, color in zip(values, colors)}
            color_values = [lookup[value] for value in clean]
        self._thickness_legend = {
            "values": clean, "minimum": minimum, "maximum": maximum,
            "unit": str(unit), "title": str(title), "width": max(130, int(width)),
            "colors": color_values,
            "font_size": max(8, min(28, int(font_size))),
        }
        self.redraw()


    def clear_thickness_legend(self) -> None:
        self._thickness_legend = None
        self.redraw()


    def thickness_color(
        self, thickness: float,
        value_range: Optional[tuple[float, float]] = None,
    ) -> str:
        if value_range is not None:
            minimum, maximum = value_range
        elif self._thickness_legend is not None:
            minimum = float(self._thickness_legend["minimum"])
            maximum = float(self._thickness_legend["maximum"])
        else:
            minimum = maximum = float(thickness)
        return _interpolate_thickness_color(float(thickness), float(minimum), float(maximum))


    def add_cylinder(
        self,
        radius: float,
        height: float,
        radius_top: Optional[float] = None,
        center: Optional[Point3D] = None,
        color: str = "lightgray",
        back_color: str = "",
        outline: str = "black",
        segments: int = 32,
        height_segments: int = 24,
        capped: bool = True,
        opacity: float = 1.0,
        show_backfaces: Optional[bool] = None,
        plate_thickness: object = None,
        thickness_range: Optional[tuple[float, float]] = None,
        thickness_unit: str = "mm",
        thickness_legend_title: str = "Plate thickness",
        show_thickness_legend: bool = True,
    ) -> None:
        mesh = shapes_module.frustum(
            radius, radius if radius_top is None else radius_top, height,
            segments, height_segments, capped,
        )
        face_colors = None
        values = _flatten_numeric_values(plate_thickness)
        if values:
            minimum, maximum = thickness_range or (min(values), max(values))
            shell_faces = max(1, int(segments) * int(height_segments))
            expanded = (
                values if len(values) == shell_faces
                else [values[min(len(values) - 1, index * len(values) // shell_faces)]
                      for index in range(shell_faces)]
            )
            face_colors = [
                _interpolate_thickness_color(value, minimum, maximum)
                for value in expanded
            ]
            face_colors.extend([color] * max(0, len(mesh.faces) - len(face_colors)))
        effective_backfaces = (
            bool(back_color) or float(opacity) < 0.90
            if show_backfaces is None else bool(show_backfaces)
        )
        self.add_shape(
            mesh, center, color=color, back_color=back_color, outline=outline,
            opacity=opacity,
            cull_backface=not effective_backfaces,
            two_sided_shell=effective_backfaces, face_colors=face_colors,
        )
        if show_thickness_legend and (values or thickness_range is not None):
            legend_values = values or [thickness_range[0], thickness_range[1]]  # type: ignore[index]
            self.set_thickness_legend(
                legend_values, unit=thickness_unit, title=thickness_legend_title,
                value_range=thickness_range,
            )


    def add_longitudinal_stiffener(
        self, radius: float, height: float, angle: float,
        radius_top: Optional[float] = None, web_height: float = 0.1,
        web_thickness: float = 0.01, flange_width: float = 0.05,
        flange_thickness: float = 0.01, color: str = "silver",
        outline: str = "black", segments: int = 4, height_segments: int = 16,
        inside: bool = False, z_offset: float = 0.0,
    ) -> None:
        lower_radius = float(radius) + (-0.5 if inside else 0.5) * web_height
        upper_base = radius if radius_top is None else radius_top
        upper_radius = float(upper_base) + (-0.5 if inside else 0.5) * web_height
        direction = Point3D(math.cos(angle), math.sin(angle), 0.0)
        start = direction * lower_radius + Point3D(0.0, 0.0, z_offset - 0.5 * height)
        end = direction * upper_radius + Point3D(0.0, 0.0, z_offset + 0.5 * height)
        up = direction * (-1.0 if inside else 1.0)
        self.add_beam(
            start, end, "T", web_height, web_thickness, flange_width,
            flange_thickness, up=up, color=color, outline=outline,
        )


    def add_ring_stiffener(
        self, radius: float, z_position: float, web_height: float = 0.1,
        web_thickness: float = 0.01, flange_width: float = 0.05,
        flange_thickness: float = 0.01, color: str = "dimgray",
        outline: str = "black", segments: int = 32, inside: bool = False,
    ) -> None:
        total = max(3, int(segments))
        web_height = max(0.0, float(web_height))
        web_thickness = max(0.0, float(web_thickness))
        flange_width = max(0.0, float(flange_width))
        flange_thickness = max(0.0, float(flange_thickness))
        radial_direction = -1.0 if inside else 1.0
        attachment_radius = max(1.0e-12, float(radius))
        tip_radius = max(
            1.0e-12, float(radius) + radial_direction * web_height
        )
        z_lower = float(z_position) - 0.5 * web_thickness
        z_upper = float(z_position) + 0.5 * web_thickness
        web_value = web_thickness * 1000.0 if web_thickness < 1.0 else web_thickness
        flange_value = (
            flange_thickness * 1000.0
            if flange_thickness < 1.0 else flange_thickness
        )
        web_color = self.thickness_color(web_value) if self._thickness_legend else color
        flange_color = (
            self.thickness_color(flange_value) if self._thickness_legend else color
        )
        angles = tuple(2.0 * math.pi * index / total for index in range(total))

        def ring(radial: float, axial: float) -> tuple[Point3D, ...]:
            return tuple(
                Point3D(radial * math.cos(angle), radial * math.sin(angle), axial)
                for angle in angles
            )

        attachment_lower = ring(attachment_radius, z_lower)
        attachment_upper = ring(attachment_radius, z_upper)
        tip_lower = ring(tip_radius, z_lower)
        tip_upper = ring(tip_radius, z_upper)
        web_faces: list[tuple[Point3D, ...]] = []
        for index in range(total):
            following = (index + 1) % total
            web_faces.extend((
                (
                    attachment_lower[index], tip_lower[index],
                    tip_lower[following], attachment_lower[following],
                ),
                (
                    attachment_upper[following], tip_upper[following],
                    tip_upper[index], attachment_upper[index],
                ),
                (
                    tip_lower[index], tip_upper[index],
                    tip_upper[following], tip_lower[following],
                ),
            ))
        self.add_faces(
            web_faces, colors=web_color, outline=outline, width=1,
            layer=20, cull_backface=False,
        )

        if flange_width > 0.0:
            flange_radius = max(
                1.0e-12,
                tip_radius + radial_direction * 0.5 * flange_thickness,
            )
            flange_lower = ring(flange_radius, float(z_position) - 0.5 * flange_width)
            flange_upper = ring(flange_radius, float(z_position) + 0.5 * flange_width)
            flange_faces = tuple(
                (
                    flange_lower[index], flange_lower[(index + 1) % total],
                    flange_upper[(index + 1) % total], flange_upper[index],
                )
                for index in range(total)
            )
            self.add_faces(
                flange_faces, colors=flange_color, outline=outline, width=1,
                layer=21, cull_backface=False,
            )


    def add_rectangular_plate(
        self, x_start: float, x_end: float, y_start: float, y_end: float,
        z: float = 0.0, color: str = "gray", outline: str = "black",
        stipple: str = "", layer: int = 5, back_color: str = "",
        nx: int = 24, ny: int = 24, opacity: Optional[float] = None,
    ) -> None:
        self.add_plane(
            abs(x_end - x_start), abs(y_end - y_start),
            center=Point3D(0.5 * (x_start + x_end), 0.5 * (y_start + y_end), z),
            nx=nx, ny=ny, color=color, outline=outline, stipple=stipple,
            layer=layer, back_color=back_color,
            opacity=1.0 if opacity is None else opacity,
        )


    def add_flat_stiffener(
        self, x_start: float, x_end: float, y: float, z_base: float,
        hw: float, b: float, color: str = "gray", outline: str = "black",
        stipple: str = "", layer_web: int = 12, layer_flange: int = 13,
        nx: int = 24, opacity: Optional[float] = None,
    ) -> None:
        alpha = 1.0 if opacity is None else opacity
        self.add_polygon(
            (Point3D(x_start, y, z_base), Point3D(x_end, y, z_base),
             Point3D(x_end, y, z_base + hw), Point3D(x_start, y, z_base + hw)),
            color, outline, layer=layer_web, stipple=stipple, opacity=alpha,
        )
        if b > 0:
            self.add_polygon(
                (Point3D(x_start, y - b / 2, z_base + hw),
                 Point3D(x_end, y - b / 2, z_base + hw),
                 Point3D(x_end, y + b / 2, z_base + hw),
                 Point3D(x_start, y + b / 2, z_base + hw)),
                color, outline, layer=layer_flange, stipple=stipple, opacity=alpha,
            )


    def add_flat_girder(
        self, x: float, y_start: float, y_end: float, z_base: float,
        ghw: float, gb: float, color: str = "gray", outline: str = "black",
        stipple: str = "", layer_web: int = 14, layer_flange: int = 15,
        ny: int = 24, opacity: Optional[float] = None,
    ) -> None:
        alpha = 1.0 if opacity is None else opacity
        self.add_polygon(
            (Point3D(x, y_start, z_base), Point3D(x, y_end, z_base),
             Point3D(x, y_end, z_base + ghw), Point3D(x, y_start, z_base + ghw)),
            color, outline, layer=layer_web, stipple=stipple, opacity=alpha,
        )
        if gb > 0:
            self.add_polygon(
                (Point3D(x - gb / 2, y_start, z_base + ghw),
                 Point3D(x - gb / 2, y_end, z_base + ghw),
                 Point3D(x + gb / 2, y_end, z_base + ghw),
                 Point3D(x + gb / 2, y_start, z_base + ghw)),
                color, outline, layer=layer_flange, stipple=stipple, opacity=alpha,
            )


    @property
    def section_box(self): return getattr(self,"_section_box",None)

    @property
    def _effective_section(self):
        from .clipping import ClipIntersection
        planes=[]
        if self._section_plane is not None and self._section_plane.enabled: planes.append(self._section_plane)
        box=getattr(self,"_section_box",None)
        if box is not None and box.enabled: planes.extend(box.planes)
        return ClipIntersection(tuple(planes)) if planes else None

    def set_section_box(self, center, half_extents, orientation=(0.,0.,0.,1.), enabled=True):
        from .clipping import SectionBox
        if getattr(self,'_backend',None) not in ('webgpu','software',None):
            raise NotImplementedError('oriented section box requires software or WebGPU backend')
        box=SectionBox(center,half_extents,orientation,enabled)
        self._section_box=box
        self._renderer.pick_dirty=True
        self._selection_index=None
        self.redraw()

    def clear_section_box(self):
        self._section_box=None
        self._renderer.pick_dirty=True
        self._selection_index=None
        self.redraw()

    def set_section_plane(
        self,
        normal: object = (1.0, 0.0, 0.0),
        offset: float = 0.0,
        *,
        enabled: bool = True,
    ) -> None:
        self._section_plane = SectionPlane(as_point(normal), offset, enabled)
        self._renderer.pick_dirty = True
        self._selection_index = None
        self.redraw()


    def clear_section_plane(self) -> None:
        if self._section_plane is not None:
            self._section_plane = None
            self._renderer.pick_dirty = True
            self._selection_index = None
            self.redraw()


    def set_camera_position(self, position: Point3D) -> None:
        self.camera.set_position(as_point(position))
        self._renderer.pick_dirty = True
        self._selection_index = None
        self.redraw()


    def set_camera_target(self, target: Point3D) -> None:
        self.camera.set_target(as_point(target))
        self._renderer.pick_dirty = True
        self._selection_index = None
        self.redraw()


    def set_view(self, azimuth_degrees: float, elevation_degrees: float) -> None:
        self.camera.set_orbit(
            azimuth=math.radians(float(azimuth_degrees)),
            elevation=math.radians(float(elevation_degrees)),
        )
        self._renderer.pick_dirty = True
        self._selection_index = None
        self.redraw()


    def set_iso_view(self) -> None:
        self.set_view(-45.0, 25.0)


    def set_top_view(self) -> None:
        self.set_view(-90.0, 89.0)


    def set_side_view(self) -> None:
        self.set_view(0.0, 0.0)


    def set_front_view(self) -> None:
        self.set_view(-90.0, 0.0)


    def reset_camera(self) -> None:
        self.camera = Camera3D()
        self.fit_to_scene(redraw=False)
        self._renderer.pick_dirty = True
        self._selection_index = None
        self.redraw()


    def _scene_bounds(self) -> Optional[tuple[np.ndarray, np.ndarray]]:
        values: list[np.ndarray] = []
        for entry in self._display_entries().values():
            handle: MeshHandle = entry["handle"]
            if handle.removed or not handle.visible:
                continue
            for _chunk_id, mesh in [(None, handle.mesh), *handle.chunks]:
                positions = mesh.positions
                if mesh.displacements is not None and handle.deformation_scale:
                    positions = positions + handle.deformation_scale * mesh.displacements
                transform = handle.transform
                world=positions @ transform[:3, :3].T + transform[:3, 3]
                section=self._effective_section
                if section is None:values.append(world)
                else:
                    clipped=[]
                    for triangle in mesh.triangles:
                        clipped.extend(p.to_tuple() for p in section.clip_polygon(world[triangle]))
                    for line in (() if mesh.lines is None else mesh.lines):
                        segment=section.clip_segment(*world[line])
                        if segment is not None:clipped.extend(p.to_tuple() for p in segment)
                    for node in (() if mesh.point_indices is None else mesh.point_indices):
                        if section.contains(world[node]):clipped.append(world[node])
                    if clipped:values.append(np.asarray(clipped))
        if not values or not any(len(value) for value in values):
            return None
        positions = np.concatenate([value for value in values if len(value)])
        return positions.min(axis=0), positions.max(axis=0)


    def fit_to_scene(self, padding: float = 1.25, redraw: bool = True) -> None:
        bounds = self._scene_bounds()
        if bounds is None:
            if redraw:
                self.redraw()
            return
        low, high = bounds
        target = 0.5 * (low + high)
        radius = max(1.0e-6, float(np.linalg.norm(high - low)) * 0.5)
        self._wheel_zoom_scale = 2.0 * radius
        width, height = self.viewport_size
        aspect = max(1.0e-9, float(width) / max(1.0, float(height)))
        limiting_tangent = math.tan(self.camera.fov / 2) * min(1.0, aspect)
        self.camera.set_target(Point3D(*target))
        self.camera.set_orbit(
            distance=max(
                self.camera.near * 2,
                radius * float(padding) / max(1.0e-9, limiting_tangent),
            )
        )
        self._renderer.pick_dirty = True
        self._selection_index = None
        if redraw:
            self.redraw()


    def set_interactive_detail(self, faces: int) -> None:
        """Accept the software LOD control; retained GPU rendering needs no rebuild."""

        if int(faces) < 1:
            raise ValueError("interactive detail must be positive")


    def set_opaque_cylinder_occluder(
        self, radius: float, height: float, center: Optional[Point3D] = None
    ) -> None:
        mesh = MeshArrays.from_mesh(
            shapes_module.cylinder(radius, height, segments=48, height_segments=1)
            .placed(origin=center)
        )
        handle = self.add_mesh_arrays(
            mesh, color=self.bg, outline="", pickable=False, depth_only=True,
        )
        self._opaque_occluders.append(handle)


    @property
    def animation_frames(self) -> int:
        return len(self._animation_cache)


    @property
    def animation_frame_index(self) -> int:
        return self._animation_frame_index


    @property
    def is_playing_animation(self) -> bool:
        return self._is_playing_animation


    def begin_animation_cache(self) -> None:
        self.stop_animation()
        self._animation_cache.clear()
        self._animation_frame_index = 0


    @staticmethod
    def _copy_chunk_semantics(
        caches: dict[object, dict[str, Any]],
    ) -> dict[object, dict[str, dict[str, np.ndarray]]]:
        """Copy chunk-local semantic inverses for an immutable frame."""

        return {
            chunk_id: {
                name: {
                    key: np.asarray(value).copy()
                    for key, value in values.items()
                }
                for name, values in cache.items()
                if isinstance(values, dict)
            }
            for chunk_id, cache in caches.items()
        }


    def capture_animation_frame(self) -> None:
        meshes: list[dict[str, Any]] = []
        previous_items = self._animation_cache[-1]["meshes"] if self._animation_cache else ()
        for entry in self._entries.values():
            handle: MeshHandle = entry["handle"]
            if handle.removed:
                continue
            previous = previous_items[len(meshes)] if len(meshes) < len(previous_items) else None
            previous_chunks = {} if previous is None else {
                key: mesh for key, mesh, _owners, _resolver in previous["chunks"]
            }
            meshes.append({
                "mesh": _animation_snapshot(handle.mesh, None if previous is None else previous["mesh"]),
                "chunks": tuple(
                    (key, _animation_snapshot(mesh, previous_chunks.get(key)), owners, resolver)
                    for key, mesh, owners, resolver in handle.chunk_records
                ),
                "appearance": dict(entry.get("appearance", {})),
                "outline_groups": None if entry.get("outline_groups") is None else np.asarray(entry["outline_groups"]).copy(),
                "outline_vertex_ids": None if entry.get("outline_vertex_ids") is None else np.asarray(entry["outline_vertex_ids"]).copy(),
                "transform": np.asarray(handle.transform).copy(),
                "deformation_scale": handle.deformation_scale,
                "selected": np.asarray(handle.selected_elements).copy(),
                "visible": handle.visible,
                "owners": entry.get("owners"),
                "owner_resolver": entry.get("owner_resolver"),
                "layer": int(entry.get("layer", 0)),
                "tags": frozenset(entry.get("tags", ())),
                "item": int(entry.get("item", -1)),
                "semantic_elements": {
                    key: np.asarray(value).copy()
                    for key, value in entry.get("semantic_elements", {}).items()
                },
                "hit_elements": {
                    key: np.asarray(value).copy()
                    for key, value in entry.get("hit_elements", {}).items()
                },
                "semantic_lines": {
                    key: np.asarray(value).copy()
                    for key, value in entry.get("semantic_lines", {}).items()
                },
                "hit_lines": {
                    key: np.asarray(value).copy()
                    for key, value in entry.get("hit_lines", {}).items()
                },
                "semantic_points": {
                    key: np.asarray(value).copy()
                    for key, value in entry.get("semantic_points", {}).items()
                },
                "hit_points": {
                    key: np.asarray(value).copy()
                    for key, value in entry.get("hit_points", {}).items()
                },
                "chunk_semantics": self._copy_chunk_semantics(
                    entry.get("chunk_semantics", {})
                ),
            })
        self._animation_cache.append({
            "meshes": tuple(meshes),
            "world_text": tuple(dict(value) for value in self._world_text),
            "legend": (
                None if self._thickness_legend is None
                else dict(self._thickness_legend)
            ),
            "highlighted_tags": self._highlighted_tags,
            "preselected_key": self._preselected_key,
            "preselection_from_hit": self._preselection_from_hit,
            "highlight_fill": self._highlight_fill,
            "highlight_outline": self._highlight_outline,
        })


    def _restore_live_renderer(self) -> None:
        for handle in self._animation_handles:
            self._renderer.remove_mesh(handle)
        self._animation_handles.clear()
        self._animation_entries.clear()
        self._animation_frame_active = False
        for entry in self._entries.values():
            handle = entry["handle"]
            if handle.removed:
                continue
            self._renderer.add_mesh(handle, **{
                key: value for key, value in dict(entry.get("appearance", {}),scalar_range=handle.appearance.scalar_range,colormap=handle.appearance.colormap).items()
                if key in {
                    "color", "line_color", "point_color", "point_outline", "line_width", "point_size",
                    "opacity", "cull_backface", "line_overlay", "point_overlay", "lit", "stipple",
                    "stipple_phase",
                    "pickable", "depth_only", "scalar_range", "colormap",
                    "layer",
                    "mesh_lines",
                    "face_colors", "back_color", "invalid_color",
                }
            })
        self._selection_index = None
        self._selection_index_key = None


    def _animation_entry(self, handle, item):
        """Per-frame display entry for one animation mesh handle."""

        return {
            "handle": handle,
            "owners": item["owners"],
            "owner_resolver": item["owner_resolver"],
            "appearance": item["appearance"],
            "outline_groups": item.get("outline_groups"),
            "outline_vertex_ids": item.get("outline_vertex_ids"),
            "outline_topology": handle.mesh.triangles,
            "layer": item["layer"],
            "tags": item["tags"],
            "item": item["item"],
            "face_colors": item["appearance"].get("face_colors"),
            "semantic_elements": {
                key: np.asarray(value).copy()
                for key, value in item["semantic_elements"].items()
            },
            "hit_elements": {
                key: np.asarray(value).copy()
                for key, value in item["hit_elements"].items()
            },
            "semantic_lines": {
                key: np.asarray(value).copy()
                for key, value in item["semantic_lines"].items()
            },
            "hit_lines": {
                key: np.asarray(value).copy()
                for key, value in item["hit_lines"].items()
            },
            "semantic_points": {
                key: np.asarray(value).copy()
                for key, value in item["semantic_points"].items()
            },
            "hit_points": {
                key: np.asarray(value).copy()
                for key, value in item["hit_points"].items()
            },
            "chunk_semantics": self._copy_chunk_semantics(
                item.get("chunk_semantics", {})
            ),
        }

    def _animation_mesh_compatible(self, current, replacement) -> bool:
        """Exact topology guard for reusing a handle with new frame arrays."""

        for field in _ANIMATION_TOPOLOGY_FIELDS:
            if not _arrays_equal(getattr(current, field), getattr(replacement, field)):
                return False
        if np.asarray(current.positions).shape != np.asarray(replacement.positions).shape:
            return False
        for field in _ANIMATION_VALUE_FIELDS:
            if not _value_shapes_compatible(
                getattr(current, field), getattr(replacement, field)
            ):
                return False
        return True

    def _animation_chunk_compatible(self, current, chunk) -> bool:
        """Chunks have no granular mutation API, so any changed chunk
        data (positions, displacements, scalars, active mask) must
        reject reuse; the full rebuild path installs the new arrays."""
        if not self._animation_mesh_compatible(current, chunk):
            return False
        if not _arrays_equal(current.positions, chunk.positions):
            return False
        for field in _ANIMATION_VALUE_FIELDS:
            if not _arrays_equal(getattr(current, field), getattr(chunk, field)):
                return False
        return True

    def _animation_item_compatible(self, handle, item) -> bool:
        if not self._animation_mesh_compatible(handle.mesh, item["mesh"]):
            return False
        chunks = item["chunks"]
        existing = handle.chunks
        if len(chunks) != len(existing):
            return False
        for (chunk_id, chunk, _owners, _resolver), (current_id, current) in zip(chunks, existing):
            if chunk_id != current_id or not self._animation_chunk_compatible(current, chunk):
                return False
        entry = self._animation_entries.get(id(handle))
        if entry is None:
            return False
        # Static appearance must match exactly; scalar range and palette are
        # dynamic and flow through the handle's appearance mutator instead.
        appearance = item["appearance"]
        current_appearance = entry["appearance"]
        return all(
            appearance.get(key) == current_appearance.get(key)
            for key in _ANIMATION_STATIC_APPEARANCE_KEYS
        )

    def _apply_animation_item(self, handle, item) -> None:
        """Push one frame's dynamic arrays through the handle mutators."""

        mesh = item["mesh"]
        current = handle.mesh
        if not _arrays_equal(current.positions, mesh.positions):
            handle.update_positions(mesh.positions)
        if not _arrays_equal(current.displacements, mesh.displacements):
            handle.update_displacements(mesh.displacements)
        if (not _arrays_equal(current.node_scalars, mesh.node_scalars)
                or not _arrays_equal(current.element_scalars, mesh.element_scalars)):
            handle.update_scalar_fields(
                node_scalars=mesh.node_scalars,
                element_scalars=mesh.element_scalars,
            )
        if not _arrays_equal(current.active_elements, mesh.active_elements):
            handle.set_active_elements(mesh.active_elements)
        for chunk_id, _chunk, owners, resolver in item["chunks"]:
            if handle.chunk_ownership(chunk_id) != (owners, resolver):
                handle.set_chunk_ownership(chunk_id, owners, owner_resolver=resolver)
        if not _arrays_equal(handle.transform, item["transform"]):
            handle.set_transform(item["transform"])
        handle.set_deformation_scale(item["deformation_scale"])
        if not _arrays_equal(handle.selected_elements, item["selected"]):
            handle.set_selected_elements(item["selected"])
        handle.set_visible(item["visible"])
        handle.update_appearance(
            scalar_range=item["appearance"].get("scalar_range"),
            colormap=item["appearance"].get("colormap"),
        )

    def _update_animation_handles(self, frame) -> bool:
        """Reuse the live animation handles when the frame is compatible.

        Compatibility is verified for every item before any mutation, so an
        incompatible frame leaves the previous frame's scene untouched for
        the full rebuild path.  Live entries stay detached from the
        renderer exactly as the rebuild path detaches them.
        """

        items = frame["meshes"]
        handles = self._animation_handles
        if not handles or len(items) != len(handles):
            return False
        for handle, item in zip(handles, items):
            if not self._animation_item_compatible(handle, item):
                return False
        for entry in self._entries.values():
            self._renderer.remove_mesh(entry["handle"])
        entries = {}
        for handle, item in zip(handles, items):
            self._apply_animation_item(handle, item)
            entries[id(handle)] = self._animation_entry(handle, item)
        self._animation_entries = entries
        return True

    def _finish_animation_frame(self, frame) -> None:
        self._world_text = [dict(value) for value in frame["world_text"]]
        self._thickness_legend = (
            None if frame["legend"] is None else dict(frame["legend"])
        )
        self._highlighted_tags = frame["highlighted_tags"]
        self._preselected_key = frame["preselected_key"]
        self._preselection_from_hit = frame["preselection_from_hit"]
        self._highlight_fill = frame["highlight_fill"]
        self._highlight_outline = frame["highlight_outline"]
        self._selection_index = None
        self._selection_index_key = None
        self._apply_highlight_masks()

    def _show_animation_frame(self, index: int) -> None:
        frame = self._animation_cache[index]
        if self._animation_frame_active and self._animation_handles:
            try:
                if self._update_animation_handles(frame):
                    self._finish_animation_frame(frame)
                    return
            except Exception:
                # A failed in-place mutation must not leave a partially
                # updated live scene; the full rebuild below replaces the
                # handles wholesale and restores a valid frame.
                pass
        for entry in self._entries.values():
            self._renderer.remove_mesh(entry["handle"])
        for handle in self._animation_handles:
            self._renderer.remove_mesh(handle)
        self._animation_handles.clear()
        self._animation_entries.clear()
        self._animation_frame_active = True
        for item in frame["meshes"]:
            handle = MeshHandle(item["mesh"],scalar_range=item["appearance"].get("scalar_range"),colormap=item["appearance"].get("colormap"))
            for key, mesh, owners, resolver in item["chunks"]:
                handle.add_chunk(
                    key,
                    mesh,
                    owners=owners,
                    owner_resolver=resolver,
                )
            handle.set_transform(item["transform"])
            handle.set_deformation_scale(item["deformation_scale"])
            handle.set_selected_elements(item["selected"])
            handle.set_visible(item["visible"])
            self._renderer.add_mesh(handle, **{
                key: value for key, value in item["appearance"].items()
                if key in _ANIMATION_RENDERER_APPEARANCE_KEYS
            })
            self._animation_handles.append(handle)
            self._animation_entries[id(handle)] = self._animation_entry(handle, item)
        self._finish_animation_frame(frame)


    def play_animation(self, fps: float = 30, fast: Optional[bool] = None) -> None:
        fps = float(fps)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("animation fps must be positive and finite")
        interval = 1000 / fps
        if not math.isfinite(interval) or interval > 2_147_483_647:
            raise ValueError("animation fps exceeds the host timer interval range")
        delay = max(1, int(round(interval)))
        del fast  # API-compatible; GPU renders the full retained frame.
        if not self._animation_cache:
            return
        self.stop_animation()
        self._animation_live_hud = {
            "world_text": [dict(value) for value in self._world_text],
            "legend": (
                None if self._thickness_legend is None
                else dict(self._thickness_legend)
            ),
            "highlighted_tags": self._highlighted_tags,
            "preselected_key": self._preselected_key,
            "preselection_from_hit": self._preselection_from_hit,
            "highlight_fill": self._highlight_fill,
            "highlight_outline": self._highlight_outline,
        }
        self._is_playing_animation = True

        def tick() -> None:
            if not self._is_playing_animation:
                return
            self._show_animation_frame(self._animation_frame_index)
            self._animation_frame_index = (
                self._animation_frame_index + 1
            ) % len(self._animation_cache)
            self._animation_after_id = self.after(delay, tick)

        tick()


    def _project_surface_outline(self, world, loop):
        polygon = world[list(loop)]
        if self._effective_section is not None and self._effective_section.enabled:
            polygon = np.asarray([point.to_tuple() for point in self._effective_section.clip_polygon(polygon)]).reshape((-1, 3))
        right, up, forward = self.camera.basis()
        basis = np.asarray((right.to_tuple(), up.to_tuple(), forward.to_tuple()))
        camera_polygon = (polygon - np.asarray(self.camera.position.to_tuple())) @ basis.T
        camera_polygon = self._far_clip(self._near_clip(camera_polygon, self.camera.near), self.camera.far)
        if len(camera_polygon) < 3:
            return ()
        width, height = self._host.framebuffer_size()
        scale = 0.5 * height / math.tan(self.camera.fov * 0.5)
        return tuple((0.5 * width + point[0] * scale / point[2], 0.5 * height - point[1] * scale / point[2]) for point in camera_polygon)

    def _project_outline_segment(self, segment, frame=None):
        if frame is None:
            frame = _FrameProjection(self)
        if self._effective_section is not None:
            segment = self._effective_section.clip_segment(*segment)
            if segment is None:
                return ()
            segment = np.asarray([point.to_tuple() for point in segment])
        segment = (np.asarray(segment) - frame.origin) @ frame.basis.T
        for limit, keep_greater in ((frame.near, True), (frame.far, False)):
            inside = segment[:, 2] >= limit if keep_greater else segment[:, 2] <= limit
            if not inside.any():
                return ()
            if not inside.all():
                amount = (limit - segment[0, 2]) / (segment[1, 2] - segment[0, 2])
                segment[0 if not inside[0] else 1] = segment[0] + amount * (segment[1] - segment[0])
        width, height = frame.framebuffer
        scale = .5 * height / math.tan(self.camera.fov * .5)
        return tuple((.5 * width + point[0] * scale / point[2], .5 * height - point[1] * scale / point[2], point[2]) for point in segment)

    @staticmethod
    def _outline_groups(entry, chunk_id, mesh):
        groups = entry.get("outline_groups") if chunk_id is None else None
        if groups is not None:
            topology = entry.get("outline_topology")
            if len(groups) != mesh.triangle_count or (topology is not mesh.triangles and not np.array_equal(topology, mesh.triangles)):
                entry["outline_groups"] = None
                entry["outline_vertex_ids"] = None
                return None
        return groups

    def _surface_outline_segments(self, entry, chunk_id, mesh, triangles, world, frame=None):
        if frame is None:
            frame = _FrameProjection(self)
        groups = self._outline_groups(entry, chunk_id, mesh)
        depths = (np.asarray(world) - frame.origin) @ frame.forward
        plane = self._effective_section
        if (depths.size and depths.min() > frame.near and depths.max() < frame.far
                and (plane is None or not plane.enabled)):
            # Preserve the same semantic boundary loops; only projection is
            # batched. No clipping can occur with every vertex inside depth.
            camera = (np.asarray(world) - frame.origin) @ frame.basis.T
            width, height = frame.framebuffer
            scale = .5 * height / math.tan(self.camera.fov * .5)
            screen = np.column_stack((
                .5 * width + camera[:, 0] * scale / camera[:, 2],
                .5 * height - camera[:, 1] * scale / camera[:, 2],
                camera[:, 2],
            ))
            for loop in _surface_outline_loops(mesh, triangles, groups,entry.get("outline_vertex_ids") if chunk_id is None else None):
                edges = [loop] if len(loop) == 2 else zip(loop, (*loop[1:], loop[0]))
                for a, b in edges:
                    yield (tuple(screen[a]), tuple(screen[b]))
            return
        for loop in _surface_outline_loops(mesh, triangles, groups,entry.get("outline_vertex_ids") if chunk_id is None else None):
            edges = [loop] if len(loop) == 2 else zip(loop, (*loop[1:], loop[0]))
            for edge in edges:
                points = self._project_outline_segment(world[list(edge)], frame)
                if points:
                    yield points
        # Clipping creates actual boundaries through filled triangles. Keep
        # their collinear pieces rather than closing each hole's boundary ring
        # across empty space. Their endpoints come from triangle/plane cuts;
        # no positional welding or inferred surface ownership is involved.
        def cut(polygon, distances):
            if np.all(distances == 0):
                return ()
            intersections = []
            for i, distance in enumerate(distances):
                j = (i + 1) % len(polygon)
                if distance == 0:
                    intersections.append(polygon[i])
                elif distance * distances[j] < 0:
                    amount = distance / (distance - distances[j])
                    intersections.append(polygon[i] + amount * (polygon[j] - polygon[i]))
            return intersections if len(intersections) == 2 else ()
        # A depth limit can only cut a triangle when some vertex of the mesh
        # actually reaches it; when the whole mesh sits strictly inside both
        # bounds the per-triangle scan cannot produce a segment.
        depths = (np.asarray(world) - frame.origin) @ frame.forward
        limits = [limit for limit, crosses in (
            (frame.near, bool(depths.size) and depths.min() <= frame.near),
            (frame.far, bool(depths.size) and depths.max() >= frame.far)) if crosses]
        for triangle in triangles:
            polygon = world[mesh.triangles[triangle]]
            plane = self._effective_section
            if plane is not None and plane.enabled:
                for part in plane.planes:
                    section = cut(polygon, np.asarray([part.signed_distance(point) for point in polygon]))
                    if len(section):
                        points = self._project_outline_segment(section, frame)
                        if points:
                            yield points
                polygon = np.asarray([point.to_tuple() for point in plane.clip_polygon(polygon)]).reshape((-1, 3))
            for limit in limits:
                section = cut(polygon, (polygon - frame.origin) @ frame.forward - limit)
                if len(section):
                    points = self._project_outline_segment(section, frame)
                    if points:
                        yield points

    def _highlight_surface_outlines(self, hud, active):
        for entry in self._display_entries().values():
            handle = entry["handle"]
            if handle.removed or not handle.visible or entry["appearance"].get("depth_only"):
                continue
            for chunk_id, mesh in [(None, handle.mesh), *handle.chunks]:
                positions = mesh.positions
                if mesh.displacements is not None:
                    positions = positions + handle.deformation_scale * mesh.displacements
                world = positions @ handle.transform[:3, :3].T + handle.transform[:3, 3]
                selected, preselected = [], []
                masks = getattr(self._renderer, "masks", {}) if chunk_id is None else getattr(self._renderer, "chunk_masks", {})
                mask = masks.get(id(handle) if chunk_id is None else (id(handle), chunk_id), {})
                hidden = set(mask.get("hidden_elements", ()))
                for triangle in range(mesh.triangle_count):
                    element = int(mesh.triangle_to_element[triangle]) if mesh.triangle_to_element is not None else triangle
                    if element in hidden or (mesh.active_elements is not None and not mesh.active_elements[element]):
                        continue
                    binding = self._selection_binding(handle, entry, "triangle", triangle, chunk_id=chunk_id) if entry["appearance"].get("pickable", True) else None
                    if not self._semantic_binding_visible(binding):
                        continue
                    keys = set(entry.get("tags", ()))
                    if binding is not None:
                        keys.update(owner.key for owner in binding.owners)
                    matched = keys & active
                    if not matched:
                        continue
                    points = self._project_surface_outline(world, mesh.triangles[triangle])
                    if len(points) < 3:
                        continue
                    if entry["appearance"].get("cull_backface", True):
                        area = sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(points, (*points[1:], points[0])))
                        if area >= -1.e-9:
                            continue
                    target = preselected if self._preselected_key in matched and not matched & self._highlighted_tags else selected
                    target.append(triangle)
                for triangles, color in ((selected, self._highlight_outline), (preselected, "#b77900")):
                    ratio = self.pixel_ratio
                    for points in self._surface_outline_segments(entry, chunk_id, mesh, triangles, world):
                        hud.line(*((point[0] / ratio, point[1] / ratio) for point in points), color, width=2.5)

    def _render_hud(self, viewport: tuple[int, int], *, target=None,
                    gesture: bool = True) -> None:
        """Render labels, legends, selection outlines and gestures in OpenGL.

        ``gesture=False`` omits the selection marquee and section gizmo, which
        a host may draw separately with ``_render_gesture_hud``.
        """

        ratio = self._sync_pixel_ratio()
        hud = self._hud
        # Only pass the ratio when it matters, so HUD implementations written
        # for the one-argument contract keep working at ratio 1.
        if ratio == 1.0:
            hud.begin(viewport)
        else:
            hud.begin(viewport, ratio)
        # Lay out in logical pixels; the HUD scales sizes to device pixels.
        width, height = viewport[0] / ratio, viewport[1] / ratio

        def logical(point):
            return (point[0] / ratio, point[1] / ratio)

        def project(point):
            projected = self.project_point(point)
            if projected is None:
                return None
            return (projected[0] / ratio, projected[1] / ratio, projected[2])
        callouts=[]
        for value in sorted(self._world_text, key=lambda item: item["layer"]):
            plane = self._effective_section
            if plane is not None and plane.enabled and not plane.contains(value["point"]):
                continue
            projected = project(value["point"])
            if projected is not None:
                text_depth = None
                if not value["draw_overlay"]:
                    near, far = float(self.camera.near), float(self.camera.far)
                    camera_depth = max(near, float(projected[2]))
                    text_depth = (
                        far / (far - near)
                        - far * near / ((far - near) * camera_depth)
                        - 1.0e-5
                    )
                if value.get('callout',False):
                    key=value.get('callout_key') or repr((value['point'].to_tuple(),value['text']))
                    callouts.append({'key':key,'text':value['text'],'anchor':projected[:2],
                                     'font':value['font'],'depth':text_depth})
                else:
                    hud.text(
                        projected[:2], value["text"], value["color"],
                        font=value["font"], anchor=value["anchor"], depth=text_depth,
                    )
        from .callouts import draw_callouts
        self._callout_placements,self._callout_omitted=draw_callouts(hud,callouts,width,height)

        if self._show_axis_indicator and width >= 95 and height >= 95:
            right, up, _forward = self.camera.basis()
            origin = (58.0, height - 58.0)
            for text_value, axis, color in (
                ("X", Point3D(1, 0, 0), "#9b111e"),
                ("Y", Point3D(0, 1, 0), "#159447"),
                ("Z", Point3D(0, 0, 1), "#0d47a1"),
            ):
                end = (
                    origin[0] + axis.dot(right) * 42,
                    origin[1] - axis.dot(up) * 42,
                )
                hud.line(origin, end, color, width=2.0)
                dx, dy = end[0] - origin[0], end[1] - origin[1]
                length = max(1.0, math.hypot(dx, dy))
                normal = (-dy / length, dx / length)
                back = (end[0] - 8 * dx / length, end[1] - 8 * dy / length)
                hud.line(end, (back[0] + 4 * normal[0], back[1] + 4 * normal[1]), color, width=2)
                hud.line(end, (back[0] - 4 * normal[0], back[1] - 4 * normal[1]), color, width=2)
                hud.text((end[0] + 9 * dx / length, end[1] + 9 * dy / length),
                         text_value, color, font=("Segoe UI", 10, "bold"))

        if self.show_axis_ruler:
            bounds = self._scene_bounds()
            if bounds is not None:
                low, high = bounds
                origin = Point3D(*low)
                axes = (
                    (Point3D(high[0], low[1], low[2]), "X", low[0], high[0]),
                    (Point3D(low[0], high[1], low[2]), "Y", low[1], high[1]),
                    (Point3D(low[0], low[1], high[2]), "Z", low[2], high[2]),
                )
                projected_origin = project(origin)
                if projected_origin is not None:
                    hud.text(projected_origin[:2],
                             f"({low[0]:g}, {low[1]:g}, {low[2]:g})",
                             "#1f2937", font=("Segoe UI", 8, ""), anchor="s")
                    for endpoint, axis_name, minimum, maximum in axes:
                        projected = project(endpoint)
                        if projected is None:
                            continue
                        hud.line(projected_origin[:2], projected[:2], "#1f2937", width=1.5)
                        hud.text(projected[:2], f"{axis_name} {maximum:g}", "#1f2937",
                                 font=("Segoe UI", 8, "bold"), anchor="n")
                        dx = projected[0] - projected_origin[0]
                        dy = projected[1] - projected_origin[1]
                        length = max(1.0, math.hypot(dx, dy))
                        normal = (-dy / length, dx / length)
                        for tick in range(1, 5):
                            fraction = tick / 5.0
                            world_tick = origin + (endpoint - origin) * fraction
                            screen_tick = project(world_tick)
                            if screen_tick is None:
                                continue
                            point = screen_tick[:2]
                            hud.line(
                                (point[0] - 3 * normal[0], point[1] - 3 * normal[1]),
                                (point[0] + 3 * normal[0], point[1] + 3 * normal[1]),
                                "#1f2937",
                            )
                            hud.text(
                                (point[0] + 5 * normal[0], point[1] + 5 * normal[1]),
                                f"{minimum + fraction * (maximum - minimum):g}",
                                "#374151", font=("Segoe UI", 7, ""), anchor="w",
                            )

        legend = self._thickness_legend
        if legend is not None:
            legend_width = int(legend["width"])
            font_size = int(legend.get("font_size", 10))
            title_font_size = min(30, font_size + 1)
            row_height = max(20, font_size + 8)
            x0, y0 = width - legend_width - 8, 8
            values = list(legend["values"])
            continuous = len(values) > 10 or not values
            box_height = (
                max(150, 42 + 8 * font_size)
                if continuous
                else 36 + row_height * len(values)
            )
            hud.quad((x0, y0, width - 8, y0 + box_height), "#f8fafc", alpha=0.96)
            hud.rectangle((x0, y0, width - 8, y0 + box_height), "#64748b")
            hud.text((x0 + 7, y0 + 6), legend["title"], "#0f172a",
                     font=("Segoe UI", title_font_size, "bold"), anchor="nw")
            if continuous:
                minimum, maximum = legend["minimum"], legend["maximum"]
                for index in range(48):
                    fraction = index / 47.0
                    color = _interpolate_thickness_color(
                        maximum - fraction * (maximum - minimum), minimum, maximum
                    )
                    top = y0 + title_font_size + 18 + 1.7 * index
                    hud.quad((x0 + 8, top, x0 + 28, top + 2.2), color)
                scale_top = y0 + title_font_size + 18
                hud.text((x0 + 35, scale_top), f"{maximum:g} {legend['unit']}",
                         "#0f172a", font=("Segoe UI", font_size, ""), anchor="nw")
                hud.text((x0 + 35, scale_top + 82), f"{minimum:g} {legend['unit']}",
                         "#0f172a", font=("Segoe UI", font_size, ""), anchor="sw")
            else:
                colors = list(legend["colors"])
                for row, value in enumerate(reversed(values)):
                    source_index = len(values) - row - 1
                    color = colors[source_index] if colors else _interpolate_thickness_color(
                        value, legend["minimum"], legend["maximum"]
                    )
                    top = y0 + title_font_size + 18 + row_height * row
                    swatch_height = max(13, font_size)
                    hud.quad((x0 + 8, top, x0 + 25, top + swatch_height), color)
                    hud.text(
                        (x0 + 31, top + swatch_height / 2.0),
                        f"{value:g} {legend['unit']}",
                        "#0f172a", font=("Segoe UI", font_size, ""), anchor="w",
                    )

        active = set(self._highlighted_tags)
        if self._preselected_key:
            active.add(self._preselected_key)
        # Retained FE scenes use compact GPU masks for camera-time selection.
        # Screen-space custom outlines are bounded to small legacy scenes so
        # orbiting a million-triangle mesh never projects elements in Python.
        if (
            active and getattr(self,'_backend',None)!='webgpu'
            # Semantic selection already has retained GPU masks.  The legacy
            # screen-space outline remains useful while stationary, but
            # rebuilding its projected primitive index for every changed
            # camera matrix makes small/medium CAD scenes slower on the GPU
            # than the Tk fallback.  Defer that optional outline until the
            # pan/orbit gesture ends.
            and not getattr(self, "_drag", "")
            and getattr(self, "_wheel_finish_after_id", None) is None
            and self._display_primitive_count(_CPU_OUTLINE_LIMIT)
            <= _CPU_OUTLINE_LIMIT
        ):
            item_tags = {
                int(entry.get("item", -1)): set(entry.get("tags", ()))
                for entry in self._display_entries().values()
            }
            mesh_line_items = {
                int(entry.get("item", -1))
                for entry in self._display_entries().values()
                if entry.get("appearance", {}).get("mesh_lines", False)
            }
            index = self._projected_selection_index()
            self._highlight_surface_outlines(hud, active)
            for primitive in index.primitives:
                keys = set(item_tags.get(primitive.item, ()))
                if primitive.binding is not None:
                    keys.update(owner.key for owner in primitive.binding.owners)
                matched = keys & active
                if not matched:
                    continue
                preselected = self._preselected_key in matched and not (
                    matched & self._highlighted_tags
                )
                color = "#b77900" if preselected else self._highlight_outline
                if primitive.shape == "polygon":
                    continue
                elif primitive.shape == "segment":
                    if primitive.item in mesh_line_items:
                        continue
                    hud.line(logical(primitive.points[0]), logical(primitive.points[1]), color, width=3.0)
                else:
                    hud.circle(logical(primitive.points[0]), max(5.0, primitive.radius / ratio + 2), color, width=2.0)

        if gesture:
            self._draw_gesture_hud(hud, logical)
        if target is None:
            hud.render()
        else:
            hud.render(target=target)

    def _draw_gesture_hud(self, hud, logical) -> None:
        """Selection marquee/lasso, then the section gizmo (drawing order)."""

        if self._selection_dragging and self._selection_press and self._selection_current:
            start, current = logical(self._selection_press), logical(self._selection_current)
            if self._selection_config.tool is SelectionTool.LASSO:
                hud.polyline(
                    tuple((*(logical(point) for point in self._selection_points), current)),
                    "#2563eb", width=2.0,
                )
            else:
                crossing = bool(self._selection_config.directional and current[0] < start[0])
                color = "#16a34a" if crossing else "#2563eb"
                fill = "#dcfce7" if crossing else "#dbeafe"
                hud.rectangle((*start, *current), color, width=2.0,
                              fill=fill, fill_alpha=0.22)

        gizmo=getattr(self,"_section_gizmo",None)
        if gizmo is not None:gizmo.draw(hud)

    def _gesture_hud_active(self) -> bool:
        """True while a selection marquee/lasso is being drawn."""

        return bool(self._selection_dragging and self._selection_press
                    and self._selection_current)

    def _render_gesture_hud(self, viewport: tuple[int, int], *, target=None) -> None:
        """Render only the part ``_render_hud(gesture=False)`` leaves out."""

        ratio = self._sync_pixel_ratio()
        hud = self._hud
        if ratio == 1.0:
            hud.begin(viewport)
        else:
            hud.begin(viewport, ratio)
        self._draw_gesture_hud(hud, lambda point: (point[0] / ratio, point[1] / ratio))
        if target is None:
            hud.render()
        else:
            hud.render(target=target)

    def _redraw_selection_drag(self) -> None:
        """Redraw after a selection drag moved; hosts may repaint cheaply."""

        self.redraw()


    def redraw(self) -> None:
        if not self._closed and not self._suspend_redraw:
            self._host.request_redraw()


    def clear(self, keep_canvas: bool = False) -> None:
        previous_suspend = self._suspend_redraw
        self._suspend_redraw = previous_suspend or bool(keep_canvas)
        try:
            self.stop_animation()
            for entry in list(self._entries.values()):
                entry["handle"].remove()
            self._entries.clear()
            self._world_text.clear()
            self._thickness_legend = None
            self._opaque_occluders.clear()
            self._selection_index = None
            self._preselected_key = None
            self._preselection_from_hit = False
            self._hover_key = None
            self._cycle_candidates = ()
            self._cycle_anchor = None
            self._cycle_index = -1
            self._selection_press = None
            self._selection_current = None
            self._selection_points = []
            self._selection_dragging = False
            self._selection_press_hit_keys = frozenset()
            self._selection_operation = SelectionOperation.REPLACE
            self._selection_modifiers = (False, False, False)
        finally:
            self._suspend_redraw = previous_suspend
        if keep_canvas and hasattr(self._host, "cancel_redraw"):
            self._host.cancel_redraw()
        if not keep_canvas:
            self.redraw()
