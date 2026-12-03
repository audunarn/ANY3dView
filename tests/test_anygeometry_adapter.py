"""ANYgeometry adapter regressions for owner-decoded geometry documents."""

from __future__ import annotations

from dataclasses import dataclass
import importlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

anygeometry = pytest.importorskip("anygeometry")
pytest.importorskip("mapbox_earcut", reason="positive adapter tests require the geometry extra")

from any3dview import MeshHandle
from any3dview.adapters.anygeometry import DisplayMode, DisplayPolicy, GeometryLayer


def test_schema_five_exact_curves_use_owner_evaluation_after_round_trip():
    from any3dview.adapters.anygeometry.tessellation import sampled_edge
    from any3dview.adapters.anygeometry.policy import TessellationPolicy
    model=anygeometry.GeometryModel()
    first=anygeometry.Cylinder((0,0,-2),(0,0,1),(1,0,0),1,4)
    second=anygeometry.Cylinder((0,-2,0),(0,1,0),(1,0,0),1,4)
    curves=(anygeometry.EllipticArc((0,0,0),(2,0,0),(0,1,1),0.,np.pi/2),
            anygeometry.CylinderIntersectionCurve(first,second,0.,np.pi/2,1))
    edges=[]
    for curve in curves:
        start,end=model.add_points(curve.evaluate([0.,1.]))
        edges.append(model.add_curve(start,end,curve))
    document=anygeometry.to_dict(model)
    assert document['version']==5
    restored=anygeometry.from_dict(document)
    before=anygeometry.to_dict(restored)
    for edge,curve in zip(edges,curves):
        values=sampled_edge(restored,edge,TessellationPolicy(),0)
        assert values.shape[1]==3 and len(values)>2
        assert np.isfinite(values).all()
        np.testing.assert_allclose(values[[0,-1]],curve.evaluate([0.,1.]),atol=1e-12)
        if isinstance(curve,anygeometry.CylinderIntersectionCurve):
            np.testing.assert_allclose(values[:,0]**2+values[:,1]**2,1.,atol=1e-12)
            np.testing.assert_allclose(values[:,0]**2+values[:,2]**2,1.,atol=1e-12)
    assert anygeometry.to_dict(restored)==before


def test_schema_four_document_written_by_0_4_0_loads_and_displays():
    # Protects schema 4 now that ANYgeometry 0.4.0 is no longer installed in CI.
    from any3dview.adapters.anygeometry.tessellation import sampled_edge
    from any3dview.adapters.anygeometry.policy import TessellationPolicy
    path = Path(__file__).with_name("data") / "anygeometry_0_4_0_schema4.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    assert document["version"] == 4
    model = anygeometry.from_dict(document)

    arcs = [edge for edge in model.edges.values() if type(edge.curve).__name__ == "Arc"]
    assert len(arcs) == 1
    values = sampled_edge(model, arcs[0].id, TessellationPolicy(), 0)
    assert len(values) > 2
    np.testing.assert_allclose(np.linalg.norm(values - (2.0, 0.0, 0.0), axis=1), 1.0, atol=1e-12)

    viewer = _QueuedViewer()
    layer = GeometryLayer(model, DisplayPolicy(mode=DisplayMode.STRUCTURAL)).attach(viewer)
    assert sum(handle.mesh.triangle_count for _key, handle in layer.handles) == 2
    layer.close()


@dataclass
class _AddedMesh:
    handle: MeshHandle
    options: dict[str, Any]


class _QueuedViewer:
    def __init__(self) -> None:
        self.added: list[_AddedMesh] = []
        self.idle: list[Any] = []
        self.timers: dict[int, Any] = {}
        self._next_timer = 1

    def add_mesh_arrays(self, mesh, **options):
        handle = MeshHandle(mesh)
        self.added.append(_AddedMesh(handle, options))
        return handle

    def after_idle(self, callback):
        self.idle.append(callback)
        return len(self.idle)

    def after(self, _milliseconds, callback):
        identifier = self._next_timer
        self._next_timer += 1
        self.timers[identifier] = callback
        return identifier

    def after_cancel(self, identifier):
        self.timers.pop(identifier, None)

    def submit_update(self, callback, *args, **kwargs):
        self.idle.append(lambda: callback(*args, **kwargs))

    def flush_idle(self) -> None:
        while self.idle:
            callbacks, self.idle = self.idle, []
            for callback in callbacks:
                callback()


def _plate(model, x0: float, x1: float) -> tuple[int, tuple[int, ...]]:
    vertices = model.add_points(
        ((x0, 0.0, 0.0), (x1, 0.0, 0.0), (x1, 1.0, 0.0), (x0, 1.0, 0.0))
    )
    return model.add_plate(vertices), vertices


def test_layer_compiles_packed_model_owners_and_unsubscribes() -> None:
    model = anygeometry.GeometryModel()
    face, _vertices = _plate(model, 0.0, 1.0)
    viewer = _QueuedViewer()
    layer = GeometryLayer(
        model,
        DisplayPolicy(mode=DisplayMode.STRUCTURAL, chunk_span=1),
    ).attach(viewer)

    assert len(layer.handles) == 1
    _key, handle = layer.handles[0]
    assert handle.mesh.triangle_count == 2
    owners = viewer.added[0].options["owners"]
    selected = owners.owners_for(
        "triangle", 0, viewer.added[0].options["owner_resolver"]
    )
    assert selected[0].identity == anygeometry.EntityHandle(model.model_id, "face", face)
    assert selected[0].kind == "geometry.face"

    layer.close()

    assert handle.removed
    assert not layer.handles
    revision = layer.revision
    model.move_point(1, -0.25, 0.0, 0.0)
    assert layer.revision == revision
    assert not viewer.idle


def test_change_set_replaces_only_affected_chunk() -> None:
    model = anygeometry.GeometryModel()
    _face_a, vertices_a = _plate(model, 0.0, 1.0)
    _face_b, _vertices_b = _plate(model, 2.0, 3.0)
    viewer = _QueuedViewer()
    layer = GeometryLayer(
        model,
        DisplayPolicy(mode=DisplayMode.STRUCTURAL, chunk_span=1),
    ).attach(viewer)
    before = dict(layer.handles)

    model.move_point(vertices_a[0], -0.5, 0.0, 0.0)
    assert len(viewer.idle) == 1
    viewer.flush_idle()
    after = dict(layer.handles)

    assert layer.revision == model.revision
    changed = [key for key in before if after[key] is not before[key]]
    unchanged = [key for key in before if after[key] is before[key]]
    assert len(changed) == 1
    assert len(unchanged) == 1
    assert before[changed[0]].removed
    layer.close()


def test_missing_dependency_during_update_preserves_display_and_revision(monkeypatch):
    import sys
    from any3dview.adapters.anygeometry.tessellation import UnsupportedDisplayGeometry
    model = anygeometry.GeometryModel()
    _face, vertices = _plate(model, 0., 1.)
    viewer = _QueuedViewer()
    layer = GeometryLayer(model, DisplayPolicy(mode=DisplayMode.STRUCTURAL)).attach(viewer)
    original = layer.handles
    revision = layer.revision
    model.move_point(vertices[0], -.1, 0., 0.)
    with monkeypatch.context() as missing:
        missing.setitem(sys.modules, "mapbox_earcut", None)
        with pytest.raises(UnsupportedDisplayGeometry, match=r"ANY3dView\[geometry\]"):
            viewer.flush_idle()
    assert layer.handles == original
    assert not original[0][1].removed
    assert layer.revision == revision
    assert "mapbox-earcut" in layer.diagnostics[-1]
    layer.process_pending()
    assert layer.revision == model.revision
    assert original[0][1].removed
    layer.close()


def test_document_transform_updates_existing_handles_only() -> None:
    model = anygeometry.GeometryModel()
    _plate(model, 0.0, 1.0)
    viewer = _QueuedViewer()
    layer = GeometryLayer(
        model,
        DisplayPolicy(mode=DisplayMode.STRUCTURAL, external_coordinates=True),
    ).attach(viewer)
    before = dict(layer.handles)
    transform = np.eye(4)
    transform[:3, 3] = (10.0, 20.0, 30.0)

    model.set_document_settings(coordinate_transform=transform)
    viewer.flush_idle()

    after = dict(layer.handles)
    assert after == before
    assert all(np.array_equal(handle.transform, transform) for handle in after.values())
    assert all(handle.generations.transform == 2 for handle in after.values())
    layer.close()


def test_revision_gap_forces_controlled_resynchronization() -> None:
    model = anygeometry.GeometryModel()
    _face, vertices = _plate(model, 0.0, 1.0)
    viewer = _QueuedViewer()
    layer = GeometryLayer(
        model,
        DisplayPolicy(mode=DisplayMode.STRUCTURAL),
    ).attach(viewer)
    original = layer.handles[0][1]

    # Simulate a producer that lost one queued model notification.
    model.move_point(vertices[0], -0.1, 0.0, 0.0)
    lost = layer._queue.get_nowait()  # noqa: SLF001 - deliberate gap injection
    assert lost.revision_before == layer.revision
    model.move_point(vertices[1], 1.1, 0.0, 0.0)
    viewer.flush_idle()

    assert layer.revision == model.revision
    assert layer.handles[0][1] is not original
    assert original.removed
    layer.close()


def test_threaded_policy_uses_bounded_poll_and_cancels_it() -> None:
    model = anygeometry.GeometryModel()
    _plate(model, 0.0, 1.0)
    viewer = _QueuedViewer()
    layer = GeometryLayer(
        model,
        DisplayPolicy(
            mode=DisplayMode.STRUCTURAL,
            threaded_updates=True,
        ),
    ).attach(viewer)

    assert len(viewer.timers) == 1
    timer = next(iter(viewer.timers))
    layer.close()
    assert timer not in viewer.timers


def test_threaded_adapter_discards_stale_worker_result() -> None:
    model = anygeometry.GeometryModel()
    _face, vertices = _plate(model, 0.0, 1.0)
    viewer = _QueuedViewer()
    layer = GeometryLayer(
        model,
        DisplayPolicy(
            mode=DisplayMode.STRUCTURAL,
            threaded_updates=True,
        ),
    ).attach(viewer)
    key, original = layer.handles[0]

    model.move_point(vertices[0], -0.1, 0.0, 0.0)
    viewer.idle.pop(0)()
    first_serial, first_future = layer._pending_jobs[key]  # noqa: SLF001
    model.move_point(vertices[1], 1.1, 0.0, 0.0)
    process_second = next(
        callback
        for callback in reversed(viewer.idle)
        if getattr(callback, "__self__", None) is layer
    )
    viewer.idle.remove(process_second)
    process_second()
    second_serial, second_future = layer._pending_jobs[key]  # noqa: SLF001

    first_future.result(timeout=2)
    second_future.result(timeout=2)
    layer._complete_chunk(key, first_serial, first_future)  # noqa: SLF001
    assert layer.handles[0][1] is original
    layer._complete_chunk(key, second_serial, second_future)  # noqa: SLF001
    assert layer.handles[0][1] is not original
    assert original.removed
    layer.close()


def test_topology_debug_policy_emits_faces_edges_and_vertices() -> None:
    model = anygeometry.GeometryModel()
    _plate(model, 0.0, 1.0)
    viewer = _QueuedViewer()
    layer = GeometryLayer(
        model,
        DisplayPolicy(mode=DisplayMode.TOPOLOGY_DEBUG, chunk_span=16),
    ).attach(viewer)

    by_kind = {key[0]: handle.mesh for key, handle in layer.handles}
    assert by_kind["face"].triangle_count == 2
    assert len(by_kind["edge"].lines) == 4
    assert len(by_kind["vertex"].point_indices) == 4
    layer.close()


def test_unchanged_entity_tessellation_is_reused_within_replaced_chunk(monkeypatch) -> None:
    layer_module = importlib.import_module(
        "any3dview.adapters.anygeometry.layer"
    )
    original = layer_module.tessellate_face
    calls: list[int] = []

    def counted(model, face_id, policy, lod):
        calls.append(face_id)
        return original(model, face_id, policy, lod)

    monkeypatch.setattr(layer_module, "tessellate_face", counted)
    model = anygeometry.GeometryModel()
    _face_a, vertices_a = _plate(model, 0.0, 1.0)
    face_b, _vertices_b = _plate(model, 2.0, 3.0)
    viewer = _QueuedViewer()
    layer = GeometryLayer(
        model,
        DisplayPolicy(mode=DisplayMode.STRUCTURAL, chunk_span=16),
    ).attach(viewer)
    assert calls.count(face_b) == 1

    model.move_point(vertices_a[0], -0.5, 0.0, 0.0)
    viewer.flush_idle()

    assert calls.count(face_b) == 1
    layer.close()


def test_selection_resolution_follows_replacement_and_rejects_terminal_handles() -> None:
    model = anygeometry.GeometryModel()
    first, second, deleted = model.add_points(
        ((0.0, 0.0, 0.0), (2.0, 0.0, 0.0), (9.0, 9.0, 9.0))
    )
    edge = model.add_line(first, second)
    active = anygeometry.EntityHandle(model.model_id, "vertex", first)
    old_edge = anygeometry.EntityHandle(model.model_id, "edge", edge)
    deleted_handle = anygeometry.EntityHandle(model.model_id, "vertex", deleted)
    wrong = anygeometry.EntityHandle(
        anygeometry.GeometryModel().model_id, "vertex", first
    )
    layer = GeometryLayer(model, DisplayPolicy(mode=DisplayMode.TOPOLOGY_DEBUG))

    model.begin_replacement_log()
    _point, replacements = model.split_edge(edge, 0.5)
    model.remove_vertex(deleted)
    resolved = layer.resolve_selection((active, old_edge, deleted_handle, wrong))

    assert active in resolved
    assert {
        handle for handle in resolved if handle.kind == "edge"
    } == {
        anygeometry.EntityHandle(model.model_id, "edge", identifier)
        for identifier in replacements
    }
    assert deleted_handle not in resolved
    assert wrong not in resolved
    layer.close()


def test_relationship_policy_emits_attachment_line_and_marker() -> None:
    model = anygeometry.GeometryModel()
    first, second, source = model.add_points(
        ((0.0, 0.0, 0.0), (2.0, 0.0, 0.0), (1.0, 0.25, 0.0))
    )
    edge = model.add_line(first, second)
    attachment = model.add_attachment(
        None,
        anygeometry.AttachmentKind.VERTEX_ON_EDGE,
        anygeometry.AttachmentTargetKind.EDGE,
        edge,
        anygeometry.ParameterRange.point(0.0),
        (anygeometry.ParameterRange.point(0.5),),
        source_kind="vertex",
        source_id=source,
    )
    viewer = _QueuedViewer()
    layer = GeometryLayer(
        model,
        DisplayPolicy(mode=DisplayMode.RELATIONSHIPS, chunk_span=16),
    ).attach(viewer)

    attachment_mesh = dict(layer.handles)[("attachment", 0)].mesh
    assert len(attachment_mesh.lines) == 1
    assert len(attachment_mesh.point_indices) == 1
    owners = next(
        item.options["owners"]
        for item in viewer.added
        if item.handle is dict(layer.handles)[("attachment", 0)]
    )
    assert owners.owners_for("point", 0)[0].id == attachment
    layer.close()
