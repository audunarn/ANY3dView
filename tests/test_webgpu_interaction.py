"""Work and image invariants on the real Qt WebGPU presentation path."""
import os

import numpy as np
import pytest


pytestmark = pytest.mark.skipif(os.environ.get("ANY3DVIEW_TEST_WEBGPU") != "1",
                                reason="opt-in hardware WebGPU check")


@pytest.fixture
def scene():
    from PySide6.QtWidgets import QApplication
    from any3dview.arrays import MeshArrays
    from any3dview.qt_webgpu import QtWebGPUViewer

    app = QApplication.instance() or QApplication([])
    viewer = QtWebGPUViewer(width=320, height=240, shading=False)
    try:
        viewer.set_top_view()
        # Adjacent triangles use separate vertices along the common edge.
        points = np.array([[-1., -1., 0.], [1., -1., 0.], [1., 1., 0.],
                           [-1., -1., 0.], [1., 1., 0.], [-1., 1., 0.]])
        handle = viewer.add_mesh_arrays(MeshArrays(points, [[0, 1, 2], [3, 4, 5]]),
                                        color="blue", cull_backface=False, tags="plate")
        viewer.fit_to_scene()
        viewer.show()
        app.processEvents()
        app.processEvents()
        yield viewer, handle, app
    finally:
        viewer.destroy()
        app.processEvents()


def test_hover_indexes_only_the_final_candidates(scene, monkeypatch):
    from any3dview.selection import ProjectedSelectionIndex
    viewer, _, _ = scene
    calls = []
    build = ProjectedSelectionIndex._build

    def count(index):
        calls.append(len(index.primitives))
        return build(index)

    monkeypatch.setattr(ProjectedSelectionIndex, "_build", count)
    width, height = viewer.framebuffer_size()
    assert viewer.query_point(width // 2, height // 2)
    assert calls == [viewer._point_query.projected_primitives]


def test_expose_reuses_raster_but_refreshes_hud_and_invalidates_on_change(scene, monkeypatch):
    viewer, handle, app = scene
    gpu = viewer._webgpu
    surface = viewer.surface
    calls = []
    render_hud = viewer._render_hud

    def draw(size):
        calls.append(size)
        render_hud(size)

    monkeypatch.setattr(viewer, "_render_hud", draw)
    frame = gpu.frame_count
    assert frame > 0
    for _ in range(3):
        surface.update()
        app.processEvents()
    assert len(calls) >= 3
    assert gpu.frame_count == frame
    for change in (lambda: viewer.camera.orbit(0.1, 0.0),
                   lambda: viewer.resize(411, 251),
                   lambda: viewer.set_highlight(["plate"]),
                   lambda: handle.set_visible(False),
                   viewer.redraw):
        frame = gpu.frame_count
        change()
        surface.update()
        app.processEvents()
        assert gpu.frame_count > frame
    # Captures have their own target and must never reuse the widget raster.
    assert viewer.capture_image(200, 150).size == (200, 150)


def test_failed_paint_does_not_publish_a_frame_or_leave_live_painter(scene, monkeypatch):
    viewer, _, app = scene
    errors = []
    viewer.render_error.connect(errors.append)
    frame = viewer._webgpu.frame_count

    def fail(_):
        raise RuntimeError("injected HUD failure")

    with monkeypatch.context() as patch:
        patch.setattr(viewer, "_render_hud", fail)
        viewer.redraw()
        app.processEvents()
    assert errors and "injected HUD failure" in errors[-1]
    assert viewer._hud.painter is None
    viewer.surface.update()
    app.processEvents()
    assert viewer._webgpu.frame_count >= frame + 2


def test_small_selection_does_not_sort_all_positions(scene, monkeypatch):
    viewer, handle, _ = scene
    handle.set_selected_elements([0])
    seen = []
    unique = np.unique

    def track(values, *args, **kwargs):
        if np.ndim(values) == 2 and values.shape[1] == 3:
            seen.append(len(values))
        return unique(values, *args, **kwargs)

    monkeypatch.setattr(np, "unique", track)
    viewer.capture_image()
    assert max(seen, default=0) <= 3


def test_moving_split_vertices_recomputes_selection_boundaries(scene):
    viewer, handle, _ = scene
    handle.set_selected_elements([0, 1])
    viewer.capture_image()
    uploads = viewer._webgpu.index_uploads
    separated = handle.mesh.positions.copy()
    separated[3:, 0] -= 0.5
    handle.update_positions(separated)
    moved = np.asarray(viewer.capture_image())
    assert viewer._webgpu.index_uploads > uploads
    # Force fresh boundary classification for an independent comparison.
    handle.set_selected_elements([])
    viewer.capture_image()
    handle.set_selected_elements([0, 1])
    np.testing.assert_array_equal(moved, np.asarray(viewer.capture_image()))


def test_retained_flat_faces_validate_then_recolour_with_unchanged_ownership(scene):
    viewer, _, _ = scene
    viewer.clear()
    triangle = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    quad = np.array([[1., 1., 0.], [1., 0., 0.], [2., 0., 0.], [2., 1., 0.]])
    kwargs = dict(colors=["red", "red"], bindings=["left", "right"],
                  outline="black", width=1, lit=False)
    with pytest.raises(ValueError):
        viewer.add_recolorable_faces([triangle], **kwargs)
    assert not viewer._entries
    handle = viewer.add_recolorable_faces([triangle, quad], **kwargs)
    viewer.fit_to_scene()
    viewer.set_highlight(["left"])
    before = np.asarray(viewer.capture_image())
    uploads = viewer._webgpu.geometry_uploads, viewer._webgpu.index_uploads
    handle.update_face_colors(["red", "blue", "blue"])
    after = np.asarray(viewer.capture_image())
    assert not np.array_equal(before, after)
    assert uploads == (viewer._webgpu.geometry_uploads, viewer._webgpu.index_uploads)
    viewer.clear()
    viewer.add_faces([triangle, quad], **dict(kwargs, colors=["red", "blue"]))
    viewer.set_highlight(["left"])
    np.testing.assert_array_equal(after, np.asarray(viewer.capture_image()))


def test_prepacked_polygon_bindings_expand_over_fans_and_refuse_wrong_count(scene):
    from any3dview import PackedOwnerTable
    from any3dview.selection import PickBinding
    viewer, _, _ = scene
    viewer.clear()
    triangle = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    quad = np.array([[1., 1., 0.], [1., 0., 0.], [2., 0., 0.], [2., 1., 0.]])
    bindings = [PickBinding.one(name) for name in ("left", "right")]
    owners = PackedOwnerTable.from_owners(triangles=bindings)
    with pytest.raises(ValueError):
        viewer.add_recolorable_faces([triangle], colors=["red"], bindings=owners)
    assert not viewer._entries
    viewer.add_recolorable_faces([triangle, quad], colors=["red", "blue"],
                                 bindings=owners, outline="black")
    viewer.fit_to_scene()
    viewer.set_highlight(["right"])
    selected = np.asarray(viewer.capture_image())
    viewer.clear()
    viewer.add_faces([triangle, quad], colors=["red", "blue"], bindings=bindings, outline="black")
    viewer.set_highlight(["right"])
    np.testing.assert_array_equal(selected, np.asarray(viewer.capture_image()))
    np.testing.assert_array_equal(owners.triangle_offsets, [0, 1, 2])


def test_independent_field_changes_skip_unrelated_cpu_payloads(scene, monkeypatch):
    from any3dview import appearance
    from any3dview.webgpu import renderer
    viewer, old, _ = scene
    mesh = old.mesh
    viewer.clear()
    handle = viewer.add_mesh_arrays(mesh, face_colors=["red", "blue"], cull_backface=False)
    before = np.asarray(viewer.capture_image())
    uploads = viewer._webgpu.geometry_uploads, viewer._webgpu.index_uploads

    def unexpected(*args):
        pytest.fail("unrelated data was repacked")

    with monkeypatch.context() as check:
        check.setattr(renderer, "scalar_payload", unexpected)
        check.setattr(appearance, "palette_data", unexpected)
        handle.update_face_colors(["blue", "red"])
        after = np.asarray(viewer.capture_image())
    assert not np.array_equal(before, after)
    assert uploads == (viewer._webgpu.geometry_uploads, viewer._webgpu.index_uploads)
    handle.update_node_scalars(np.arange(mesh.node_count, dtype=float))
    with monkeypatch.context() as check:
        check.setattr(appearance, "palette_data", unexpected)
        viewer.capture_image()
    assert uploads == (viewer._webgpu.geometry_uploads, viewer._webgpu.index_uploads)


def test_partial_field_write_failure_cannot_leave_an_apparently_clean_cache(scene, monkeypatch):
    viewer, handle, _ = scene
    handle.update_node_scalars([0., 1., 2., 3., 4., 5.])
    before = np.asarray(viewer.capture_image())
    original = handle.mesh
    handle.update_node_scalars([5., 4., 3., 2., 1., 0.])
    handle.set_active_elements([False, True])
    queue = viewer._webgpu.device.queue
    write = type(queue).write_buffer
    writes = []

    def fail_second(instance, *args, **kwargs):
        writes.append(1)
        if len(writes) == 2:
            raise RuntimeError("injected field write failure")
        return write(instance, *args, **kwargs)

    with monkeypatch.context() as check:
        check.setattr(type(queue), "write_buffer", fail_second)
        with pytest.raises(RuntimeError, match="injected field write failure"):
            viewer.capture_image()
    assert id(handle) not in viewer._webgpu.fields
    assert id(handle) not in viewer._webgpu.cache
    handle.update_node_scalars(original.node_scalars)
    handle.set_active_elements(None)
    np.testing.assert_array_equal(np.asarray(viewer.capture_image()), before)
