"""Qt drag-selection projection: batched blocks equal the scalar loop. Headless, no GPU."""
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("PySide6")
from any3dview import MeshArrays, qt
from any3dview.core import Point3D
from any3dview.retained_viewer import RetainedViewer
from any3dview.selection import SelectionDepth, SelectionFilter

SIZE = (160, 120)


class _Viewer(RetainedViewer):
    """Headless stand-in; the flag is the one QtViewer sets at class level."""


def _scene(*, cull=True, section=False, overlay=False, occlude=True, active=True):
    rng = np.random.default_rng(7)
    side = 12
    quads = side * side
    grid = np.array([(x, y) for y in range(side) for x in range(side)], dtype=float)
    base = np.array([(0, 0), (1, 0), (1, 1), (0, 1)], dtype=float) * 0.9
    corners = (grid[:, None, :] + base[None]).reshape((-1, 2))
    # Depth jitter spreads vertices across the near and far planes.
    positions = np.column_stack((corners, rng.uniform(-3.0, 3.0, len(corners))))
    first = np.arange(quads, dtype=np.uint32) * 4
    triangles = np.empty((quads * 2, 3), dtype=np.uint32)
    triangles[0::2] = first[:, None] + (0, 1, 2)
    triangles[1::2] = first[:, None] + (0, 2, 3)
    flipped = np.arange(quads) % 3 == 0
    triangles[0::2][flipped] = triangles[0::2][flipped][:, ::-1]
    triangles[1::2][flipped] = triangles[1::2][flipped][:, ::-1]
    lines = np.empty((quads * 4, 2), dtype=np.uint32)
    for edge in range(4):
        lines[edge::4] = np.column_stack((first + edge, first + (edge + 1) % 4))
    options = {}
    if active:
        options = dict(
            triangle_to_element=np.repeat(np.arange(quads, dtype=np.uint32), 2),
            line_to_element=np.repeat(np.arange(quads, dtype=np.uint32), 4),
            active_elements=np.arange(quads) % 7 != 0,
        )
    viewer = _Viewer()
    viewer.initialize_state(width=SIZE[0], height=SIZE[1])
    viewer._renderer = qt._SoftwareResources()
    viewer._host = SimpleNamespace(
        make_current=lambda: None,
        framebuffer_size=lambda: SIZE,
        request_redraw=lambda: None,
    )
    handles = []
    for number, (shift, flags) in enumerate((
        (0.0, {}),  # bound edges
        (0.05, {"mesh_lines": True}),  # unbound outlines
        (0.1, {"pickable": False}),  # unbound but tagged lines the HUD draws
    )):
        mesh = MeshArrays(
            positions + (0.0, 0.0, shift), triangles, lines=lines,
            point_indices=np.arange(0, len(positions), 5, dtype=np.uint32), **options,
        )
        handle = viewer.add_mesh_arrays(mesh, tags=f"part{number}", color="#123456")
        appearance = viewer._entries[id(handle)]["appearance"]
        appearance.update(flags, cull_backface=cull, line_overlay=overlay)
        handles.append(handle)
    viewer._occlude_lines = occlude
    viewer.camera.orbit(0.4, 0.3)
    right, up, forward = viewer.camera.basis()
    origin = np.asarray(viewer.camera.position.to_tuple())
    depth = (positions - origin) @ np.asarray(forward.to_tuple())
    # Near and far planes cut through the mesh: partly clipped polygons exist.
    viewer.camera.near = float(np.quantile(depth, 0.15))
    viewer.camera.far = float(np.quantile(depth, 0.85))
    if section:
        viewer.set_section_plane((1, 0, 0), 0.5)
    return viewer


def _outline_items(viewer):
    return {
        entry["item"] for entry in viewer._entries.values()
        if entry["appearance"].get("mesh_lines")
    }


def _unpickable_item(viewer):
    return next(
        entry["item"] for entry in viewer._entries.values()
        if not entry["appearance"].get("pickable", True)
    )


def _project(viewer, batched):
    viewer._batched_projection = batched
    viewer._selection_index = viewer._selection_index_key = None
    calls = []
    viewer._selection_binding = lambda handle, entry, kind, primitive, **keys: (
        calls.append((id(handle), kind, primitive, keys.get("chunk_id")))
        or RetainedViewer._selection_binding(viewer, handle, entry, kind, primitive, **keys)
    )
    try:
        return list(viewer._projected_selection_index().primitives), calls
    finally:
        del viewer._selection_binding


def test_flags_select_only_qt_hosts():
    assert RetainedViewer._batched_projection is False
    assert qt.QtViewer._batched_projection is True
    from any3dview.webgpu.picking import _Projection
    assert _Projection._batched_projection is False


@pytest.mark.parametrize("cull", [True, False])
@pytest.mark.parametrize("overlay,occlude", [(False, True), (True, True), (False, False)])
@pytest.mark.parametrize("active", [True, False])
def test_batched_projection_equals_scalar_oracle(cull, overlay, occlude, active):
    viewer = _scene(cull=cull, overlay=overlay, occlude=occlude, active=active)
    oracle, oracle_calls = _project(viewer, False)
    fast, fast_calls = _project(viewer, True)
    kinds = {primitive.shape for primitive in oracle}
    assert kinds == {"polygon", "segment", "point"}
    # Partial clipping happened and backface culling removed something.
    assert any(len(p.points) == 4 for p in oracle if p.shape == "polygon")
    assert any(p.binding is None and p.shape == "segment" for p in oracle)
    assert any(p.binding is not None and p.shape == "segment" for p in oracle)
    outlines = _outline_items(viewer)
    assert outlines and _unpickable_item(viewer) not in outlines
    # Only mesh outlines (never bound, never drawn by the HUD) are omitted;
    # every other primitive is identical including its ordinal, screen
    # points, depths, owners and item.
    expected = [p for p in oracle if not (p.shape == "segment" and p.item in outlines)]
    assert fast == expected
    assert [p.index for p in fast] == [p.index for p in expected]
    assert len(fast) < len(oracle)
    # Bindings are requested for the same primitives in the same order.
    assert fast_calls == oracle_calls
    # Tagged unpickable lines are not mesh outlines: the HUD draws them for
    # their entry tags, so they survive unchanged (no binding, same item).
    hud_lines = [p for p in fast if p.shape == "segment" and p.item == _unpickable_item(viewer)]
    assert hud_lines and all(p.binding is None for p in hud_lines)
    assert hud_lines == [
        p for p in oracle if p.shape == "segment" and p.item == _unpickable_item(viewer)
    ]
    assert not any(p.item in outlines for p in fast if p.shape == "segment")


def test_dropped_segments_still_consume_ordinals():
    viewer = _scene()
    oracle, _ = _project(viewer, False)
    fast, _ = _project(viewer, True)
    assert [p.index for p in oracle] == list(range(len(oracle)))
    indices = [p.index for p in fast]
    assert indices == sorted(indices) and len(set(indices)) == len(indices)
    assert indices != list(range(len(fast)))
    # Later picks (every primitive after the first dropped outline) keep
    # the ordinal they have in the full scalar index.
    by_index = {p.index: p for p in oracle}
    assert all(by_index[p.index] == p for p in fast)
    assert any(p.shape == "point" and p.index > min(
        q.index for q in oracle if q.item in _outline_items(viewer) and q.shape == "segment"
    ) for p in fast)


@pytest.mark.parametrize("cull", [True, False])
def test_ordered_rectangle_lasso_and_point_results_match(cull):
    viewer = _scene(cull=cull)
    everything = SelectionFilter()
    rectangles = ((10, 10, 90, 80), (0, 0, 160, 120), (60, 30, 140, 110), (70, 40, 75, 45))
    lassos = (((10, 10), (150, 20), (120, 110), (20, 100)), ((40, 30), (110, 35), (80, 95)))
    points = ((40.0, 40.0), (80.0, 60.0), (120.0, 90.0))

    def run(batched):
        viewer._batched_projection = batched
        viewer._selection_index = viewer._selection_index_key = None
        results = []
        for depth in (SelectionDepth.VISIBLE, SelectionDepth.THROUGH):
            for crossing in (True, False):
                for rect in rectangles:
                    results.append(viewer.query_rectangle(
                        rect, crossing=crossing, depth=depth, selection_filter=everything))
            for shape in lassos:
                results.append(viewer.query_lasso(shape, depth=depth, selection_filter=everything))
        index = viewer._projected_selection_index()
        for x, y in points:
            results.append(index.point_hits(x, y, everything, radius=4.0))
        return results

    scalar, batched = run(False), run(True)
    assert any(scalar)
    # Hits compare by owner, primitive ordinal, depth, visibility and item,
    # and arrive in the same order.
    assert batched == scalar


def _section_route(viewer, batched):
    routes = []
    original = viewer._projected_rows

    def spy(kind, table, mesh, world, frame, plane, regular, cull, **options):
        routes.append(regular)
        return original(kind, table, mesh, world, frame, plane, regular, cull, **options)

    viewer._projected_rows = spy
    try:
        _project(viewer, batched)
    finally:
        del viewer._projected_rows
    return routes


def test_enabled_section_uses_row_path():
    viewer = _scene(section=True)
    routes = _section_route(viewer, True)
    assert routes and not any(routes)
    sectioned, _ = _project(viewer, True)
    oracle, _ = _project(viewer, False)
    assert sectioned == oracle


def test_viewer_without_flag_never_batches():
    viewer = _scene()
    routes = _section_route(viewer, False)
    assert routes and not any(routes)
    assert _project(viewer, False)[0]
    assert all(_section_route(viewer, True))


def test_inactive_rows_are_dropped_before_transforms():
    class Exploding:
        def __getitem__(self, index):
            raise AssertionError("an inactive row was transformed")

    viewer = _scene()
    frame = (np.zeros(3), np.eye(3), 100.0, 0.1, 50.0, SIZE[0], SIZE[1])
    for kind, columns in (("triangle", 3), ("line", 2)):
        table = np.zeros((20000, columns), dtype=np.uint32)
        mesh = SimpleNamespace(
            triangle_to_element=None, line_to_element=np.arange(20000),
            active_elements=np.zeros(20000, dtype=bool),
        )
        for regular in (True, False):
            assert list(viewer._projected_rows(
                kind, table, mesh, Exploding(), frame, None, regular, True)) == []


def test_projected_rows_share_clip_between_routes():
    viewer = _scene()
    entry = next(iter(viewer._entries.values()))
    mesh = entry["handle"].mesh
    world = mesh.positions
    right, up, forward = viewer.camera.basis()
    basis = np.asarray((right.to_tuple(), up.to_tuple(), forward.to_tuple()))
    frame = (
        np.asarray(viewer.camera.position.to_tuple()), basis.T,
        0.5 * SIZE[1] / np.tan(viewer.camera.fov * 0.5),
        float(viewer.camera.near), float(viewer.camera.far), SIZE[0], SIZE[1],
    )
    for kind, table in (("triangle", mesh.triangles), ("line", mesh.lines)):
        for cull in ((True, False) if kind == "triangle" else (False,)):
            rows = list(viewer._projected_rows(kind, table, mesh, world, frame, None, False, cull))
            blocks = list(viewer._projected_rows(kind, table, mesh, world, frame, None, True, cull))
            assert rows and blocks == rows


_MODEL = "12345678-1234-5678-1234-567812345678"


def _owned_scene(prefix="e"):
    """Bound part0 whose two triangles per quad share one owner tuple."""
    from any3dview.ownership import ModelOwner, PackedOwnerTable
    from any3dview.selection import PickOwner

    viewer = _scene(cull=False, active=False)
    entry = next(iter(viewer._entries.values()))  # part0, the bound one
    quads = len(entry["handle"].mesh.triangles) // 2
    rows = []
    for quad in range(quads):
        owners = (
            ModelOwner(_MODEL, "element", quad + 1, 2),
            PickOwner(f"{prefix}{quad}", "set", 1),
        )
        rows.extend((owners, owners))
    entry["owners"] = PackedOwnerTable.from_owners(triangles=rows)
    return viewer, entry


def _owner_view(primitives):
    return [
        None if p.binding is None else [
            (o.key, o.kind, o.priority, o.identity) for o in p.binding.owners
        ]
        for p in primitives
    ]


def _count_owner_calls(monkeypatch):
    from any3dview.ownership import PackedOwnerTable

    counter = {"owner": 0, "owners_for": 0}
    owner, owners_for = PackedOwnerTable.owner, PackedOwnerTable.owners_for

    def counted_owner(self, *args, **keys):
        counter["owner"] += 1
        return owner(self, *args, **keys)

    def counted_owners_for(self, *args, **keys):
        counter["owners_for"] += 1
        return owners_for(self, *args, **keys)

    monkeypatch.setattr(PackedOwnerTable, "owner", counted_owner)
    monkeypatch.setattr(PackedOwnerTable, "owners_for", counted_owners_for)
    return counter


def _plain_project(viewer, batched):
    viewer._batched_projection = batched
    viewer._selection_index = viewer._selection_index_key = None
    return list(viewer._projected_selection_index().primitives)


def test_repeated_packed_rows_share_bindings_with_identical_results(monkeypatch):
    viewer, _ = _owned_scene()
    counter = _count_owner_calls(monkeypatch)
    oracle = _plain_project(viewer, False)
    slow = dict(counter)
    counter.update(owner=0, owners_for=0)
    fast = _plain_project(viewer, True)
    bound = [p for p in fast if p.shape == "polygon" and p.binding is not None]
    assert bound
    assert fast == [p for p in oracle if not (p.shape == "segment" and p.item in _outline_items(viewer))]
    assert _owner_view(fast) == _owner_view(
        [p for p in oracle if not (p.shape == "segment" and p.item in _outline_items(viewer))]
    )
    assert counter["owners_for"] < slow["owners_for"]
    assert counter["owner"] < slow["owner"]
    # Adjacent identical rows reuse the very same immutable binding.
    assert any(a.binding is b.binding for a, b in zip(bound, bound[1:]))
    # Owner order and priority are those of the packed row.
    assert [o.kind for o in bound[0].binding.owners] == ["geometry.element", "set"]
    assert [o.priority for o in bound[0].binding.owners] == [2, 1]


def test_resolver_and_overridden_binding_are_never_shortcut(monkeypatch):
    from any3dview.selection import PickBinding, PickOwner

    viewer, entry = _owned_scene()
    seen = []
    entry["owner_resolver"] = lambda document, kind, ident: (
        seen.append(ident) or f"model-{ident}"
    )
    oracle = _plain_project(viewer, False)
    oracle_seen, seen[:] = list(seen), []
    fast = _plain_project(viewer, True)
    assert seen == oracle_seen and len(seen) > 0
    assert _owner_view(fast) == _owner_view(
        [p for p in oracle if not (p.shape == "segment" and p.item in _outline_items(viewer))]
    )

    calls = []

    class Custom(_Viewer):
        def _selection_binding(self, handle, entry, kind, primitive, **keys):
            calls.append((kind, id(handle), primitive))
            # Row-dependent identity: sharing equal packed rows would show.
            return PickBinding((PickOwner(f"{id(handle)}:{kind}:{primitive}", "custom"),))

    viewer.__class__ = Custom
    del entry["owner_resolver"]
    oracle = _plain_project(viewer, False)
    oracle_calls, calls[:] = list(calls), []
    fast = _plain_project(viewer, True)
    assert calls == oracle_calls
    # The override is consulted for every surviving pickable triangle
    # (the unpickable part has no binding and no call), repeated rows included.
    bound = [p for p in fast if p.shape == "polygon" and p.binding is not None]
    assert bound and len([c for c in calls if c[0] == "triangle"]) == len(bound)
    assert len({p.binding.owners[0].key for p in bound}) == len(bound)
    assert _owner_view(fast) == _owner_view(
        [p for p in oracle if not (p.shape == "segment" and p.item in _outline_items(viewer))]
    )


def _mangled(viewer, **changes):
    from dataclasses import replace

    entry = next(iter(viewer._entries.values()))
    entry["owners"] = replace(entry["owners"], **changes)


@pytest.mark.parametrize("damage", ["negative_owner", "short_offsets", "bad_offsets", "empty", "signed"])
def test_malformed_packed_rows_match_scalar_fallback(damage):
    viewer, entry = _owned_scene()
    entry["tags"] = ()  # Exercise the row-specific, untagged mesh fallback.
    table = entry["owners"]
    indices, offsets = table.triangle_indices.copy(), table.triangle_offsets.copy()
    changes = {}
    if damage == "negative_owner":
        indices[::3] = table.owner_count + 5  # unreadable owner on some rows
        changes = dict(triangle_indices=indices)
    elif damage == "short_offsets":
        changes = dict(triangle_offsets=offsets[: len(offsets) // 2])
    elif damage == "bad_offsets":
        offsets[0] = offsets[1] + 1  # start > stop, without duplicating adjacent keys
        offsets[-1] = len(indices) + 50  # truncated indices
        changes = dict(triangle_offsets=offsets)
    elif damage == "empty":
        changes = dict(triangle_offsets=np.zeros(1, dtype=np.uint32),
                       triangle_indices=np.empty(0, dtype=np.uint32))
    else:
        changes = dict(triangle_indices=indices.astype(np.int64) - 1)  # -1 owners
    _mangled(viewer, **changes)
    oracle = _plain_project(viewer, False)
    fast = _plain_project(viewer, True)
    expected = [p for p in oracle if not (p.shape == "segment" and p.item in _outline_items(viewer))]
    assert fast == expected and _owner_view(fast) == _owner_view(expected)
    # Fallback bindings carry the row number and are never shared between rows.
    polygons = [p for p in fast if p.shape == "polygon" and p.binding is not None]
    assert polygons
    tagged = [p for p in polygons if p.binding.owners[0].kind == "mesh.triangle"]
    if damage in ("empty", "short_offsets", "negative_owner"):
        assert len(tagged) > 1
    assert len({id(p.binding) for p in tagged}) == len(tagged)


def test_packed_csr_rows_accepts_only_standard_tables():
    viewer, entry = _owned_scene()
    handle = entry["handle"]
    table = entry["owners"]
    assert viewer._packed_csr_rows(handle, entry, "triangle", None)[0] is table
    assert viewer._packed_csr_rows(handle, entry, "point", None) is None
    from dataclasses import replace

    signed = replace(table, triangle_offsets=table.triangle_offsets.astype(np.int64))
    entry["owners"] = signed
    assert viewer._packed_csr_rows(handle, entry, "triangle", None) is None
    # Chunk ownership goes through the handle, and a missing chunk is no table.
    chunk = SimpleNamespace(chunk_ownership=lambda chunk_id: (table, None))
    assert viewer._packed_csr_rows(chunk, entry, "triangle", "c")[0] is table
    chunk = SimpleNamespace(chunk_ownership=lambda chunk_id: (table, lambda *a: 1))
    assert viewer._packed_csr_rows(chunk, entry, "triangle", "c") is None

    def missing(chunk_id):
        raise KeyError(chunk_id)

    assert viewer._packed_csr_rows(SimpleNamespace(chunk_ownership=missing), entry, "triangle", "c") is None


def test_replacing_packed_owners_refreshes_bindings():
    viewer, entry = _owned_scene("old")
    first = _plain_project(viewer, True)
    assert any(p.binding and p.binding.owners[1].key.startswith("old") for p in first)
    from any3dview.ownership import PackedOwnerTable
    from any3dview.selection import PickOwner

    entry["owners"] = PackedOwnerTable.from_owners(
        triangles=[(PickOwner("new", "set"),)] * len(entry["handle"].mesh.triangles)
    )
    second = _plain_project(viewer, True)
    keys = {o.key for p in second if p.binding for o in p.binding.owners if p.shape == "polygon"}
    assert "new" in keys and not any(k.startswith("old") for k in keys)


def test_selection_cache_tracks_camera_roll_and_viewport():
    viewer = _scene()
    first = viewer._selection_key(SIZE)
    viewer.camera.world_up = Point3D(1.0, 0.0, 0.0)
    assert viewer._selection_key(SIZE) != first
    assert viewer._selection_key((SIZE[0] + 1, SIZE[1])) != viewer._selection_key(SIZE)
    viewer._batched_projection = True
    viewer.camera.world_up = Point3D(0.0, 1.0, 0.0)
    before = viewer._projected_selection_index()
    assert viewer._projected_selection_index() is before
    viewer.camera.world_up = Point3D(0.3, 1.0, 0.0)
    assert viewer._projected_selection_index() is not before
