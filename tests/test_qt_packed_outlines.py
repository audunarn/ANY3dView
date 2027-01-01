"""Packed-outline fast path of the Qt software preparation; host test is opt-in."""
import os
from types import SimpleNamespace

import numpy as np
import pytest

if os.environ.get("ANY3DVIEW_RUN_QT_TESTS") != "1":
    pytest.skip("set ANY3DVIEW_RUN_QT_TESTS=1", allow_module_level=True)
pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication
from any3dview import create_viewer, MeshArrays
import any3dview.qt as qt_module
from any3dview.qt import QtViewerHostAdapter, _packed_outline_loops
from any3dview.retained_viewer import _surface_outline_loops


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def _quad_fans(count):
    triangles = []
    for i in range(count):
        b = 4 * i
        triangles += [(b, b + 1, b + 2), (b, b + 2, b + 3)]
    return np.array(triangles, dtype=np.uint32)


def _mesh(triangles, groups=None):
    vertices = int(np.max(triangles)) + 1
    return MeshArrays(np.zeros((vertices, 3)), np.asarray(triangles, dtype=np.uint32),
                      triangle_to_element=groups)


def _generic(mesh, admitted, groups=None, ids=None):
    return tuple(_surface_outline_loops(mesh, admitted, groups, ids))


def test_quad_fans_match_generic_and_keep_order():
    triangles = _quad_fans(7)
    mesh = _mesh(triangles)
    groups = np.repeat(np.arange(7, dtype=np.uint32), 2)
    admitted = list(range(len(triangles)))
    fast = _packed_outline_loops(mesh, admitted, groups)
    assert fast == _generic(mesh, admitted, groups)
    assert fast[0] == (0, 1, 2, 3) and fast[-1] == (24, 25, 26, 27)
    # Non-sorted group labels are only labels; element mapping works as well.
    labels = np.repeat(np.array([9, 3, 5, 0, 8, 1, 2], dtype=np.uint32), 2)
    mapped = _mesh(triangles, labels)
    assert _packed_outline_loops(mapped, admitted) == _generic(mapped, admitted)


def test_quad_fans_admitted_subset_matches_generic():
    triangles = _quad_fans(5)
    mesh = _mesh(triangles)
    groups = np.repeat(np.arange(5, dtype=np.uint32), 2)
    admitted = [0, 1, 4, 5, 8, 9]
    assert _packed_outline_loops(mesh, admitted, groups) == _generic(mesh, admitted, groups)


def test_ordinary_triangles_match_generic():
    triangles = np.array([(5, 3, 4), (9, 7, 8), (0, 2, 1), (3, 2, 9)], dtype=np.uint32)
    mesh = _mesh(triangles)
    admitted = [0, 1, 2, 3]
    assert _packed_outline_loops(mesh, admitted) == _generic(mesh, admitted)
    shared = np.array([0, 1, 2, 3], dtype=np.uint32)
    assert _packed_outline_loops(mesh, admitted, shared) == _generic(mesh, admitted, shared)


@pytest.mark.parametrize("case", [
    "empty", "shared_group_across_quads", "split_pair_group", "hidden_half_quad",
    "vertex_ids", "rotated_fan", "reversed_fan", "repeated_vertex", "mixed_tri_quad",
    "short_mapping", "float_mapping", "out_of_range", "negative_index", "triangle_shared_group",
    "no_mapping_quad",
])
def test_refusals_leave_generic_authoritative(case):
    triangles = _quad_fans(3)
    groups = np.repeat(np.arange(3, dtype=np.uint32), 2)
    admitted = list(range(6))
    ids = None
    if case == "empty":
        admitted = []
    elif case == "shared_group_across_quads":
        groups = np.zeros(6, dtype=np.uint32)
    elif case == "split_pair_group":
        groups = np.arange(6, dtype=np.uint32)
    elif case == "hidden_half_quad":
        admitted = [0, 2, 3, 4, 5]
    elif case == "vertex_ids":
        ids = np.arange(12, dtype=np.uint32)
    elif case == "rotated_fan":
        triangles = triangles.copy(); triangles[1] = (1, 2, 3)
    elif case == "reversed_fan":
        triangles = triangles[:, ::-1].copy()
    elif case == "repeated_vertex":
        triangles = triangles.copy(); triangles[0] = (0, 1, 1)
    elif case == "mixed_tri_quad":
        triangles = np.array([(0, 1, 2), (0, 2, 3), (4, 5, 6)], dtype=np.uint32)
        groups = np.array([0, 0, 1], dtype=np.uint32); admitted = [0, 1, 2]
    elif case == "short_mapping":
        groups = groups[:-1]
    elif case == "float_mapping":
        groups = groups.astype(float)
    elif case == "out_of_range":
        admitted = [0, 1, 6]
    elif case == "negative_index":
        admitted = [-1, 0]
    elif case == "triangle_shared_group":
        triangles = np.array([(0, 1, 2), (3, 4, 5)], dtype=np.uint32)
        groups = np.zeros(2, dtype=np.uint32); admitted = [0, 1]
    elif case == "no_mapping_quad":
        groups = None
    mesh = _mesh(triangles)
    result = _packed_outline_loops(mesh, admitted, groups, ids)
    if case in ("no_mapping_quad", "split_pair_group"):
        # Every triangle is its own element; only the triangle rule applies
        # (not the quad rule) and it still equals the generic result.
        assert result == _generic(mesh, admitted, groups, ids)
        assert result[0] == (0, 1, 2) and result[1] == (0, 2, 3)
    else:
        assert result is None


def test_canonical_paired_quad_in_one_group_matches_generic():
    # A canonical quad fan pair sharing one group: the shared diagonal is an
    # interior edge, so the loop is the quad boundary.
    triangles = np.array([(0, 1, 2), (0, 2, 3)], dtype=np.uint32)
    mesh = _mesh(triangles)
    groups = np.zeros(2, dtype=np.uint32)
    fast = _packed_outline_loops(mesh, [0, 1], groups)
    assert fast == ((0, 1, 2, 3),)
    assert fast == _generic(mesh, [0, 1], groups)


def test_nonmanifold_edge_in_one_group_not_claimed():
    # Three triangles on edge (0, 1) in a single group: genuinely nonmanifold.
    triangles = np.array([(0, 1, 2), (1, 0, 3), (0, 1, 4)], dtype=np.uint32)
    mesh = _mesh(triangles)
    groups = np.zeros(3, dtype=np.uint32)
    assert _packed_outline_loops(mesh, [0, 1, 2], groups) is None


def test_nonmanifold_edge_in_separate_groups_matches_generic():
    triangles = np.array([(0, 1, 2), (1, 0, 3), (0, 1, 4)], dtype=np.uint32)
    mesh = _mesh(triangles)
    groups = np.arange(3, dtype=np.uint32)
    assert _packed_outline_loops(mesh, [0, 1, 2], groups) == _generic(mesh, [0, 1, 2], groups)


def test_cap_bound_is_inclusive(monkeypatch):
    triangles = _quad_fans(3)
    mesh = _mesh(triangles)
    groups = np.repeat(np.arange(3, dtype=np.uint32), 2)
    assert qt_module._PACKED_OUTLINE_MAX_TRIANGLES == 131_072
    monkeypatch.setattr(qt_module, "_PACKED_OUTLINE_MAX_TRIANGLES", 4)
    assert (_packed_outline_loops(mesh, [0, 1, 2, 3], groups)
            == _generic(mesh, [0, 1, 2, 3], groups))
    assert _packed_outline_loops(mesh, [0, 1, 2, 3], groups) is not None
    assert _packed_outline_loops(mesh, [0, 1, 2, 3, 4], groups) is None
    assert _packed_outline_loops(mesh, list(range(6)), groups) is None
    # The bound is checked before any conversion, even for invalid slots.
    assert _packed_outline_loops(mesh, [10 ** 30] * 5, groups) is None


def test_huge_python_int_slot_is_refused_without_error():
    mesh = _mesh(_quad_fans(1))
    assert _packed_outline_loops(mesh, [0, 10 ** 30]) is None
    assert _packed_outline_loops(mesh, [-(10 ** 30), 0]) is None


class _Table(np.ndarray):
    pass


def _fake(triangles, mapping=None):
    return SimpleNamespace(triangles=triangles, triangle_to_element=mapping)


@pytest.mark.parametrize("case", [
    "subclass_table", "int64_table", "int32_table", "list_table", "two_column_table",
    "subclass_mapping", "list_mapping", "bool_mapping", "two_dim_mapping",
    "ndarray_admitted", "tuple_admitted", "numpy_int_slots", "bool_slots", "float_slots",
    "custom_accessor",
])
def test_custom_and_noncanonical_inputs_are_refused(case):
    table = _quad_fans(2)
    mapping = np.repeat(np.arange(2, dtype=np.uint32), 2)
    admitted = [0, 1, 2, 3]
    if case == "subclass_table":
        table = table.view(_Table)
    elif case == "int64_table":
        table = table.astype(np.int64)
    elif case == "int32_table":
        table = table.astype(np.int32)
    elif case == "list_table":
        table = table.tolist()
    elif case == "two_column_table":
        table = table[:, :2].copy()
    elif case == "subclass_mapping":
        mapping = mapping.view(_Table)
    elif case == "list_mapping":
        mapping = mapping.tolist()
    elif case == "bool_mapping":
        mapping = np.ones(4, dtype=bool)
    elif case == "two_dim_mapping":
        mapping = mapping.reshape(2, 2)
    elif case == "ndarray_admitted":
        admitted = np.array(admitted)
    elif case == "tuple_admitted":
        admitted = tuple(admitted)
    elif case == "numpy_int_slots":
        admitted = [np.int64(i) for i in admitted]
    elif case == "bool_slots":
        admitted = [False, True, 2, 3]
    elif case == "float_slots":
        admitted = [0.0, 1.0, 2.0, 3.0]
    elif case == "custom_accessor":
        class Table(np.ndarray):
            def __getitem__(self, key):
                raise AssertionError("custom accessor must not be called")
        table = table.view(Table)
    assert _packed_outline_loops(_fake(table, mapping), admitted) is None
    # The same data through the explicit ``groups`` argument is also refused.
    assert _packed_outline_loops(_fake(table), admitted, mapping) is None


def test_plain_canonical_fake_mesh_is_accepted():
    # Control for the refusals above: the plain shapes are admitted.
    table = _quad_fans(2)
    mapping = np.repeat(np.arange(2, dtype=np.uint32), 2)
    assert _packed_outline_loops(_fake(table, mapping), [0, 1, 2, 3]) == ((0, 1, 2, 3), (4, 5, 6, 7))
    wide = mapping.astype(np.int64)
    assert _packed_outline_loops(_fake(table), [0, 1, 2, 3], wide) == ((0, 1, 2, 3), (4, 5, 6, 7))


def _run_host(qapp, monkeypatch, cap=None):
    """Paint a quad grid in the real software host, counting outline calls.

    Both outline functions delegate to the originals; nothing raises inside
    the paint event, and the caller asserts on the returned records.
    """
    packed, generic = [], []

    def spy_packed(mesh, admitted, groups=None, ids=None):
        result = _packed_outline_loops(mesh, admitted, groups, ids)
        packed.append((mesh, list(admitted), groups, ids, result))
        return result

    def spy_generic(*args, **kwargs):
        generic.append(args)
        return _surface_outline_loops(*args, **kwargs)

    monkeypatch.setattr(qt_module, "_packed_outline_loops", spy_packed)
    monkeypatch.setattr(qt_module, "_surface_outline_loops", spy_generic)
    if cap is not None:
        monkeypatch.setattr(qt_module, "_PACKED_OUTLINE_MAX_TRIANGLES", cap)
    viewer = create_viewer(None, "software", host=QtViewerHostAdapter())
    try:
        viewer.resize(320, 240); viewer.show()
        quads = [np.array([(x, y, 0.), (x + 1, y, 0.), (x + 1, y + 1, 0.), (x, y + 1, 0.)])
                 for y in range(4) for x in range(5)]
        viewer.add_faces(quads, colors="#e08040", outline="#000000", width=1, tags="grid")
        viewer.set_top_view(); viewer.fit_to_scene()
        qapp.processEvents()
        image = np.asarray(viewer.capture_image()).copy()
    finally:
        viewer.destroy(); qapp.processEvents()
    return image, packed, generic, len(quads)


def test_qt_host_numeric_faces_avoid_generic_outline_path(qapp, monkeypatch):
    image, packed, generic, quad_count = _run_host(qapp, monkeypatch)
    assert image.size
    assert packed and not generic
    mesh, admitted, groups, ids, result = packed[0]
    assert result is not None and len(result) == quad_count
    assert result == tuple(_surface_outline_loops(mesh, admitted, groups, ids))


def test_qt_host_fallback_to_generic_gives_same_pixels(qapp, monkeypatch):
    fast_image, fast_packed, fast_generic, _ = _run_host(qapp, monkeypatch)
    with monkeypatch.context() as patch:
        slow_image, slow_packed, slow_generic, _ = _run_host(qapp, patch, cap=1)
    assert fast_packed and not fast_generic
    assert slow_packed and all(record[4] is None for record in slow_packed)
    assert slow_generic
    assert fast_image.shape == slow_image.shape
    assert (fast_image == slow_image).all()
