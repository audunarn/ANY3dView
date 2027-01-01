"""Bulk (drag) selection masks match the per-key/brute-force semantics.

All tests are headless: they build packed tables and call the mask builder on
an uninitialised ``RetainedViewer`` without any Qt, console or GPU object.
"""
from uuid import UUID

import numpy as np
import pytest

from any3dview import ApplicationOwner, MeshArrays, ModelOwner, PackedOwnerTable
from any3dview.retained_viewer import RetainedViewer

KINDS = (("triangle", "elements"), ("line", "lines"), ("point", "points"))
MASK_NAMES = [
    f"{state}_{suffix}"
    for state in ("selected", "preselected", "hidden")
    for _, suffix in KINDS
]


def make_mesh(triangles, lines, points, mapping):
    return MeshArrays(
        np.zeros((4, 3)),
        np.tile(np.array([0, 1, 2], dtype=np.uint32), (triangles, 1))
        if triangles else np.empty((0, 3), dtype=np.uint32),
        triangle_to_element=None if mapping is None else np.asarray(mapping, dtype=np.uint32),
        lines=np.tile(np.array([0, 1], dtype=np.uint32), (lines, 1)) if lines else None,
        point_indices=(np.arange(points) % 4).astype(np.uint32) if points else None,
    )


def make_viewer(hidden=None):
    viewer = RetainedViewer.__new__(RetainedViewer)
    hidden = hidden or {}
    viewer._hidden_primitives_for_visibility = lambda mesh, table, resolver, kind: (
        np.asarray(hidden.get(kind, ()), dtype=np.uint32)
    )
    return viewer


def owner_matches(owner, key):
    if isinstance(owner.key, str):
        return owner.key == key
    try:
        return int(key) == owner.key
    except (TypeError, ValueError):
        return False


def oracle(mesh, rows, kind, keys):
    """Brute force: primitive p is selected when any owner matches any key."""
    found = set()
    for primitive, owners in enumerate(rows):
        if not owners or not any(owner_matches(o, k) for o in owners for k in keys):
            continue
        if kind != "triangle":
            found.add(primitive)
        elif mesh.triangle_to_element is None:
            if primitive < mesh.triangle_count:
                found.add(primitive)
        elif primitive < len(mesh.triangle_to_element):
            found.add(int(mesh.triangle_to_element[primitive]))
    return sorted(found)


def per_key_union(mesh, table, keys, kind):
    def fits(key):  # keys beyond uint64 never reach the per-key scan
        try:
            return int(key) < 1 << 64
        except (TypeError, ValueError):
            return True

    parts = [
        RetainedViewer._semantic_primitives_for_key(mesh, table, None, key, kind)
        for key in sorted(keys) if fits(key)
    ]
    parts = [p for p in parts if len(p)]
    return sorted(set(np.concatenate(parts).tolist())) if parts else []


def random_layout(seed):
    rng = np.random.RandomState(seed)
    vocabulary = (
        [ApplicationOwner(f"s{i}", "k") for i in range(30)]
        + [ApplicationOwner(i, "n") for i in range(30)]
        # string/numeric collisions and spelling aliases
        + [ApplicationOwner("7", "collide"), ApplicationOwner(7, "collide"),
           ApplicationOwner("007", "alias"), ApplicationOwner(" 7 ", "alias"),
           ApplicationOwner("+7", "alias"), ApplicationOwner(0, "zero")]
    )
    tables = {}
    for _, suffix in KINDS:
        rows = []
        for _ in range(int(rng.randint(0, 120))):
            shape = rng.randint(0, 5)
            if shape == 0:
                rows.append(None)
            elif shape == 1:
                rows.append(())
            else:  # one or several owners, duplicates allowed
                count = int(rng.randint(1, 4))
                rows.append(tuple(vocabulary[int(i)] for i in rng.randint(0, len(vocabulary), count)))
        tables[suffix] = rows
    triangles = int(rng.randint(0, 100))
    mapping = None if seed % 2 else rng.randint(0, 40, triangles)
    mesh = make_mesh(triangles, int(rng.randint(0, 100)), int(rng.randint(0, 100)), mapping)
    table = PackedOwnerTable.from_owners(
        triangles=tables["elements"], lines=tables["lines"], points=tables["points"]
    )
    return rng, mesh, table, tables


KEY_POOL = (
    [f"s{i}" for i in range(35)] + [str(i) for i in range(35)]
    + ["007", "+7", " 7 ", "7", "0", "00", "4_2", "-1", "absent", "", "1.0",
       "٣", "99999999999999999999"]
)


def expected_masks(mesh, tables, selected, pre, hidden):
    result = {}
    for kind, suffix in KINDS:
        result[f"selected_{suffix}"] = oracle(mesh, tables[suffix], kind, selected)
        result[f"preselected_{suffix}"] = (
            [] if pre is None else oracle(mesh, tables[suffix], kind, [pre])
        )
        result[f"hidden_{suffix}"] = sorted(set(hidden.get(kind, ())))
    return result


@pytest.mark.parametrize("seed", range(8))
def test_bulk_masks_match_oracle_with_preselection_hidden_and_cache_reuse(seed):
    rng, mesh, table, tables = random_layout(seed)
    hidden = {"triangle": [0, 2], "line": [1], "point": []}
    viewer = make_viewer(hidden)
    cache = {}
    previous = set()
    for step in range(3):
        size = int(rng.randint(9, 45)) if step else 10
        selected = set(previous)
        selected.update(KEY_POOL[int(i)] for i in rng.randint(0, len(KEY_POOL), size))
        pre = "s3" if "s3" not in selected else None
        got = viewer._semantic_masks_for_mesh(mesh, table, None, cache, set(), selected, pre)
        want = expected_masks(mesh, tables, selected, pre, hidden)
        for name in MASK_NAMES:
            assert got[name].dtype == np.uint32
            assert got[name].tolist() == want[name], (seed, step, name)
        for kind, suffix in KINDS:
            assert got[f"selected_{suffix}"].tolist() == per_key_union(
                mesh, table, selected, kind
            ), (seed, step, kind)
        previous = selected


def test_bulk_uses_no_per_key_scan_and_no_per_key_cache(monkeypatch):
    """Call counts of the heavy numpy/table operations do not grow with keys."""
    owners = [(ApplicationOwner(f"e{i}", "e"),) for i in range(3000)]
    owners += [(ApplicationOwner(i, "n"),) for i in range(3000)]
    table = PackedOwnerTable.from_owners(triangles=owners, lines=owners, points=owners)
    mesh = make_mesh(6000, 6000, 6000, None)
    viewer = make_viewer()
    per_key, repeats, isins, reconstructions = [], [], [], []
    monkeypatch.setattr(
        viewer, "_semantic_primitives_for_key",
        lambda *args: per_key.append(args[3]) or pytest.fail("per-key scan used"),
    )
    real_repeat, real_isin, real_owner = np.repeat, np.isin, PackedOwnerTable.owner
    monkeypatch.setattr(np, "repeat", lambda *a, **k: repeats.append(1) or real_repeat(*a, **k))
    monkeypatch.setattr(np, "isin", lambda *a, **k: isins.append(1) or real_isin(*a, **k))
    monkeypatch.setattr(
        PackedOwnerTable, "owner",
        lambda self, *a, **k: reconstructions.append(1) or real_owner(self, *a, **k),
    )
    observed = []
    for count in (20, 2500):
        keys = {f"e{i}" for i in range(count)} | {str(i) for i in range(count)} | {"missing"}
        cache = {}
        repeats.clear(); isins.clear()
        result = viewer._semantic_masks_for_mesh(mesh, table, None, cache, set(), keys, None)
        observed.append((len(repeats), len(isins)))
        expected = sorted(set(range(count)) | {3000 + i for i in range(count)})
        assert result["selected_elements"].tolist() == expected
        assert result["selected_lines"].tolist() == expected
        assert result["selected_points"].tolist() == expected
        # No per-key arrays are retained; only one bounded slot index is.
        for _, suffix in KINDS:
            assert cache[f"semantic_{suffix}"] == {}
        assert not per_key and not reconstructions
    assert observed[0] == observed[1]
    assert observed[1][0] == 0 and observed[1][1] <= 1


def test_small_selection_keeps_original_per_key_cache():
    table = PackedOwnerTable.from_owners(
        triangles=[(ApplicationOwner("a"),), (ApplicationOwner(1),)]
    )
    mesh = make_mesh(2, 0, 0, None)
    cache = {}
    result = make_viewer()._semantic_masks_for_mesh(
        mesh, table, None, cache, set(), {"a", "1", "zz"}, None
    )
    assert result["selected_elements"].tolist() == [0, 1]
    assert set(cache["semantic_elements"]) == {"a", "1"}


def test_cached_keys_are_reused_and_remaining_keys_are_bulked():
    owners = [(ApplicationOwner(f"k{i}"),) for i in range(30)]
    table = PackedOwnerTable.from_owners(triangles=owners)
    mesh = make_mesh(30, 0, 0, None)
    cache = {"semantic_elements": {"k0": np.array([29], dtype=np.uint32)}}
    keys = {f"k{i}" for i in range(20)}
    result = make_viewer()._semantic_masks_for_mesh(mesh, table, None, cache, set(), keys, None)
    # k0 comes from the existing cache entry exactly like the original path.
    assert result["selected_elements"].tolist() == list(range(1, 20)) + [29]
    assert set(cache["semantic_elements"]) == {"k0"}


def test_table_replacement_and_stale_slot_index_follow_new_ownership():
    first_owners = [(ApplicationOwner(f"k{i}"),) for i in range(20)]
    second_owners = [(ApplicationOwner(f"k{19 - i}"),) for i in range(20)]
    mesh = make_mesh(20, 0, 0, None)
    viewer = make_viewer()
    keys = {f"k{i}" for i in range(12)}
    cache = {}
    first = viewer._semantic_masks_for_mesh(
        mesh, PackedOwnerTable.from_owners(triangles=first_owners), None, cache, set(), keys, None
    )
    assert first["selected_elements"].tolist() == list(range(12))
    # A replaced table renumbers its string slots; no slot index is memoised,
    # so nothing stale can be reused (owner-derived entries are cleared by
    # production invalidation, simulated here).
    assert "semantic_key_slots" not in cache
    cache = {}
    second = viewer._semantic_masks_for_mesh(
        mesh, PackedOwnerTable.from_owners(triangles=second_owners), None, cache, set(), keys, None
    )
    assert second["selected_elements"].tolist() == sorted(19 - i for i in range(12))
    assert "semantic_key_slots" not in cache


def _fake_table(indices, offsets, owner_count):
    from types import SimpleNamespace
    return SimpleNamespace(
        triangle_indices=indices, triangle_offsets=offsets, owner_count=owner_count
    )


@pytest.mark.parametrize("indices, offsets, rows", [
    (np.array([0, 2**32 - 1], dtype=np.uint32), np.array([0, 1, 2], dtype=np.uint32), 2),  # huge index
    (np.array([-1, 0], dtype=np.int64), np.array([0, 1, 2], dtype=np.int64), 2),  # negative index
    (np.array([0, 1, 0], dtype=np.uint32), np.array([0, 2, 1, 3], dtype=np.uint32), 2),  # non-monotonic
    (np.array([0, 1], dtype=np.uint32), np.array([0, 1], dtype=np.uint32), 2),  # offsets end short
    (np.array([0, 1], dtype=np.uint32), np.array([1, 1, 2], dtype=np.uint32), 2),  # offsets start != 0
    (np.array([0, 1], dtype=np.uint32), np.array([0, 1, 2], dtype=np.float64), 2),  # unsupported dtype
    (np.array([0.0, 1.0]), np.array([0, 1, 2], dtype=np.uint32), 2),  # float indices
    (np.array([[0, 1]], dtype=np.uint32), np.array([0, 1, 2], dtype=np.uint32), 2),  # shape
    (np.array([0, 1], dtype=np.uint32), np.array([0, 1, 2], dtype=np.uint32), 3),  # rows mismatch
])
def test_malformed_csr_is_rejected_without_allocating_by_index(monkeypatch, indices, offsets, rows):
    mesh = make_mesh(2, 0, 0, None)

    def forbidden(*args, **kwargs):
        raise AssertionError("allocation from table contents")
    monkeypatch.setattr(np, "zeros", forbidden)
    monkeypatch.setattr(np, "repeat", forbidden)
    mask = np.ones(2, dtype=bool)
    assert RetainedViewer._primitives_for_owner_rows(
        mesh, _fake_table(indices, offsets, rows), mask, "triangle"
    ) is None
    # Wrong row-mask type/dtype/shape is rejected as well.
    valid = _fake_table(np.array([0, 1], dtype=np.uint32), np.array([0, 1, 2], dtype=np.uint32), 2)
    for bad in (np.ones(2, dtype=np.uint8), np.ones((2, 1), dtype=bool), [True, True]):
        assert RetainedViewer._primitives_for_owner_rows(
            mesh, valid, bad, "triangle"
        ) is None
    assert RetainedViewer._primitives_for_owner_rows(
        mesh, valid, mask, "triangle"
    ).tolist() == [0, 1]


def test_malformed_csr_falls_back_to_per_key_results():
    owners = [(ApplicationOwner(f"k{i}"),) for i in range(12)]
    table = PackedOwnerTable.from_owners(triangles=owners)
    mesh = make_mesh(12, 0, 0, None)
    indices = np.array(table.triangle_indices, dtype=np.uint32)
    indices[3] = 2**32 - 1  # invalid owner row; the per-key scan ignores it
    object.__setattr__(table, "triangle_indices", indices)
    keys = {f"k{i}" for i in range(12)}
    got = make_viewer()._semantic_masks_for_mesh(mesh, table, None, {}, set(), keys, None)
    assert got["selected_elements"].tolist() == per_key_union(mesh, table, keys, "triangle")
    assert 3 not in got["selected_elements"].tolist()


def test_adversarial_numeric_and_string_aliases_and_collisions():
    owners = [
        (ApplicationOwner("7"),), (ApplicationOwner(7),), (ApplicationOwner("007"),),
        (ApplicationOwner(" 7 "),), (ApplicationOwner("+7"),), (ApplicationOwner(0),),
        (ApplicationOwner("0"),), (), None,
        (ApplicationOwner(7), ApplicationOwner("7"), ApplicationOwner(7)),
    ] + [(ApplicationOwner(f"pad{i}"),) for i in range(12)]
    table = PackedOwnerTable.from_owners(triangles=owners, lines=owners, points=owners)
    mesh = make_mesh(len(owners), len(owners), len(owners), None)
    keys = {"7", "007", "+7", " 7 ", "0", "-0"} | {f"pad{i}" for i in range(12)} | {"nope"}
    got = make_viewer()._semantic_masks_for_mesh(mesh, table, None, {}, set(), keys, None)
    rows = {"elements": owners, "lines": owners, "points": owners}
    for kind, suffix in KINDS:
        assert got[f"selected_{suffix}"].tolist() == oracle(mesh, rows[suffix], kind, keys)


def test_key_beyond_uint64_keeps_exact_string_match():
    huge = str(1 << 64)
    owners = [(ApplicationOwner(huge),), (ApplicationOwner(3),)] + [
        (ApplicationOwner(f"p{i}"),) for i in range(12)
    ]
    table = PackedOwnerTable.from_owners(triangles=owners)
    mesh = make_mesh(len(owners), 0, 0, None)
    keys = {huge, "3"} | {f"p{i}" for i in range(12)}
    got = make_viewer()._semantic_masks_for_mesh(mesh, table, None, {}, set(), keys, None)
    assert got["selected_elements"].tolist() == list(range(len(owners)))


def test_model_domain_tables_keep_original_per_key_path():
    model = ModelOwner(UUID("3e0d7a91-e385-4905-885e-b5a554294e91"), "face", 9)
    owners = [(model,), (ApplicationOwner("a0"),)] + [
        (ApplicationOwner(f"a{i}"),) for i in range(1, 15)
    ]
    table = PackedOwnerTable.from_owners(triangles=owners)
    mesh = make_mesh(len(owners), 0, 0, None)
    viewer = make_viewer()
    calls = []
    original = RetainedViewer._semantic_primitives_for_key
    viewer._semantic_primitives_for_key = lambda *a: calls.append(a[3]) or original(*a)
    keys = {f"a{i}" for i in range(15)} | {"dynamic"}
    got = viewer._semantic_masks_for_mesh(
        mesh, table, lambda *args: "dynamic", {}, set(), keys, None
    )
    assert got["selected_elements"].tolist() == list(range(len(owners)))
    assert "dynamic" in calls and len(calls) >= len(keys)


def test_entry_tags_and_empty_table_are_unchanged():
    table = PackedOwnerTable.from_owners()
    mesh = make_mesh(2, 1, 1, None)
    keys = {f"x{i}" for i in range(12)} | {"tag"}
    got = make_viewer()._semantic_masks_for_mesh(mesh, table, None, {}, {"tag"}, keys, "tag")
    assert got["selected_elements"].tolist() == [0, 1]
    assert got["selected_lines"].tolist() == [0]
    assert got["preselected_points"].tolist() == [0]
