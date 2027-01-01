"""CPU-only tests for WebGPU selection outline flags (no GPU needed)."""
import numpy as np
import pytest

from any3dview.webgpu import renderer
from any3dview.webgpu.renderer import _selection_edges


def _baseline(positions, indices, selected_rows):
    """Previous np.unique(axis=0) implementation, kept as the oracle."""
    selected = indices[selected_rows]
    if selected.size < len(positions):
        _, inverse = np.unique(positions[selected.ravel()], axis=0, return_inverse=True)
        triangles = inverse.reshape(-1, 3)
    else:
        _, inverse = np.unique(positions, axis=0, return_inverse=True)
        triangles = inverse.ravel()[selected]
    edges = np.sort(triangles[:, [[1, 2], [2, 0], [0, 1]]].reshape(-1, 2), axis=1)
    _, inverse, counts = np.unique(edges, axis=0, return_inverse=True, return_counts=True)
    boundary = (counts[inverse] != 2).reshape(-1, 3)
    return (boundary * np.array([1, 2, 4], dtype=np.uint32)).sum(axis=1, dtype=np.uint32)


def _scalar(positions, indices, rows):
    """Independent pure-Python oracle using tuple equality of positions."""
    tris = [[tuple(float(x) for x in positions[v]) for v in indices[r]] for r in rows]
    counts = {}
    edges = []
    for t in tris:
        e = [frozenset_key(t[1], t[2]), frozenset_key(t[2], t[0]), frozenset_key(t[0], t[1])]
        edges.append(e)
        for k in e:
            counts[k] = counts.get(k, 0) + 1
    return np.array([sum((counts[k] != 2) << i for i, k in enumerate(e)) for e in edges],
                    dtype=np.uint32)


def frozenset_key(p, q):
    return tuple(sorted((p, q)))


def _check(positions, indices, rows):
    got = _selection_edges(positions, indices, rows)
    assert got.dtype == np.uint32 and got.shape == (len(rows),)
    np.testing.assert_array_equal(got, _scalar(positions, indices, rows))
    np.testing.assert_array_equal(got, _baseline(positions, indices, rows))


def test_single_triangle_and_quad_pair():
    pos = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=np.float32)
    idx = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32)
    _check(pos, idx, np.array([0]))
    got = _selection_edges(pos, idx, np.array([0, 1]))
    np.testing.assert_array_equal(got, _scalar(pos, idx, [0, 1]))
    assert got[0] & 2 == 0  # shared diagonal (2,0) is interior when both selected


def test_split_vertices_join_and_signed_zero():
    pos = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0],
                    [1, 0, 0], [0, 1, 0], [1, 1, 0],
                    [-0.0, 0, 0]], dtype=np.float32)
    idx = np.array([[0, 1, 2], [3, 5, 4], [6, 1, 2]], dtype=np.uint32)
    _check(pos, idx, np.array([0, 1]))
    _check(pos, idx, np.array([0, 2]))


def test_full_precision_not_merged():
    a = np.float64(1.0)
    b = np.nextafter(a, 2.0)
    pos = np.array([[a, 0, 0], [0, 1, 0], [0, 0, 1], [b, 0, 0]], dtype=np.float64)
    idx = np.array([[0, 1, 2], [3, 2, 1]], dtype=np.uint32)
    _check(pos, idx, np.array([0, 1]))
    # Triangles (0,1,2) and (3,2,1) share edge (1,2), which is bit 1 (value 1)
    # of both, so that edge is interior and each keeps only bits 2 and 4: [6, 6].
    # Vertex 3 differs from vertex 0 by one ulp, so the other edges stay boundary.
    assert _selection_edges(pos, idx, np.array([0, 1])).tolist() == [6, 6]
    # Precision check: the same mesh with the ulp removed (vertex 3 coincides
    # with vertex 0) joins every edge, so both triangles become fully interior.
    joined = pos.copy()
    joined[3] = joined[0]
    assert _selection_edges(joined, idx, np.array([0, 1])).tolist() == [0, 0]
    _check(joined, idx, np.array([0, 1]))
    # The ulp alone changes the result, so no rounding to float32 is applied.
    assert (_selection_edges(pos, idx, np.array([0, 1]))
            != _selection_edges(joined, idx, np.array([0, 1]))).all()


def test_repeated_nan_vertex_preserves_sparse_and_dense_identity():
    pos = np.arange(30, dtype=np.float32).reshape(10, 3)
    pos[4, 1] = np.nan
    idx = np.array([[4, 0, 1], [4, 1, 0], [0, 1, 2]], dtype=np.uint32)
    got = _selection_edges(pos, idx, np.array([0, 1]))
    # Edges touching the NaN vertex (bits 2 and 4) never match, even though both
    # triangles use index 4; the finite edge (0,1) (bit 1) is shared: [6, 6].
    assert got.tolist() == [6, 6]
    np.testing.assert_array_equal(got, _baseline(pos, idx, [0, 1]))
    # A dense selection used the same source vertex id for every occurrence.
    dense = pos[:6]
    joined = _selection_edges(dense, idx, np.array([0, 1]))
    np.testing.assert_array_equal(joined, _baseline(dense, idx, [0, 1]))
    assert joined.tolist() == [0, 0]
    # Finite data with the same topology still joins the repeated vertex.
    finite = pos.copy()
    finite[4, 1] = 5
    assert _selection_edges(finite, idx, np.array([0, 1])).tolist() == [0, 0]


def test_duplicates_nonmanifold_degenerate():
    pos = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]], dtype=np.float32)
    idx = np.array([[0, 1, 2], [0, 1, 2], [0, 1, 3], [0, 1, 4],  # 4 on edge (0,1)
                    [1, 1, 2], [2, 2, 2], [0, 1, 0]], dtype=np.uint32)
    _check(pos, idx, np.arange(len(idx)))
    _check(pos, idx, np.array([6, 4, 0, 0, 1]))


def test_empty_selection():
    pos = np.zeros((3, 3), np.float32)
    idx = np.array([[0, 1, 2]], dtype=np.uint32)
    got = _selection_edges(pos, idx, np.array([], dtype=np.int64))
    assert got.dtype == np.uint32 and got.shape == (0,)


@pytest.mark.parametrize("seed", range(20))
def test_random_sparse_and_dense(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(4, 40))
    base = rng.integers(-2, 3, size=(n, 3)).astype(np.float32)  # many exact duplicates
    base[rng.random(n) < .2] = 0
    base[rng.random(n) < .2, 0] = -0.0
    pos = base
    count = int(rng.integers(1, 60))
    idx = rng.integers(0, n, size=(count, 3)).astype(np.uint32)
    k = int(rng.integers(1, count + 1))
    sparse = rng.choice(count, size=k, replace=bool(seed % 2))
    _check(pos, idx, sparse)
    _check(pos, idx, rng.permutation(count))  # dense, arbitrary order


def test_bool_mask_selection():
    rng = np.random.default_rng(3)
    pos = rng.integers(0, 3, size=(12, 3)).astype(np.float32)
    idx = rng.integers(0, 12, size=(20, 3)).astype(np.uint32)
    mask = rng.random(20) < .5
    np.testing.assert_array_equal(_selection_edges(pos, idx, mask),
                                  _selection_edges(pos, idx, np.flatnonzero(mask)))


def test_no_structured_row_sort(monkeypatch):
    """Normal sizes use only 1D np.unique (packed keys) and match the baseline."""
    rng = np.random.default_rng(1)
    pos = rng.integers(0, 4, size=(30, 3)).astype(np.float32)
    idx = rng.integers(0, 30, size=(50, 3)).astype(np.uint32)
    rows = np.arange(50)
    expected = _selection_edges(pos, idx, rows)
    calls = []
    real_unique = np.unique

    def spy(ar, *args, **kwargs):
        calls.append(kwargs.get("axis"))
        return real_unique(ar, *args, **kwargs)

    monkeypatch.setattr(renderer.np, "unique", spy)
    _selection_edges(pos, idx, rows)
    assert calls and all(axis is None for axis in calls)  # no structured-row sorts
    assert np.array_equal(expected, _baseline(pos, idx, rows))


def test_work_guard_only_1d_unique_on_selected_vertices(monkeypatch):
    """Sparse hover must not touch all vertices; no axis=0 unique on large data."""
    n = 5000
    pos = np.random.default_rng(0).random((n, 3)).astype(np.float32)
    idx = np.arange(n - n % 3, dtype=np.uint32).reshape(-1, 3)
    seen = []
    real_unique = np.unique

    def spy(ar, *args, **kwargs):
        seen.append((np.asarray(ar).size, kwargs.get("axis")))
        return real_unique(ar, *args, **kwargs)

    monkeypatch.setattr(renderer.np, "unique", spy)
    _selection_edges(pos, idx, np.array([1, 7]))
    assert all(axis is None for _, axis in seen)
    assert max(size for size, _ in seen) <= 6 * 3
