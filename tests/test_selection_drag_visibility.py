"""Visible rectangle, crossing and lasso queries over many distinct sparse samples.

The batched front query answers every sample of a visibility round in one
ragged block.  These checks pin (a) equality with the independent scalar
``_front_reference``, (b) the structural work of the optimised path (few
blocks, one tile-array build, exact distance calls bounded by the samples),
and (c) the scalar fallbacks (block limit, non-finite, non-float64 samples).
"""
import math
import random

import numpy as np
import pytest

import any3dview.selection as selection
from any3dview import (
    PickBinding,
    ProjectedPrimitive,
    ProjectedSelectionIndex,
    SelectionDepth,
    SelectionFilter,
)

FACE = "geometry.face"
FILTERS = (
    None,
    SelectionFilter(),
    SelectionFilter(kinds=frozenset({FACE})),
    SelectionFilter(kinds=frozenset({"geometry.vertex"})),
)


class ScalarIndex(ProjectedSelectionIndex):
    """Every visibility sample goes through the scalar oracle, one at a time."""

    def _front_primitive_at(self, point, radius=0.75, selection_filter=None):
        return self._front_reference(point, radius, selection_filter)


def _outcome(call):
    try:
        return call()
    except Exception as error:  # the batch must fail exactly like the oracle
        return type(error)


def _grid(columns=40, rows=40, cell=6.0, hidden_every=2):
    """Quads on a grid, a hidden twin behind every n-th one, and a global plate."""
    primitives = []

    def add(shape, points, depth, key, kind=FACE, radius=0.0, layer=0.0):
        primitives.append(ProjectedPrimitive(
            len(primitives), shape, tuple(points), (depth,) * len(points),
            PickBinding.one(key, kind) if key else None, layer=layer, radius=radius))

    for row in range(rows):
        for column in range(columns):
            x, y = 8.0 + column * cell, 8.0 + row * cell
            quad = ((x, y), (x + cell, y), (x + cell, y + cell), (x, y + cell))
            add("polygon", quad, 1.0, f"q{row}_{column}")
            if (row * columns + column) % hidden_every == 0:
                add("polygon", quad, 2.0, f"h{row}_{column}")
    add("polygon", ((0.0, 0.0), (400.0, 0.0), (400.0, 400.0), (0.0, 400.0)), 9.0, "plate")
    add("segment", ((10.0, 12.0), (200.0, 150.0)), 0.5, "edge", "geometry.edge", radius=2.0)
    add("point", ((33.0, 47.0),), 0.25, "vertex", "geometry.vertex", radius=3.5)
    return primitives


def _scene(seed, count=260, size=256):
    rng = random.Random(seed)
    primitives = []
    for i in range(count):
        x, y = rng.uniform(-40, size + 40), rng.uniform(-40, size + 40)
        roll = rng.random()
        span = rng.choice((3.0, 20.0, 90.0))
        if roll < .5:
            shape, points = "polygon", [(x, y), (x + rng.uniform(-span, span), y + rng.uniform(-span, span)),
                                        (x + rng.uniform(-span, span), y + rng.uniform(-span, span))]
        elif roll < .7:
            shape, points = "polygon", [(x, y), (x + span, y), (x + span, y + span), (x, y + span)]
        elif roll < .9:
            shape, points = "segment", [(x, y), (x + rng.uniform(-span, span), y + rng.uniform(-span, span))]
        else:
            shape, points = "point", [(x, y)]
        primitives.append(ProjectedPrimitive(
            i, shape, tuple(points), (float(rng.choice((1, 2, 2, 3))),) * len(points),
            None if rng.random() < .1 else PickBinding.one(f"o{i % 40}{shape}", f"geometry.{shape}"),
            layer=float(rng.choice((0, 0, 1))), radius={"segment": 2.5, "point": 3.5}.get(shape, 0.0)))
    # Bigger than 256 tile cells at tile size 8: lands in the global list.
    primitives.append(ProjectedPrimitive(count, "polygon", ((0.0, 0.0), (size, 0.0), (size, size), (0.0, size)),
                                         (2.0,) * 4, PickBinding.one("plate", FACE)))
    return primitives


def _points(primitives, seed, size=256):
    rng = random.Random(seed)
    points = [(rng.uniform(-30, size + 30), rng.uniform(-30, size + 30)) for _ in range(400)]
    for primitive in primitives[::4]:
        points.extend(primitive.points)
    # Tile and fine-cell borders, in and beyond the canvas, integer pixels.
    points.extend((float(x), float(y)) for x in (-1, 0, 8, 16, 24, size - 1, size, size + 1)
                  for y in (-1, 0, 8, 16, 32, size - 1, size, size + 1))
    points.extend((x, y) for x, y in ((3, 4), (16, 16), (9, 7)))  # plain Python ints
    return points


@pytest.mark.parametrize("seed", (1, 2))
@pytest.mark.parametrize("tile_size", (8, 16, 13))
def test_many_distinct_samples_match_reference(seed, tile_size):
    primitives = _scene(seed)
    index = ProjectedSelectionIndex(primitives, 256, 200, tile_size=tile_size)
    if tile_size == 8:
        assert index._global  # the oversized path is exercised
    points = _points(primitives, seed)
    for filt in FILTERS:
        for radius in (0.75, 0.0, 2.0, 11.5, -1.0, -0.0, 1e9):
            assert index._front_many(points, radius, filt) == [
                index._front_reference(p, radius, filt) for p in points], (filt, radius)


@pytest.mark.parametrize("radius", (float("nan"), float("inf")))
def test_non_finite_radius_and_points_fail_like_the_oracle(radius):
    index = ProjectedSelectionIndex(_scene(3), 256, 200)
    for points in ([(5.0, 5.0)], [(float("nan"), 5.0), (5.0, 5.0)], [(float("inf"), 5.0)], [(1e308, 1e308)]):
        assert _outcome(lambda: index._front_many(points, radius)) == \
            _outcome(lambda: [index._front_reference(p, radius) for p in points])
        assert _outcome(lambda: index._front_many(points)) == \
            _outcome(lambda: [index._front_reference(p) for p in points])


def test_empty_and_offscreen_inputs():
    empty = ProjectedSelectionIndex([], 64, 64)
    assert empty._front_many([(1.0, 1.0), (500.0, 5.0)]) == [None, None]
    assert empty._front_many([]) == []
    index = ProjectedSelectionIndex(_scene(4), 256, 200)
    far = [(-500.0, 3.0), (3.0, 900.0), (1e6, 1e6), (-1e6, -1e6)]
    assert index._front_many(far) == [index._front_reference(p) for p in far] == [None] * 4
    # A tile-free index (everything off screen or empty) still answers.
    lonely = ProjectedSelectionIndex(
        [ProjectedPrimitive(0, "point", ((-50.0, -50.0),), (1.0,), PickBinding.one("p"))], 64, 64)
    assert lonely._front_many([(1.0, 1.0)]) == [None]


def test_sparse_visibility_round_is_one_block_and_builds_tile_arrays_once(monkeypatch):
    primitives = _grid()
    index = ProjectedSelectionIndex(primitives, 260, 260)
    blocks = []
    original = ProjectedSelectionIndex._front_block

    def counting(self, points, rows, *args):
        blocks.append(len(rows))
        return original(self, points, rows, *args)

    monkeypatch.setattr(ProjectedSelectionIndex, "_front_block", counting)
    points = [(8.0 + 0.37 * i, 8.0 + 0.41 * (i % 500)) for i in range(5000)]
    assert index._front_many(points) == [index._front_reference(p) for p in points]
    assert len(blocks) == 1 and blocks[0] > 500  # one ragged block, no per-cell or per-group dispatch
    csr = index._front_csr
    assert csr is not None
    index._front_many(points[:100])
    assert index._front_csr is csr
    # The retained state is exactly the tile arrays, counted and reused, not rebuilt.
    assert set(index._front_fine) == {"ids", "offsets", "members", "globals"}
    assert all(index._front_fine[name] is array
               for name, array in zip(("ids", "offsets", "members", "globals"), csr))
    assert index._front_retained == sum(len(a) + index._FRONT_ENTRY_COST for a in csr) > 0


def test_visible_region_queries_use_few_blocks_and_match_scalar_oracle(monkeypatch):
    primitives = _grid()
    slow = ScalarIndex(primitives, 260, 260)
    blocks = []
    original = ProjectedSelectionIndex._front_block

    def counting(self, points, rows, *args):
        blocks.append(len(rows))
        return original(self, points, rows, *args)

    monkeypatch.setattr(ProjectedSelectionIndex, "_front_block", counting)
    filt = SelectionFilter()
    lasso = ((12.0, 9.0), (250.0, 30.0), (230.0, 240.0), (20.0, 200.0), (5.0, 100.0))
    for crossing in (True, False):
        blocks.clear()
        rect = (10.0, 10.0, 250.0, 250.0)
        fast = ProjectedSelectionIndex(primitives, 260, 260)  # cold: front answers are reused across queries
        hits = fast.rectangle_hits(rect, filt, crossing=crossing, depth=SelectionDepth.VISIBLE)
        assert hits == slow.rectangle_hits(rect, filt, crossing=crossing, depth=SelectionDepth.VISIBLE)
        assert hits and len(blocks) <= 4, blocks  # a handful of rounds, not thousands of groups
        assert max(blocks) > 1000  # rounds carry thousands of samples each
    blocks.clear()
    fast = ProjectedSelectionIndex(primitives, 260, 260)
    hits = fast.polygon_hits(lasso, filt, depth=SelectionDepth.VISIBLE)
    assert hits == slow.polygon_hits(lasso, filt, depth=SelectionDepth.VISIBLE)
    assert hits and len(blocks) <= 4, blocks
    # Hidden twins are behind their quad and must not be reported.
    assert not any(hit.key.startswith("h") for hit in hits)


def test_exact_distance_calls_stay_bounded_by_the_samples(monkeypatch):
    primitives = _grid(columns=25, rows=25)
    index = ProjectedSelectionIndex(primitives, 260, 260)
    calls = [0]
    original = selection._primitive_distance

    def counted(primitive, point):
        calls[0] += 1
        return original(primitive, point)

    monkeypatch.setattr(selection, "_primitive_distance", counted)
    points = [(8.0 + 0.53 * i, 8.0 + 0.29 * i) for i in range(400)] + [(9.5 + 6 * i, 9.5 + 6 * j)
                                                                   for i in range(25) for j in range(25)]
    answers = index._front_many(points)
    assert calls[0] <= 4 * len(points), (calls[0], len(points))
    monkeypatch.undo()
    assert answers == [index._front_reference(p) for p in points]


@pytest.mark.parametrize("limit", (1, 7, 64, 500))
def test_block_limit_halves_then_falls_back_to_the_scalar_query(monkeypatch, limit):
    primitives = _scene(6)
    index = ProjectedSelectionIndex(primitives, 256, 200, tile_size=8)
    points = _points(primitives, 6)[:300]
    expected = {filt: [index._front_reference(p, 2.0, filt) for p in points] for filt in FILTERS}
    monkeypatch.setattr(ProjectedSelectionIndex, "_FRONT_BLOCK", limit)
    references = [0]
    original = ProjectedSelectionIndex._front_reference

    def counting(self, *args):
        references[0] += 1
        return original(self, *args)

    monkeypatch.setattr(ProjectedSelectionIndex, "_front_reference", counting)
    for filt in FILTERS:
        assert index._front_many(points, 2.0, filt) == expected[filt]
    if limit == 1:
        assert references[0] > 0  # single samples over the limit use the oracle
    # Whole gestures agree too, whatever the limit.
    fast = ProjectedSelectionIndex(primitives, 256, 200, tile_size=8)
    slow = ScalarIndex(primitives, 256, 200, tile_size=8)
    rect = (5.0, 7.0, 240.0, 190.0)
    for crossing in (False, True):
        assert repr(fast.rectangle_hits(rect, SelectionFilter(), crossing=crossing, depth=SelectionDepth.VISIBLE)) == \
            repr(slow.rectangle_hits(rect, SelectionFilter(), crossing=crossing, depth=SelectionDepth.VISIBLE))


@pytest.mark.parametrize("number", (np.float32, np.float16, np.int64, np.float64))
def test_non_python_samples_keep_scalar_arithmetic_in_a_mixed_batch(number):
    occluder = ProjectedPrimitive(0, "polygon", ((0.0, 0.0), (0.0, 1000.0), (1000.0, 0.0)), (0.0,) * 3, None)
    target = ProjectedPrimitive(1, "point", ((800.0, 800.0),), (2.0,), PickBinding.one("t"), radius=3.5)
    index = ProjectedSelectionIndex([occluder, target], 1024, 1024)
    points = [(800.0, 800.0), (number(500), number(499)), (number(499.75), 500.0), (1.0, 1.0), (900.0, 900.0)]
    for radius in (0.75, 3.5):
        assert index._front_many(points, radius) == [index._front_reference(p, radius) for p in points]


@pytest.mark.parametrize("radius", (0.75, 3.5))
def test_sample_order_duplicates_and_tile_boundaries(radius):
    primitives = _scene(8, count=120)
    index = ProjectedSelectionIndex(primitives, 256, 200, tile_size=8)
    rng = random.Random(8)
    points = [(float(rng.choice((0, 7, 8, 9, 15, 16, 255, 256, 257))) + rng.choice((0.0, radius, -radius, 0.25)),
               float(rng.choice((0, 7, 8, 9, 15, 16, 199, 200, 201))) + rng.choice((0.0, radius, -radius, 0.25)))
              for _ in range(500)]
    points += points[:50] + points[::-1][:50]  # repeated and reordered samples
    for filt in FILTERS:
        assert index._front_many(points, radius, filt) == [index._front_reference(p, radius, filt) for p in points]


def test_subclass_front_override_is_still_used_per_sample():
    primitives = _grid(columns=6, rows=6)
    seen = []

    class Tracking(ProjectedSelectionIndex):
        def _front_primitive_at(self, point, radius=0.75, selection_filter=None):
            seen.append(point)
            return self._front_reference(point, radius, selection_filter)

    tracking = Tracking(primitives, 260, 260)
    plain = ProjectedSelectionIndex(primitives, 260, 260)
    rect = (0.0, 0.0, 120.0, 120.0)
    assert tracking.rectangle_hits(rect, SelectionFilter(), crossing=True, depth=SelectionDepth.VISIBLE) == \
        plain.rectangle_hits(rect, SelectionFilter(), crossing=True, depth=SelectionDepth.VISIBLE)
    assert seen


def test_cold_index_query_matches_warm_and_reference_after_repeat():
    primitives = _grid(columns=20, rows=20)
    cold = ProjectedSelectionIndex(primitives, 260, 260)
    slow = ScalarIndex(primitives, 260, 260)
    rect = (9.0, 9.0, 130.0, 130.0)
    first = cold.rectangle_hits(rect, SelectionFilter(), crossing=True, depth=SelectionDepth.VISIBLE)
    second = cold.rectangle_hits(rect, SelectionFilter(), crossing=True, depth=SelectionDepth.VISIBLE)
    assert first == second == slow.rectangle_hits(rect, SelectionFilter(), crossing=True,
                                                  depth=SelectionDepth.VISIBLE)


def _brute(index, point, radius=0.75):
    """Front primitive by a plain front-to-back scan of everything (no tiles)."""
    for i in sorted(range(len(index.primitives)), key=index._front_keys.__getitem__):
        x0, y0, x1, y1 = index.primitives[i].bbox
        if point[0] < x0 - radius or point[0] > x1 + radius or point[1] < y0 - radius or point[1] > y1 + radius:
            continue
        if selection._primitive_distance(index.primitives[i], point) <= radius:
            return i
    return None


def test_tile_table_is_built_only_within_the_retention_bound(monkeypatch):
    primitives = _scene(6)
    probe = ProjectedSelectionIndex(primitives, 256, 200, tile_size=8)
    assert probe._tile_csr() is not None and probe._global
    cost = probe._front_retained
    assert cost == sum(len(a) + probe._FRONT_ENTRY_COST for a in probe._front_fine.values()) > 0
    # On-screen samples only: the plain scan below has no off-screen rule.
    points = [p for p in _points(primitives, 6) if 0.0 <= p[0] <= 256.0 and 0.0 <= p[1] <= 200.0][:300]
    assert len(points) > 100
    expected = probe._front_many(points, 2.0)
    assert any(answer is not None for answer in expected)
    assert expected == [_brute(probe, p, 2.0) for p in points]
    rect = (5.0, 7.0, 240.0, 190.0)
    gestures = [repr(probe.rectangle_hits(rect, SelectionFilter(), crossing=crossing,
                                          depth=SelectionDepth.VISIBLE)) for crossing in (False, True)]

    # Exactly at the bound the table is retained ...
    monkeypatch.setattr(ProjectedSelectionIndex, "_FRONT_CACHE_IDS", cost)
    exact = ProjectedSelectionIndex(primitives, 256, 200, tile_size=8)
    assert exact._tile_csr() is not None and exact._front_retained == cost

    # ... one id below it nothing is built or retained, and the scalar query answers.
    monkeypatch.setattr(ProjectedSelectionIndex, "_FRONT_CACHE_IDS", cost - 1)
    over = ProjectedSelectionIndex(primitives, 256, 200, tile_size=8)
    blocks, references = [], [0]
    block, reference = ProjectedSelectionIndex._front_block, ProjectedSelectionIndex._front_reference

    def counting_block(self, *args):
        blocks.append(1)
        return block(self, *args)

    def counting_reference(self, *args):
        references[0] += 1
        return reference(self, *args)

    monkeypatch.setattr(ProjectedSelectionIndex, "_front_block", counting_block)
    monkeypatch.setattr(ProjectedSelectionIndex, "_front_reference", counting_reference)
    assert over._front_many(points, 2.0) == expected
    assert over._front_csr == () and over._tile_csr() is None
    assert not over._front_fine and over._front_retained == 0
    assert not blocks and references[0] == len(points)
    assert [repr(over.rectangle_hits(rect, SelectionFilter(), crossing=crossing,
                                     depth=SelectionDepth.VISIBLE)) for crossing in (False, True)] == gestures
    assert not blocks and not over._front_fine


def test_oversized_tile_grid_keeps_the_scalar_query_without_overflow():
    size = 2 ** 40  # 2**37 x 2**37 tiles: ids and visit products would overflow int64
    primitives = [
        ProjectedPrimitive(0, "polygon", ((0.0, 0.0), (30.0, 0.0), (0.0, 30.0)), (1.0,) * 3,
                           PickBinding.one("tri", FACE)),
        ProjectedPrimitive(1, "point", ((5.0, 5.0),), (0.5,), PickBinding.one("near", "geometry.vertex"),
                           radius=3.5),
        ProjectedPrimitive(2, "point", ((3e11, 2e11),), (1.0,), PickBinding.one("far", "geometry.vertex"),
                           radius=3.5),
        ProjectedPrimitive(3, "polygon", ((0.0, 0.0), (1e6, 0.0), (1e6, 1e6), (0.0, 1e6)), (9.0,) * 4,
                           PickBinding.one("plate", FACE)),
    ]
    index = ProjectedSelectionIndex(primitives, size, size)
    points = [(5.0, 5.0), (20.0, 5.0), (3e11, 2e11), (500000.0, 500000.0), (-3.0, -3.0), (1e12, 1e12)]
    blocks = []
    original = ProjectedSelectionIndex._front_block
    ProjectedSelectionIndex._front_block = lambda self, *args: blocks.append(1) or original(self, *args)
    try:
        answers = index._front_many(points)
    finally:
        ProjectedSelectionIndex._front_block = original
    assert answers == [1, 0, 2, 3, None, None] == [_brute(index, p) for p in points]
    assert index._front_csr == () and not index._front_fine and index._front_retained == 0
    assert not blocks


def test_largest_safe_tile_grid_still_uses_the_batched_query(monkeypatch):
    side = 8 * 46340  # 46340 x 46340 tiles, just inside the 2**31 cell limit
    assert ProjectedSelectionIndex([], side, side, tile_size=8)._tile_csr() is not None
    # One more tile per side (46341 ** 2 > 2**31) is over the limit and is never tabulated.
    assert ProjectedSelectionIndex([], side + 1, side + 1, tile_size=8)._tile_csr() is None
    far = side - 20.0
    primitives = [
        ProjectedPrimitive(0, "polygon", ((far, far), (far + 15.0, far), (far, far + 15.0)), (1.0,) * 3,
                           PickBinding.one("tri", FACE)),
        ProjectedPrimitive(1, "point", ((far + 2.0, far + 2.0),), (0.5,), PickBinding.one("p", "geometry.vertex"),
                           radius=3.5),
        ProjectedPrimitive(2, "polygon", ((0.0, 0.0), (1e5, 0.0), (1e5, 1e5), (0.0, 1e5)), (9.0,) * 4,
                           PickBinding.one("plate", FACE)),
    ]
    index = ProjectedSelectionIndex(primitives, side, side, tile_size=8)
    blocks = []
    original = ProjectedSelectionIndex._front_block

    def counting(self, points, rows, *args):
        blocks.append(len(rows))
        return original(self, points, rows, *args)

    monkeypatch.setattr(ProjectedSelectionIndex, "_front_block", counting)
    points = [(far + 2.0, far + 2.0), (far + 9.0, far + 3.0), (far + 13.0, far + 13.0), (50000.0, 50000.0),
              (side - 1.0, side - 1.0), (0.0, 0.0),
              # the last tile's far corner (clamped onto the grid) and a triangle vertex
              (float(side), float(side)), (far + 15.0, far)]
    answers = index._front_many(points)
    assert answers == [1, 0, None, 2, None, 2, None, 0] == [_brute(index, p) for p in points]
    assert blocks == [len(points)] and index._front_csr


class Recording(ProjectedSelectionIndex):
    """Remembers how many distinct samples each visibility round asked for."""

    rounds = None

    def _fronts(self, points, selection_filter):
        self.rounds.append(len(points))
        return super()._fronts(points, selection_filter)


def test_plainly_visible_primitive_evaluates_one_polygon_sample(monkeypatch):
    quad = ProjectedPrimitive(0, "polygon", ((10.0, 10.0), (50.0, 10.0), (50.0, 50.0), (10.0, 50.0)),
                              (1.0,) * 4, PickBinding.one("a", FACE))
    index = ProjectedSelectionIndex([quad], 64, 64)
    lasso = ((0.0, 0.0), (60.0, 0.0), (60.0, 60.0), (0.0, 60.0))
    calls = [0]
    original = selection._point_in_polygon

    def counted(point, polygon):
        calls[0] += int(polygon == lasso)  # containment in the gesture, not the exact distance test
        return original(point, polygon)

    monkeypatch.setattr(selection, "_point_in_polygon", counted)
    through = index.polygon_hits(lasso, SelectionFilter(), depth=SelectionDepth.THROUGH)
    crossing_only = calls[0]
    calls[0] = 0
    visible = index.polygon_hits(lasso, SelectionFilter(), depth=SelectionDepth.VISIBLE)
    assert [hit.key for hit in visible] == ["a"] and visible == through
    assert len(ProjectedSelectionIndex._samples(quad)) == 9
    assert calls[0] - crossing_only == 1  # the centroid alone; the other 8 samples were never tested


def test_hidden_centroid_still_finds_the_visible_corner_in_a_second_round():
    big = ProjectedPrimitive(0, "polygon", ((0.0, 0.0), (40.0, 0.0), (40.0, 40.0), (0.0, 40.0)),
                             (2.0,) * 4, PickBinding.one("a", FACE))
    cover = ProjectedPrimitive(1, "polygon", ((15.0, 15.0), (25.0, 15.0), (25.0, 25.0), (15.0, 25.0)),
                               (1.0,) * 4, PickBinding.one("b", FACE))
    lasso = ((-5.0, -5.0), (45.0, -5.0), (45.0, 45.0), (-5.0, 45.0))
    index = Recording([big, cover], 64, 64)
    index.rounds = []
    hits = index.polygon_hits(lasso, SelectionFilter(), depth=SelectionDepth.VISIBLE)
    assert sorted(hit.key for hit in hits) == ["a", "b"]
    assert hits == ScalarIndex([big, cover], 64, 64).polygon_hits(lasso, SelectionFilter(),
                                                                 depth=SelectionDepth.VISIBLE)
    # Round 1: the shared centroid (20, 20), decided for "b" but hidden for "a";
    # round 2: only "a" continues, with its four corners.
    assert index.rounds == [1, 4]
    # A lasso that excludes the centroid and all corners but one still finds the owner.
    corner = ((-5.0, -5.0), (5.0, -5.0), (5.0, 5.0), (-5.0, 5.0))
    lone = Recording([big], 64, 64)
    lone.rounds = []
    assert [hit.key for hit in lone.polygon_hits(corner, SelectionFilter(), depth=SelectionDepth.VISIBLE)] == ["a"]
    assert lone.rounds == [1]  # (0, 0) is the first sample that falls inside the lasso


# ---------------------------------------------------------------------------
# Long lasso: the prepared (slab-indexed) route against the pre-optimisation
# scalar algorithm, copied here verbatim so the oracle is self-contained.
# ---------------------------------------------------------------------------

def _old_pip(point, polygon):
    if len(polygon) < 3:
        return False
    x, y = point
    inside = False
    previous = polygon[-1]
    for current in polygon:
        if selection._point_distance_to_segment(point, previous, current) <= 1.0e-7:
            return True
        x1, y1 = previous
        x2, y2 = current
        if (y1 > y) != (y2 > y):
            crossing_x = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if crossing_x >= x:
                inside = not inside
        previous = current
    return inside


def _old_crosses(primitive, polygon):
    if len(polygon) < 3:
        return False
    if primitive.shape == "point":
        return _old_pip(primitive.points[0], polygon)

    def segment_crosses(start, end):
        return (_old_pip(start, polygon) or _old_pip(end, polygon)
                or any(selection._segments_intersect(start, end, polygon[i - 1], polygon[i])
                       for i in range(len(polygon))))

    if primitive.shape == "segment":
        return segment_crosses(primitive.points[0], primitive.points[1])
    if any(_old_pip(point, polygon) for point in primitive.points):
        return True
    if any(_old_pip(point, primitive.points) for point in polygon):
        return True
    return any(segment_crosses(primitive.points[i - 1], primitive.points[i])
               for i in range(len(primitive.points)))


def _old_hits(index, lasso, selection_filter, depth):
    """``polygon_hits`` with preparation switched off: the plain scalar route."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(selection, "_prepare_lasso", lambda polygon: polygon)
        return index.polygon_hits(lasso, selection_filter, depth=depth)


def _counts(call, *names):
    counts = dict.fromkeys(names, 0)
    with pytest.MonkeyPatch.context() as patch:
        for name in names:
            def wrapper(*args, _original=getattr(selection, name), _name=name):
                counts[_name] += 1
                return _original(*args)
            patch.setattr(selection, name, wrapper)
        result = call()
    return result, counts


def _lassos(scale=1.0, primitives=()):
    rng = random.Random(21)
    comb = [(5.0, 5.0)]
    for i in range(16):  # teeth up from a baseline that the closing edge retraces
        x = 10.0 + i * 14.0
        comb += [(x, 5.0), (x, 200.0), (x + 7.0, 200.0), (x + 7.0, 5.0)]
    walk, (x, y) = [], (128.0, 128.0)
    for _ in range(64):
        x = min(260.0, max(-20.0, x + rng.uniform(-45.0, 45.0)))
        y = min(260.0, max(-20.0, y + rng.uniform(-45.0, 45.0)))
        walk.append((x, y))
    circle = lambda n, r, cx, cy: [(cx + r * math.cos(2 * math.pi * k / n), cy + r * math.sin(2 * math.pi * k / n))
                                   for k in range(n)]
    shapes = {
        "zigzag": [(10.0 + 14.0 * i, 10.0 if i % 2 == 0 else 240.0) for i in range(18)],
        "comb": comb,
        "walk": walk,
        "reversed": walk[::-1],
        "repeated": [point for vertex in walk for point in (vertex, vertex)] + walk[:1],
        "star": [(128 + 120 * math.cos(2 * math.pi * k * 8 / 17), 128 + 120 * math.sin(2 * math.pi * k * 8 / 17))
                 for k in range(17)],
        "ring": circle(200, 90.0, 120.0, 120.0),
        "contained": circle(16, 2.0, 128.0, 128.0),
        "disjoint": [(px + 1000.0, py - 700.0) for px, py in comb],
        "touching": [point for primitive in primitives[::9] for point in primitive.points],
    }
    # Long lassos that enclose the whole scene (plain coordinates stay within the
    # 1e6 preparation limit up to scale 3e3), so that they also select something
    # at a sub-pixel scale, where every sample lies within the front radius.
    square = [(x, -60.0) for x in range(-60, 316, 40)] + [(316.0, y) for y in range(-60, 316, 40)] \
        + [(x, 316.0) for x in range(316, -60, -40)] + [(-60.0, y) for y in range(316, -60, -40)]
    slit_in = [(316.0, 128.0), (250.0, 118.0), (190.0, 138.0), (130.0, 118.0), (70.0, 128.0)]
    slit_out = [(px, py + 0.4) for px, py in reversed(slit_in)]
    shapes.update({
        "enclosing circle": circle(64, 200.0, 128.0, 128.0),
        "enclosing wave": [(128.0 + (195.0 + 8.0 * math.sin(7 * t)) * math.cos(t),
                            128.0 + (195.0 + 8.0 * math.sin(7 * t)) * math.sin(t))
                           for t in (2 * math.pi * k / 48 for k in range(48))],
        "enclosing square": square,
        "enclosing with slit": square[:square.index((316.0, 100.0)) + 1] + slit_in + slit_out + square[
            square.index((316.0, 100.0)) + 1:],
        "enclosing reversed": square[::-1],
    })
    return {name: [(px * scale, py * scale) for px, py in points] for name, points in shapes.items()
            if len(points) >= 3}


def _scaled(primitives, scale):
    return [ProjectedPrimitive(p.index, p.shape, tuple((px * scale, py * scale) for px, py in p.points), p.depths,
                               p.binding, layer=p.layer, radius=p.radius * scale) for p in primitives]


def test_lasso_preparation_is_bounded_per_query_and_only_for_safe_long_polygons():
    walk = _lassos()["walk"]
    prepared = selection._prepare_lasso(tuple(walk))
    assert type(prepared) is selection._LassoPolygon and prepared == tuple(walk)
    entries = sum(len(bucket) for bucket in prepared.buckets)
    assert len(walk) <= entries <= 16 * len(walk) and len(prepared.buckets) <= selection._LASSO_SLABS
    # The bound holds before allocation: no bucket ever receives an entry past 16 * n.
    tall = tuple((float(i), 0.0 if i % 2 else 1000.0) for i in range(40))
    tall_prepared = selection._prepare_lasso(tall)
    assert sum(len(bucket) for bucket in tall_prepared.buckets) <= 16 * len(tall)
    assert len(tall_prepared.buckets) < selection._LASSO_SLABS
    # Edges spanning the whole height coarsen the slabs instead of multiplying entries.
    zigzag = selection._prepare_lasso(tuple(_lassos()["zigzag"]))
    assert sum(len(bucket) for bucket in zigzag.buckets) <= 16 * len(zigzag)
    flat = selection._prepare_lasso(tuple((float(i), 5.0) for i in range(14)))
    assert len(flat.buckets) == 1
    # Short, huge, non-finite and non-Python-number lassos are returned untouched.
    short = tuple(walk[:selection._LASSO_MIN_VERTICES - 1])
    assert selection._prepare_lasso(short) is short
    assert type(selection._prepare_lasso(tuple(walk[:selection._LASSO_MIN_VERTICES]))) is selection._LassoPolygon
    for bad in ((1e7, 1.0), (float("nan"), 1.0), (float("inf"), 1.0), (np.float32(3.0), 1.0), (True, 1.0)):
        unsafe = tuple(walk[:-1]) + (bad,)
        assert selection._prepare_lasso(unsafe) is unsafe
    # Each query prepares its own index; nothing is cached on the index.
    index = ProjectedSelectionIndex(_scene(5, count=60), 256, 256)
    index.polygon_hits(walk, SelectionFilter(), depth=SelectionDepth.THROUGH)
    assert not any(isinstance(value, selection._LassoPolygon) for value in vars(index).values())


@pytest.mark.parametrize("scale", (1e-3, 1.0, 3e3, 1e5))  # 1e5 exceeds the safe range: scalar route
def test_primitive_and_containment_tests_match_the_old_algorithm(scale):
    base = _scene(7, count=150)
    scene = _scaled(base, scale)
    extra = [  # plain ints, a line across everything, a hairline and a degenerate triangle
        ProjectedPrimitive(900, "polygon", ((0, 0), (int(60 * scale), 0), (0, int(60 * scale))), (1.0,) * 3, None),
        ProjectedPrimitive(901, "segment", ((-10 * scale, -10 * scale), (300 * scale, 300 * scale)), (1.0,) * 2, None),
        ProjectedPrimitive(902, "segment", ((100 * scale, 100 * scale), (100 * scale, 100 * scale)), (1.0,) * 2, None),
        ProjectedPrimitive(903, "polygon", ((5 * scale,) * 2, (9 * scale,) * 2, (13 * scale,) * 2), (1.0,) * 3, None),
    ]
    rng = random.Random(3)
    probes = [(rng.uniform(-20, 280) * scale, rng.uniform(-20, 280) * scale) for _ in range(150)]
    seen = set()
    for name, lasso in _lassos(scale, base).items():
        plain, prepared = tuple(lasso), selection._prepare_lasso(tuple(lasso))
        for primitive in scene + extra:
            expected = _old_crosses(primitive, plain)
            assert selection._primitive_crosses_polygon(primitive, prepared) is expected, (name, primitive.index)
            seen.add(expected)
        points = probes + list(plain)[:20] + [  # vertices, edge midpoints and their 1e-8 / 1e-6 / 2e-3 offsets
            ((a[0] + b[0]) / 2 + d, (a[1] + b[1]) / 2 + d)
            for a, b in zip(plain, plain[1:]) for d in (0.0, 1e-8, -1e-6, 2e-3)][:150]
        for point in points:
            assert selection._point_in_polygon(point, prepared) is _old_pip(point, plain), (name, point)
    assert seen == {True, False}  # neither side is vacuous


@pytest.mark.parametrize("scale", (1e-3, 1.0, 3e3))
@pytest.mark.parametrize("depth", (SelectionDepth.THROUGH, SelectionDepth.VISIBLE))
def test_long_lasso_polygon_hits_match_the_old_algorithm_exactly(scale, depth):
    base = _scene(9, count=120)
    scene = _scaled(base, scale)
    index = ProjectedSelectionIndex(scene, max(1, int(300 * scale)), max(1, int(300 * scale)),
                                    tile_size=max(8, int(16 * scale)))
    filters = (SelectionFilter(), SelectionFilter(kinds=frozenset({"geometry.polygon"}))) if scale == 1.0 \
        else (SelectionFilter(),)
    nonempty = 0
    for name, lasso in _lassos(scale, base).items():
        for selection_filter in filters:
            fast = index.polygon_hits(lasso, selection_filter, depth=depth)
            slow = _old_hits(index, lasso, selection_filter, depth)
            assert fast == slow and [hit.key for hit in fast] == [hit.key for hit in slow], (name, scale)
            assert repr(fast) == repr(slow)  # owner order, primitive, depth, item
            nonempty += bool(fast)
    assert nonempty >= 4
    if depth == SelectionDepth.THROUGH:  # a lasso wholly inside the plate, touching none of its edges
        contained = _lassos(scale)["contained"]
        assert "plate" in [hit.key for hit in index.polygon_hits(contained, SelectionFilter(), depth=depth)]


def test_lasso_edges_within_and_beyond_the_tolerances_of_a_quad_grid():
    primitives = _grid(columns=10, rows=10)
    index = ProjectedSelectionIndex(primitives, 100, 100)
    edge_x = 8.0 + 6.0 * 3
    for offset in (0.0, 1e-9, -1e-9, 5e-8, -5e-8, 1e-7, -1e-7, 1.5e-7, -2e-7, 1e-6, 1e-4, -1e-4, 2e-3, -2e-3):
        # Vertical sides at edge_x + offset, subdivided so that the lasso is long.
        left = [(edge_x + offset, 10.0 + 4.0 * k) for k in range(12)]
        right = [(edge_x + 20.0 + offset, 54.0 - 4.0 * k) for k in range(12)]
        lasso = tuple(left + right)
        prepared = selection._prepare_lasso(lasso)
        assert type(prepared) is selection._LassoPolygon
        for primitive in primitives:
            assert selection._primitive_crosses_polygon(primitive, prepared) is _old_crosses(primitive, lasso)
        for depth in (SelectionDepth.THROUGH, SelectionDepth.VISIBLE):
            assert index.polygon_hits(lasso, SelectionFilter(), depth=depth) == \
                _old_hits(index, lasso, SelectionFilter(), depth)
        for y in (10.0, 13.3, 40.0):  # points at the tolerance from a lasso side
            for d in (0.0, 9e-8, 1e-7, 1.1e-7, 3e-7, 1e-3):
                for point in ((edge_x + offset + d, y), (edge_x + offset - d, y)):
                    assert selection._point_in_polygon(point, prepared) is _old_pip(point, lasso)


def test_long_lasso_work_is_structurally_smaller_and_scalar_calls_are_the_same_functions():
    scene = _scene(12, count=120)
    index = ProjectedSelectionIndex(scene, 256, 256)
    names = ("_point_in_polygon", "_point_distance_to_segment", "_segments_intersect")
    for name in ("walk", "comb", "ring"):
        lasso = _lassos()[name]
        fast, new = _counts(lambda: index.polygon_hits(lasso, SelectionFilter(), depth=SelectionDepth.THROUGH), *names)
        slow, old = _counts(lambda: _old_hits(index, lasso, SelectionFilter(), SelectionDepth.THROUGH), *names)
        assert fast == slow
        assert new["_point_in_polygon"] <= old["_point_in_polygon"], (name, new, old)
        for counter in names[1:]:  # the exact distance and intersection work shrinks at least by half
            assert new[counter] * 2 < old[counter], (name, counter, new, old)


# ---------------------------------------------------------------------------
# Release acceleration: structural (non-timing) checks of the normal drag path.
# ---------------------------------------------------------------------------

def _quads(columns=10, rows=10, cell=6.0):
    """Disjoint single-primitive quads, one owner each, all on one depth."""
    primitives = []
    for row in range(rows):
        for column in range(columns):
            x, y = 8.0 + column * cell, 8.0 + row * cell
            primitives.append(ProjectedPrimitive(
                len(primitives), "polygon", ((x, y), (x + cell, y), (x + cell, y + cell), (x, y + cell)),
                (1.0,) * 4, PickBinding.one(f"q{row}_{column}", FACE)))
    return primitives


def _quad(index, x, y, size, key, depth=1.0, kind=FACE):
    return ProjectedPrimitive(
        index, "polygon", ((x, y), (x + size, y), (x + size, y + size), (x, y + size)), (depth,) * 4,
        PickBinding.one(key, kind) if key else None)


def test_window_drag_tests_each_touched_primitive_once_and_matches_the_expected_owners(monkeypatch):
    primitives = _quads()
    index = ProjectedSelectionIndex(primitives, 100, 100)
    rect = (7.0, 7.0, 50.0, 50.0)  # quads 0..6 x 0..6 lie fully inside, the next ring only crosses
    touched = index._indices_for_rect(rect)
    assert len(touched) > 49
    calls = [0]
    original = selection._primitive_inside_rect

    def counted(primitive, area):
        calls[0] += 1
        return original(primitive, area)

    monkeypatch.setattr(selection, "_primitive_inside_rect", counted)
    expected = sorted(f"q{row}_{column}" for row in range(7) for column in range(7))
    for depth in (SelectionDepth.THROUGH, SelectionDepth.VISIBLE):
        calls[0] = 0
        hits = index.rectangle_hits(rect, SelectionFilter(), crossing=False, depth=depth)
        assert sorted(hit.key for hit in hits) == expected
        assert calls[0] == len(touched)  # no second test of the contained primitives


def test_window_drag_multi_primitive_owner_qualification_is_unchanged():
    primitives = [
        _quad(0, 10.0, 10.0, 10.0, "both", depth=2.0),
        _quad(1, 30.0, 10.0, 10.0, "both", depth=1.0),
        _quad(2, 60.0, 60.0, 10.0, "split"),
        _quad(3, 150.0, 150.0, 10.0, "split"),  # on canvas, outside the window
        _quad(4, 10.0, 60.0, 10.0, "off"),
        _quad(5, -500.0, -500.0, 10.0, "off"),  # fully off screen: never in a tile
        _quad(6, 80.0, 10.0, 10.0, "solo"),
        _quad(7, 80.0, 80.0, 5.0, None),
        _quad(8, 10.0, 80.0, 5.0, "mixed"),
        _quad(9, 30.0, 80.0, 5.0, "mixed", kind="other"),
    ]
    index = ProjectedSelectionIndex(primitives, 200, 200)
    assert not any(index._indices_for_rect((-600.0, -600.0, -400.0, -400.0)))
    rect = (0.0, 0.0, 100.0, 100.0)
    for depth in (SelectionDepth.THROUGH, SelectionDepth.VISIBLE):
        window = index.rectangle_hits(rect, SelectionFilter(), crossing=False, depth=depth)
        assert sorted(hit.key for hit in window) == ["both", "mixed", "solo"]
        best = {hit.key: hit.primitive for hit in window}
        assert best["both"] == 1 and best["solo"] == 6 and best["mixed"] == 8
        # Only one primitive of "mixed" is accepted by the filter; the other still has to be inside.
        only_faces = SelectionFilter(kinds=frozenset({FACE}))
        assert sorted(hit.key for hit in index.rectangle_hits(rect, only_faces, crossing=False, depth=depth)) == \
            ["both", "mixed", "solo"]
        crossing = index.rectangle_hits(rect, SelectionFilter(), crossing=True, depth=depth)
        assert sorted(hit.key for hit in crossing) == ["both", "mixed", "off", "solo", "split"]
    # An owner with a primitive outside the window is not selected, whatever its touched primitives do.
    shifted = (0.0, 0.0, 35.0, 100.0)
    # "both" has one primitive inside (touched) and one straddling the edge: not selected.
    assert sorted(hit.key for hit in index.rectangle_hits(
        shifted, SelectionFilter(), crossing=False, depth=SelectionDepth.THROUGH)) == ["mixed"]
    assert sorted(hit.key for hit in index.rectangle_hits(
        (0.0, 0.0, 100.0, 100.0), SelectionFilter(kinds=frozenset({"other"})), crossing=False,
        depth=SelectionDepth.THROUGH)) == ["mixed"]


def test_crossing_queries_reuse_the_stored_bounding_boxes(monkeypatch):
    primitives = _scene(5, count=120)
    index = ProjectedSelectionIndex(primitives, 256, 256)
    rects = ((10.0, 10.0, 120.0, 90.0), (0.0, 0.0, 256.0, 256.0), (100.5, 100.5, 101.0, 101.0))
    for rect in rects:  # the stored box is the same predicate input as the computed one
        for primitive in primitives:
            assert selection._primitive_crosses_rect(primitive, rect, primitive.bbox) == \
                selection._primitive_crosses_rect(primitive, rect)
    expected = {(rect, depth): index.rectangle_hits(rect, SelectionFilter(), crossing=True, depth=depth)
                for rect in rects for depth in (SelectionDepth.THROUGH, SelectionDepth.VISIBLE)}
    assert any(expected.values())
    accesses = [0]
    original = ProjectedPrimitive.bbox

    def counting(self):
        accesses[0] += 1
        return original.fget(self)

    monkeypatch.setattr(ProjectedPrimitive, "bbox", property(counting))
    for (rect, depth), hits in expected.items():
        assert index.rectangle_hits(rect, SelectionFilter(), crossing=True, depth=depth) == hits
    assert accesses[0] == 0


def test_samples_contract_and_lazy_generator_agree():
    shapes = (
        ProjectedPrimitive(0, "polygon", ((0.0, 0.0), (4.0, 0.0), (4.0, 2.0), (0.0, 2.0)), (1.0,) * 4, None),
        ProjectedPrimitive(1, "polygon", ((0.0, 0.0), (3.0, 0.0), (0.0, 6.0)), (1.0,) * 3, None),
        ProjectedPrimitive(2, "segment", ((1.0, 2.0), (5.0, 8.0)), (1.0,) * 2, None, radius=1.0),
        ProjectedPrimitive(3, "point", ((3.0, 4.0),), (1.0,), None, radius=2.0),
    )
    rect = (0.0, 0.0, 3.0, 6.0)
    for primitive in shapes:
        samples = ProjectedSelectionIndex._samples(primitive)
        assert type(samples) is tuple
        assert list(ProjectedSelectionIndex._sample_iter(primitive)) == list(samples)
        assert list(ProjectedSelectionIndex._rectangle_sample_iter(primitive, rect)) == \
            list(ProjectedSelectionIndex._rectangle_samples(primitive, rect))
    assert ProjectedSelectionIndex._samples(shapes[3]) is shapes[3].points
    assert len(ProjectedSelectionIndex._samples(shapes[0])) == 9
    assert ProjectedSelectionIndex._samples(shapes[0])[0] == (2.0, 1.0)  # the centroid comes first
    assert ProjectedSelectionIndex._rectangle_samples(shapes[0], rect) == samples_of_polygon(shapes[0])


def samples_of_polygon(primitive):
    return ProjectedSelectionIndex._samples(primitive)


def test_plain_window_and_lasso_drags_build_only_the_centroid_sample(monkeypatch):
    primitives = _quads()
    index = Recording(primitives, 100, 100)
    yielded = [0]
    original = ProjectedSelectionIndex._sample_iter

    def counting(primitive):
        for sample in original(primitive):
            yielded[0] += 1
            yield sample

    monkeypatch.setattr(ProjectedSelectionIndex, "_sample_iter", staticmethod(counting))
    built = [0]
    monkeypatch.setattr(ProjectedSelectionIndex, "_samples",
                        staticmethod(lambda primitive: built.__setitem__(0, built[0] + 1) or ()))
    index.rounds = []
    rect = (7.0, 7.0, 50.0, 50.0)
    hits = index.rectangle_hits(rect, SelectionFilter(), crossing=False, depth=SelectionDepth.VISIBLE)
    assert len(hits) == 49
    assert yielded[0] == 49 and index.rounds == [49]  # one centroid per owner, one round
    assert built[0] == 0
    yielded[0] = 0
    index.rounds = []
    crossing = index.rectangle_hits((7.0, 7.0, 49.0, 49.0), SelectionFilter(), crossing=True,
                                    depth=SelectionDepth.VISIBLE)
    assert len(crossing) >= 49 and index.rounds[0] == len(crossing)
    assert yielded[0] == len(crossing) and len(index.rounds) == 1
    # Restore to compare both gestures with the reference routes.
    monkeypatch.undo()
    slow = ScalarIndex(primitives, 100, 100)
    assert index.rectangle_hits(rect, SelectionFilter(), crossing=False, depth=SelectionDepth.VISIBLE) == \
        slow.rectangle_hits(rect, SelectionFilter(), crossing=False, depth=SelectionDepth.VISIBLE)


def test_sample_overrides_are_still_used_by_the_gestures():
    primitives = _quads(columns=4, rows=4)
    seen = {"samples": 0, "rectangle": 0}

    class Overriding(ProjectedSelectionIndex):
        @staticmethod
        def _samples(primitive):
            seen["samples"] += 1
            return ProjectedSelectionIndex._samples(primitive)

        @staticmethod
        def _rectangle_samples(primitive, rect):
            seen["rectangle"] += 1
            return ProjectedSelectionIndex._rectangle_samples(primitive, rect)

    plain = ProjectedSelectionIndex(primitives, 100, 100)
    custom = Overriding(primitives, 100, 100)
    rect = (0.0, 0.0, 60.0, 60.0)
    lasso = ((0.0, 0.0), (60.0, 0.0), (60.0, 60.0), (0.0, 60.0))
    for crossing in (False, True):
        assert custom.rectangle_hits(rect, SelectionFilter(), crossing=crossing, depth=SelectionDepth.VISIBLE) == \
            plain.rectangle_hits(rect, SelectionFilter(), crossing=crossing, depth=SelectionDepth.VISIBLE)
    assert custom.polygon_hits(lasso, SelectionFilter(), depth=SelectionDepth.VISIBLE) == \
        plain.polygon_hits(lasso, SelectionFilter(), depth=SelectionDepth.VISIBLE)
    assert seen["rectangle"] > 0 and seen["samples"] > 0


@pytest.mark.parametrize("vertices", (8, 9, 10, 11))
def test_short_lasso_uses_the_index_exactly_and_with_fewer_distance_calls(vertices):
    primitives = _quads(columns=20, rows=20)
    index = ProjectedSelectionIndex(primitives, 140, 140)
    circle = tuple((70.0 + 50.0 * math.cos(2 * math.pi * k / vertices + 0.3),
                    70.0 + 50.0 * math.sin(2 * math.pi * k / vertices + 0.3)) for k in range(vertices))
    assert type(selection._prepare_lasso(circle)) is selection._LassoPolygon
    assert selection._prepare_lasso(circle[:7]) == circle[:7]
    assert type(selection._prepare_lasso(circle[:7])) is tuple  # still too short to index
    for depth in (SelectionDepth.THROUGH, SelectionDepth.VISIBLE):
        fast, new = _counts(lambda: index.polygon_hits(circle, SelectionFilter(), depth=depth),
                            "_point_distance_to_segment")
        slow, old = _counts(lambda: _old_hits(index, circle, SelectionFilter(), depth),
                            "_point_distance_to_segment")
        assert fast and repr(fast) == repr(slow)
        assert new["_point_distance_to_segment"] < old["_point_distance_to_segment"], (new, old)


@pytest.mark.parametrize("number", (np.float32, np.float64, np.int32))
def test_unsafe_primitives_and_points_keep_the_exact_scalar_route(number):
    lasso = tuple(_lassos()["walk"])
    prepared = selection._prepare_lasso(lasso)
    cases = [
        ("polygon", ((30.0, 30.0), (90.0, 40.0), (50.0, 100.0))),
        ("segment", ((0.0, 0.0), (250.0, 250.0))),
    ]
    for shape, points in cases:
        narrow = ProjectedPrimitive(0, shape, tuple((number(a), number(b)) for a, b in points), (1.0,) * len(points), None)
        huge = ProjectedPrimitive(1, shape, tuple((a * 1e7, b * 1e7) for a, b in points), (1.0,) * len(points), None)
        nan = ProjectedPrimitive(2, shape, ((float("nan"), 3.0),) + points[1:], (1.0,) * len(points), None)
        for primitive in (narrow, huge, nan):
            assert _outcome(lambda: selection._primitive_crosses_polygon(primitive, prepared)) == \
                _outcome(lambda: _old_crosses(primitive, lasso))
            if primitive is not narrow or number is not np.float64:
                assert prepared.crosses(primitive) is None  # never filtered, so never wrongly rejected
    for point in ((number(60), number(70)), (1e7, 5.0), (float("nan"), 5.0), (float("inf"), 5.0), (60, 70)):
        assert _outcome(lambda: selection._point_in_polygon(point, prepared)) == \
            _outcome(lambda: _old_pip(point, lasso))


# ---------------------------------------------------------------------------
# Front answers reused across distinct gestures (bounded, per index, one filter).
# ---------------------------------------------------------------------------

def _count_front_samples(monkeypatch):
    """Samples handed to the batched front query, one entry per call."""
    seen = []
    original = ProjectedSelectionIndex._front_many

    def counting(self, points, *args, **kwargs):
        seen.append(len(points))
        return original(self, points, *args, **kwargs)

    monkeypatch.setattr(ProjectedSelectionIndex, "_front_many", counting)
    return seen


def _visible(index, rect, selection_filter=None, crossing=True):
    return index.rectangle_hits(rect, selection_filter or SelectionFilter(), crossing=crossing,
                                depth=SelectionDepth.VISIBLE)


RECT_A = (9.0, 9.0, 130.0, 130.0)
RECT_B = (40.0, 40.0, 160.0, 160.0)  # overlaps A, but is not the same gesture


def test_overlapping_gestures_do_less_front_work_and_keep_the_results(monkeypatch):
    primitives = _grid(columns=20, rows=20)
    slow = ScalarIndex(primitives, 260, 260)
    expected_a, expected_b = _visible(slow, RECT_A), _visible(slow, RECT_B)
    lasso = ((12.0, 9.0), (150.0, 30.0), (130.0, 140.0), (30.0, 120.0), (5.0, 60.0))
    expected_lasso = slow.polygon_hits(lasso, SelectionFilter(), depth=SelectionDepth.VISIBLE)
    seen = _count_front_samples(monkeypatch)
    cold = ProjectedSelectionIndex(primitives, 260, 260)
    assert _visible(cold, RECT_B) == expected_b
    cold_work = sum(seen)
    assert cold_work > 0
    del seen[:]
    warm = ProjectedSelectionIndex(primitives, 260, 260)
    assert _visible(warm, RECT_A) == expected_a
    first = sum(seen)
    assert first > 0
    del seen[:]
    assert _visible(warm, RECT_B) == expected_b
    assert 0 < sum(seen) < cold_work  # shared samples were not asked again, new ones were
    assert warm._front_memo
    del seen[:]
    assert _visible(warm, RECT_B) == expected_b and _visible(warm, RECT_A) == expected_a
    assert not seen  # everything is now known
    assert _visible(warm, RECT_B, crossing=False) == _visible(slow, RECT_B, crossing=False)
    assert warm.polygon_hits(lasso, SelectionFilter(), depth=SelectionDepth.VISIBLE) == expected_lasso
    assert len(warm._front_memo) <= ProjectedSelectionIndex._FRONT_MEMO_ENTRIES == 16384


def test_memo_answers_are_the_reference_answers():
    primitives = _scene(11)
    index = ProjectedSelectionIndex(primitives, 256, 200, tile_size=8)
    filt = SelectionFilter()
    for rect in ((5.0, 7.0, 240.0, 190.0), (20.0, 20.0, 200.0, 150.0), (0.0, 0.0, 256.0, 200.0)):
        for crossing in (True, False):
            _visible(index, rect, filt, crossing)
    assert index._front_memo
    for key, front in index._front_memo.items():
        _kind_x, x, _kind_y, y = key
        assert front == index._front_reference((x, y), 0.75, filt)


def test_changed_filters_hold_one_configuration_and_keep_parity():
    primitives = _grid(columns=20, rows=20)
    fast = ProjectedSelectionIndex(primitives, 260, 260)
    slow = ScalarIndex(primitives, 260, 260)
    faces = SelectionFilter(kinds=frozenset({FACE}))
    prefixed = SelectionFilter(key_prefixes=("q1",))
    everything = SelectionFilter()
    for filt in (everything, faces, prefixed, everything, prefixed, faces, SelectionFilter(kinds=frozenset({FACE}))):
        for rect in (RECT_A, RECT_B):
            assert _visible(fast, rect, filt) == _visible(slow, rect, filt)
            assert fast._front_memo_config[:2] == (filt.kinds, filt.key_prefixes)
    # An equal filter keeps the entries; a different one drops them before it stores its own.
    fast._front_memo_state = (None, {})
    _visible(fast, RECT_A, faces)
    kept = dict(fast._front_memo)
    _visible(fast, RECT_A, SelectionFilter(kinds=frozenset({FACE})))
    assert fast._front_memo == kept
    _visible(fast, RECT_A, prefixed)
    assert fast._front_memo_config[1] == ("q1",) and fast._front_memo_config[0] == frozenset()
    assert fast._front_memo  # rebuilt for the new configuration only
    for key, front in fast._front_memo.items():
        assert front == fast._front_reference((key[1], key[3]), 0.75, prefixed)


def test_indexes_never_share_or_retain_front_answers(monkeypatch):
    primitives = _grid(columns=20, rows=20)
    first = ProjectedSelectionIndex(primitives, 260, 260)
    second = ProjectedSelectionIndex(primitives, 260, 260)
    _visible(first, RECT_A)
    assert first._front_memo and not second._front_memo and first._front_memo is not second._front_memo
    seen = _count_front_samples(monkeypatch)
    _visible(second, RECT_A)
    assert sum(seen) > 0  # the other index's answers are not used
    # A replacement index (new primitives, same shape) starts empty and answers for itself.
    moved = [ProjectedPrimitive(p.index, p.shape, tuple((x + 1.0, y) for x, y in p.points), p.depths, p.binding,
                                layer=p.layer, radius=p.radius) for p in primitives]
    replaced = ProjectedSelectionIndex(moved, 260, 260)
    assert not replaced._front_memo
    assert _visible(replaced, RECT_A) == _visible(ScalarIndex(moved, 260, 260), RECT_A)
    # The memo is tied to the primitive tuple it was filled for.
    filt = SelectionFilter()
    assert first._front_memo_for(filt) is first._front_memo and first._front_memo
    first.primitives = tuple(list(first.primitives))  # an equal but different tuple object
    assert first._front_memo_for(filt) is first._front_memo and not first._front_memo


@pytest.mark.parametrize("capacity", (1, 40, 300))
def test_front_memo_is_bounded(monkeypatch, capacity):
    monkeypatch.setattr(ProjectedSelectionIndex, "_FRONT_MEMO_ENTRIES", capacity)
    primitives = _grid(columns=20, rows=20)
    fast = ProjectedSelectionIndex(primitives, 260, 260)
    slow = ScalarIndex(primitives, 260, 260)
    for rect in (RECT_A, RECT_B, (60.0, 20.0, 200.0, 100.0), (0.0, 0.0, 260.0, 260.0)):
        for crossing in (True, False):
            assert _visible(fast, rect, crossing=crossing) == _visible(slow, rect, crossing=crossing)
            assert len(fast._front_memo) <= capacity
    # Batches that alone exceed the bound bypass the memo; smaller ones clear it when it would overflow.
    filt = SelectionFilter()
    samples = [(10.5 + 0.5 * i, 20.25) for i in range(capacity + 1)]
    needed = {selection._sample_key(p): p for p in samples}
    before = dict(fast._front_memo)
    assert fast._fronts_keyed(needed, filt) == [fast._front_reference(p, 0.75, filt) for p in samples]
    assert fast._front_memo == before
    for start in range(0, 3 * capacity, max(1, capacity // 2)):
        part = {selection._sample_key(p): p for p in ((11.5 + 0.25 * (start + i), 33.5) for i in range(capacity))}
        assert fast._fronts_keyed(part, filt) == [fast._front_reference(p, 0.75, filt) for p in part.values()]
        assert len(fast._front_memo) <= capacity


def test_unusual_samples_are_never_stored_and_answer_like_the_reference():
    index = ProjectedSelectionIndex(_grid(columns=10, rows=10), 260, 260)
    filt = SelectionFilter()
    samples = [(0.0, 5.0), (10.0, 0.0), (np.float64(10.0), 12.0), (np.float32(11.5), 12.5), (True, 9.0),
               (1e7, 3.0), (10.5, 12.5), (3, 4), (4.5, 9)]
    needed = {selection._sample_key(p): p for p in samples}
    assert len(needed) == len(samples)
    expected = [index._front_reference(p, 0.75, filt) for p in samples]
    assert index._fronts_keyed(needed, filt) == expected
    assert set(index._front_memo) == {selection._sample_key(p) for p in ((10.5, 12.5), (3, 4), (4.5, 9))}
    assert index._fronts_keyed(needed, filt) == expected  # hits plus the same unstored misses
    nan = {selection._sample_key(p): p for p in ((float("nan"), 5.0), (10.5, 12.5))}
    assert _outcome(lambda: index._fronts_keyed(nan, filt)) == \
        _outcome(lambda: [index._front_reference(p, 0.75, filt) for p in nan.values()])
    assert not selection._memoizable(selection._sample_key((float("nan"), 1.0)))
    assert not selection._memoizable(selection._sample_key((-0.0, 1.0)))
    assert not selection._memoizable(selection._sample_key((1.0, 2.0, 3.0)))
    assert selection._memoizable(selection._sample_key((1.0, -2)))


def test_empty_and_uncached_paths_do_no_front_work_or_retention(monkeypatch):
    primitives = _grid(columns=10, rows=10)
    index = ProjectedSelectionIndex(primitives, 260, 260)
    seen = _count_front_samples(monkeypatch)
    assert index._fronts_keyed({}, SelectionFilter()) == []
    assert _visible(index, (1000.0, 1000.0, 1010.0, 1010.0)) == ()
    assert not seen and not index._front_memo
    # Through queries, point queries and a missing filter never touch the memo.
    index.rectangle_hits(RECT_A, SelectionFilter(), crossing=True, depth=SelectionDepth.THROUGH)
    index.point_hits(20.0, 20.0, SelectionFilter())
    assert not index._front_memo and not seen
    assert index._fronts_keyed({selection._sample_key((20.5, 20.5)): (20.5, 20.5)}, None) == \
        [index._front_reference((20.5, 20.5))]
    assert not index._front_memo


def test_custom_filters_and_subclasses_observe_every_query():
    primitives = _grid(columns=20, rows=20)
    slow = ScalarIndex(primitives, 260, 260)

    class Custom(SelectionFilter):
        calls = 0

        def accepts(self, owner):
            type(self).calls += 1
            return super().accepts(owner)

    filt = Custom(kinds=frozenset({FACE}))
    plain = ProjectedSelectionIndex(primitives, 260, 260)
    for _ in range(2):
        assert _visible(plain, RECT_A, filt) == _visible(slow, RECT_A, filt)
    assert not plain._front_memo and plain._front_memo_config is None

    many, fronts = [], []

    class ManyOverride(ProjectedSelectionIndex):
        def _front_many(self, points, radius=0.75, selection_filter=None):
            many.append(len(points))
            return super()._front_many(points, radius, selection_filter)

    class FrontsOverride(ProjectedSelectionIndex):
        def _fronts(self, points, selection_filter):
            fronts.append(len(points))
            return super()._fronts(points, selection_filter)

    for cls, record in ((ManyOverride, many), (FrontsOverride, fronts)):
        index = cls(primitives, 260, 260)
        assert _visible(index, RECT_A) == _visible(slow, RECT_A)
        once = list(record)
        assert once and not index._front_memo
        assert _visible(index, RECT_A) == _visible(slow, RECT_A)
        assert record == once + once  # the second identical query is observed in full
    # An instance-level replacement is honoured as well.
    patched = ProjectedSelectionIndex(primitives, 260, 260)
    instance_calls = []
    patched._fronts = lambda points, selection_filter: (
        instance_calls.append(len(points)) or ProjectedSelectionIndex._fronts(patched, points, selection_filter))
    for _ in range(2):
        assert _visible(patched, RECT_A) == _visible(slow, RECT_A)
    assert instance_calls and len(instance_calls) % 2 == 0
    assert instance_calls[:len(instance_calls) // 2] == instance_calls[len(instance_calls) // 2:]
    assert not patched._front_memo


def test_query_nested_in_a_batch_cannot_poison_the_memo_of_another_filter(monkeypatch):
    node = ProjectedPrimitive(0, "point", ((6.5, 6.5),), (1.0,), PickBinding.one("n", "node"), radius=1.0)
    edge = ProjectedPrimitive(1, "point", ((6.5, 6.5),), (2.0,), PickBinding.one("e", "edge"), radius=1.0)
    index = ProjectedSelectionIndex([node, edge], 32, 32)
    slow = ScalarIndex([node, edge], 32, 32)

    def select(target, kind):
        return [hit.key for hit in _visible(target, (1.0, 1.0, 20.0, 20.0),
                                            SelectionFilter(kinds=frozenset({kind})))]

    assert select(slow, "node") == ["n"] and select(slow, "edge") == ["e"]
    original = ProjectedSelectionIndex._front_many
    started, nested = [], []

    def interrupting(self, *args, **kwargs):
        if not started:  # one interruption: a whole edge query inside the first node batch
            started.append(True)
            nested.append(select(self, "edge"))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(ProjectedSelectionIndex, "_front_many", interrupting)
    assert select(index, "node") == ["n"]
    assert nested == [["e"]]
    # The in-flight node batch filled its own dict, not the one now published for edges.
    assert select(index, "edge") == ["e"]
    assert select(index, "node") == ["n"]
    assert select(index, "edge") == ["e"]
    monkeypatch.undo()
    config, memo = index._front_memo_state
    assert config[0] == frozenset({"edge"}) and memo
    for key, front in memo.items():
        assert front == index._front_reference((key[1], key[3]), 0.75, SelectionFilter(kinds=frozenset({"edge"})))


def test_adjacent_samples_and_mixed_numeric_types_are_distinct_memo_keys():
    point = ProjectedPrimitive(0, "point", ((9.5, 6.0),), (1.0,), PickBinding.one("p", "node"), radius=0.0)
    above = math.nextafter(10.25, math.inf)  # 0.75 + one ulp away: outside the front radius
    samples = [(10.25, 6.0), (above, 6.0), (10, 6), (10.0, 6.0)]
    filt = SelectionFilter()
    for order, expected in ((samples, [0, None, 0, 0]), (samples[::-1], [0, 0, None, 0])):
        index = ProjectedSelectionIndex([point], 32, 32)
        needed = {selection._sample_key(p): p for p in order}
        assert len(needed) == 4 and all(selection._memoizable(key) for key in needed)
        assert index._front_reference(order[0], 0.75, filt) == expected[0]
        assert index._fronts_keyed(needed, filt) == expected
        assert len(index._front_memo) == 4
        assert index._fronts_keyed(needed, filt) == expected  # all four now answered by the memo
        assert index._fronts_keyed(dict(reversed(list(needed.items()))), filt) == expected[::-1]
