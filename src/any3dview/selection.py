"""Semantic selection values and projected, tile-indexed query geometry.

This module deliberately has no GUI dependency.  Backends remain responsible
for building projected primitives from their retained or compiled scenes.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field
from enum import Enum
import math
from itertools import chain, islice
from typing import Callable, Dict, FrozenSet, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np


Point2 = Tuple[float, float]
Rect = Tuple[float, float, float, float]


class SelectionDepth(str, Enum):
    """Whether a region query stops at the visible surface."""

    VISIBLE = "visible"
    THROUGH = "through"


class SelectionTool(str, Enum):
    """Shape made by a primary-button drag."""

    SINGLE = "single"
    BOX = "box"
    LASSO = "lasso"


class SelectionOperation(str, Enum):
    """How an application combines a gesture with its selection."""

    REPLACE = "replace"
    ADD = "add"
    REMOVE = "remove"
    TOGGLE = "toggle"


class SelectionGesture(str, Enum):
    CLICK = "click"
    WINDOW = "window"
    CROSSING = "crossing"
    LASSO = "lasso"


@dataclass(frozen=True)
class PickOwner:
    """One semantic object represented by a rendered primitive."""

    key: str
    kind: str = ""
    priority: int = 0
    identity: object | None = field(default=None, compare=False, hash=False, repr=False)

    def __post_init__(self) -> None:
        if not str(self.key):
            raise ValueError("a pick owner needs a non-empty key")
        object.__setattr__(self, "key", str(self.key))
        object.__setattr__(self, "kind", str(self.kind))
        object.__setattr__(self, "priority", int(self.priority))


@dataclass(frozen=True)
class PickBinding:
    """Semantic owners attached to one face, line, or marker."""

    owners: Tuple[PickOwner, ...]

    def __post_init__(self) -> None:
        cleaned = tuple(
            owner if isinstance(owner, PickOwner) else PickOwner(*owner)
            for owner in self.owners
        )
        if not cleaned:
            raise ValueError("a pick binding needs at least one owner")
        if len({owner.key for owner in cleaned}) != len(cleaned):
            raise ValueError("owner keys in one pick binding must be unique")
        object.__setattr__(self, "owners", cleaned)

    @classmethod
    def one(cls, key: str, kind: str = "", priority: int = 0) -> "PickBinding":
        return cls((PickOwner(key, kind, priority),))


@dataclass(frozen=True)
class SelectionFilter:
    """Restrict queries by semantic kind and/or stable-key prefix."""

    kinds: FrozenSet[str] = frozenset()
    key_prefixes: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "kinds", frozenset(str(value) for value in self.kinds))
        object.__setattr__(
            self, "key_prefixes", tuple(str(value) for value in self.key_prefixes)
        )

    def accepts(self, owner: PickOwner) -> bool:
        if self.kinds and owner.kind not in self.kinds:
            return False
        if self.key_prefixes and not any(
            owner.key.startswith(prefix) for prefix in self.key_prefixes
        ):
            return False
        return True


@dataclass(frozen=True)
class SelectionConfig:
    """Interaction and query policy for a commercial selection profile."""

    filter: SelectionFilter = field(default_factory=SelectionFilter)
    depth: SelectionDepth = SelectionDepth.VISIBLE
    tool: SelectionTool = SelectionTool.BOX
    directional: bool = True
    drag_threshold_px: int = 4
    click_radius_px: int = 4
    cycle_radius_px: int = 5
    cycle_timeout_ms: int = 1500
    click_on_press: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.filter, SelectionFilter):
            raise TypeError("filter must be a SelectionFilter")
        object.__setattr__(self, "depth", SelectionDepth(self.depth))
        object.__setattr__(self, "tool", SelectionTool(self.tool))
        object.__setattr__(self, "click_on_press", bool(self.click_on_press))
        for name, minimum in (
            ("drag_threshold_px", 1),
            ("click_radius_px", 0),
            ("cycle_radius_px", 0),
            ("cycle_timeout_ms", 0),
        ):
            object.__setattr__(self, name, max(minimum, int(getattr(self, name))))


@dataclass(frozen=True)
class SelectionHit:
    """One semantic owner hit by a point or region query."""

    owner: PickOwner
    primitive: int
    depth: float
    screen_distance: float = 0.0
    visible: bool = True
    item: int = -1
    identity: object | None = None

    def __post_init__(self) -> None:
        if self.identity is None:
            object.__setattr__(
                self,
                "identity",
                self.owner.identity if self.owner.identity is not None else self.owner,
            )

    @property
    def key(self) -> str:
        return self.owner.key

    @property
    def kind(self) -> str:
        return self.owner.kind


@dataclass(frozen=True)
class SelectionEvent:
    """Completed click, box, or lasso gesture."""

    gesture: SelectionGesture
    operation: SelectionOperation
    hits: Tuple[SelectionHit, ...] = ()
    candidates: Tuple[SelectionHit, ...] = ()
    start: Tuple[int, int] = (0, 0)
    end: Tuple[int, int] = (0, 0)
    points: Tuple[Tuple[int, int], ...] = ()
    cycle_index: int = 0
    cycle_total: int = 0


@dataclass(frozen=True)
class ProjectedPrimitive:
    """One projected polygon, segment, or fixed-size marker."""

    index: int
    shape: str
    points: Tuple[Point2, ...]
    depths: Tuple[float, ...]
    binding: Optional[PickBinding] = None
    layer: float = 0.0
    radius: float = 0.0
    item: int = -1

    @property
    def depth(self) -> float:
        if len(self.depths) == 1:
            return self.depths[0]
        return sum(self.depths) / max(1, len(self.depths))

    @property
    def bbox(self) -> Rect:
        pad = max(0.0, float(self.radius))
        if len(self.points) == 1:
            x, y = self.points[0]
            return x - pad, y - pad, x + pad, y + pad
        if len(self.points) == 2:
            first, second = self.points
            return (
                min(first[0], second[0]) - pad,
                min(first[1], second[1]) - pad,
                max(first[0], second[0]) + pad,
                max(first[1], second[1]) + pad,
            )
        min_x = max_x = self.points[0][0]
        min_y = max_y = self.points[0][1]
        for x, y in self.points[1:]:
            min_x = min(min_x, x)
            min_y = min(min_y, y)
            max_x = max(max_x, x)
            max_y = max(max_y, y)
        return min_x - pad, min_y - pad, max_x + pad, max_y + pad


def _rect_normalized(rect: Sequence[float]) -> Rect:
    x0, y0, x1, y1 = (float(value) for value in rect)
    return min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)


def _bbox_intersects(first: Rect, second: Rect) -> bool:
    return not (
        first[2] < second[0]
        or first[0] > second[2]
        or first[3] < second[1]
        or first[1] > second[3]
    )


def _point_in_rect(point: Point2, rect: Rect) -> bool:
    return rect[0] <= point[0] <= rect[2] and rect[1] <= point[1] <= rect[3]


def _point_distance_to_segment(point: Point2, start: Point2, end: Point2) -> float:
    px, py = point
    ax, ay = start
    bx, by = end
    dx, dy = bx - ax, by - ay
    length_squared = dx * dx + dy * dy
    if length_squared <= 1.0e-18:
        return math.hypot(px - ax, py - ay)
    parameter = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / length_squared))
    return math.hypot(px - (ax + parameter * dx), py - (ay + parameter * dy))


# A long lasso is prepared once per query (``_prepare_lasso``) so that the exact
# scalar tests below only visit the edges that can matter.  Everything skipped is
# at least ``_LASSO_MARGIN`` away, far beyond the 1e-7 edge and 1e-9 orientation
# tolerances and the rounding of float64 arithmetic at ``_LASSO_LIMIT``; the
# exact functions still decide every edge that is visited.
_LASSO_LIMIT = 1.0e6
_LASSO_MARGIN = 1.0e-3
_LASSO_MIN_VERTICES = 8
_LASSO_SLABS = 64
_PLAIN_NUMBERS = (float, int)


def _plain_box(points: Sequence[Point2]) -> Optional[Rect]:
    """Bounding box of plain, finite coordinates within the lasso limit, else None."""

    limit = _LASSO_LIMIT
    low_x = low_y = limit
    high_x = high_y = -limit
    for point in points:
        try:
            x, y = point
        except (TypeError, ValueError):
            return None
        if type(x) not in _PLAIN_NUMBERS or type(y) not in _PLAIN_NUMBERS:
            return None
        if not (-limit <= x <= limit and -limit <= y <= limit):  # also rejects NaN
            return None
        if x < low_x:
            low_x = x
        if x > high_x:
            high_x = x
        if y < low_y:
            low_y = y
        if y > high_y:
            high_y = y
    if high_x < low_x:
        return None
    return low_x, low_y, high_x, high_y


def _slab(y: float, low: float, scale: float, last: int) -> int:
    slab = int((y - low) * scale)
    return 0 if slab < 0 else last if slab > last else slab


class _LassoPolygon(tuple):
    """Lasso vertices (equal to the plain tuple) with a conservative edge index.

    ``buckets`` hold, per horizontal slab, the edges whose margin-padded
    bounding box reaches the slab: ``(x0, x1, y0, y1, start, end)`` with the
    edge oriented as in the scalar loops.  Built per query, never retained.
    """

    def near(self, x: float, y: float):
        """Edges that can affect containment of ``(x, y)``; None if unsafe."""

        if type(x) not in _PLAIN_NUMBERS or type(y) not in _PLAIN_NUMBERS:
            return None
        if not (-_LASSO_LIMIT <= x <= _LASSO_LIMIT and -_LASSO_LIMIT <= y <= _LASSO_LIMIT):
            return None
        if y < self.low - _LASSO_MARGIN or y > self.high + _LASSO_MARGIN:
            return ()
        return self.buckets[_slab(y, self.low, self.scale, self.last)]

    def edges_cross(self, start: Point2, end: Point2) -> bool:
        """Exact ``_segments_intersect`` against the edges near a segment."""

        sx0, sx1 = (start[0], end[0]) if start[0] <= end[0] else (end[0], start[0])
        sy0, sy1 = (start[1], end[1]) if start[1] <= end[1] else (end[1], start[1])
        for slab in range(
            _slab(sy0, self.low, self.scale, self.last),
            _slab(sy1, self.low, self.scale, self.last) + 1,
        ):
            for x0, x1, y0, y1, first, second in self.buckets[slab]:
                if (
                    sx1 >= x0 and sx0 <= x1 and sy1 >= y0 and sy0 <= y1
                    and _segments_intersect(start, end, first, second)
                ):
                    return True
        return False

    def crosses(self, primitive: ProjectedPrimitive) -> Optional[bool]:
        """``_primitive_crosses_polygon`` for a line or polygon; None if unsafe."""

        points = primitive.points
        box = _plain_box(points)
        if box is None:
            return None
        margin = _LASSO_MARGIN
        x0, y0, x1, y1 = box
        lx0, ly0, lx1, ly1 = self.box
        if x1 < lx0 - margin or x0 > lx1 + margin or y1 < ly0 - margin or y0 > ly1 + margin:
            return False
        if primitive.shape == "segment":
            start, end = points[0], points[1]
            return (
                _point_in_polygon(start, self)
                or _point_in_polygon(end, self)
                or self.edges_cross(start, end)
            )
        if any(_point_in_polygon(point, self) for point in points):
            return True
        ys = self.ys
        for position in range(bisect_left(ys, y0 - margin), bisect_right(ys, y1 + margin)):
            vertex = self.by_y[position]
            if x0 - margin <= vertex[0] <= x1 + margin and _point_in_polygon(vertex, points):
                return True
        return any(
            self.edges_cross(points[index - 1], points[index]) for index in range(len(points))
        )


def _prepare_lasso(polygon: Tuple[Point2, ...]) -> Tuple[Point2, ...]:
    """``polygon`` with a slab index, or unchanged when it is short or unsafe.

    Only plain finite coordinates within ``_LASSO_LIMIT`` are indexed.  The
    number of bucket entries is bounded by ``16 * len(polygon)``: wide edges
    make the slabs coarser, down to a single slab.
    """

    count = len(polygon)
    box = _plain_box(polygon) if count >= _LASSO_MIN_VERTICES else None
    if box is None:
        return polygon
    margin = _LASSO_MARGIN
    low, high = box[1], box[3]
    edges = []
    previous = polygon[-1]
    for current in polygon:
        edges.append((
            min(previous[0], current[0]) - margin, max(previous[0], current[0]) + margin,
            min(previous[1], current[1]) - margin, max(previous[1], current[1]) + margin,
            previous, current,
        ))
        previous = current
    height = high - low
    slabs = min(_LASSO_SLABS, count // 2) if height >= margin else 1
    while True:
        last = slabs - 1
        scale = slabs / height if slabs > 1 else 0.0
        # Count first, stopping as soon as the bound is exceeded, so that no
        # bucket entry beyond ``16 * count`` is ever allocated.
        spans = []
        entries = 0
        for edge in edges:
            first = _slab(edge[2], low, scale, last)
            final = _slab(edge[3], low, scale, last)
            entries += final - first + 1
            if slabs > 1 and entries > 16 * count:
                break
            spans.append((first, final))
        if slabs > 1 and entries > 16 * count:
            slabs //= 2
            continue
        buckets: List[list] = [[] for _ in range(slabs)]
        for edge, (first, final) in zip(edges, spans):
            for slab in range(first, final + 1):
                buckets[slab].append(edge)
        break
    prepared = _LassoPolygon(polygon)
    prepared.box, prepared.low, prepared.high = box, low, high
    prepared.scale, prepared.last, prepared.buckets = scale, last, buckets
    prepared.by_y = sorted(polygon, key=lambda vertex: vertex[1])
    prepared.ys = [vertex[1] for vertex in prepared.by_y]
    return prepared


def _point_in_polygon(point: Point2, polygon: Sequence[Point2]) -> bool:
    """Even/odd containment with boundary points treated as inside."""

    if len(polygon) < 3:
        return False
    x, y = point
    if type(polygon) is _LassoPolygon:
        near = polygon.near(x, y)
        if near is not None:
            # Edges left of the point or not reaching its row neither touch
            # it (1e-7) nor toggle the parity; the rest run the exact loop.
            inside = False
            for _left, right, top, bottom, previous, current in near:
                if right < x or y < top or y > bottom:
                    continue
                if _point_distance_to_segment(point, previous, current) <= 1.0e-7:
                    return True
                x1, y1 = previous
                x2, y2 = current
                if (y1 > y) != (y2 > y):
                    crossing_x = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
                    if crossing_x >= x:
                        inside = not inside
            return inside
    inside = False
    previous = polygon[-1]
    for current in polygon:
        if _point_distance_to_segment(point, previous, current) <= 1.0e-7:
            return True
        x1, y1 = previous
        x2, y2 = current
        if (y1 > y) != (y2 > y):
            crossing_x = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if crossing_x >= x:
                inside = not inside
        previous = current
    return inside


def _orientation(a: Point2, b: Point2, c: Point2) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _segments_intersect(a: Point2, b: Point2, c: Point2, d: Point2) -> bool:
    o1 = _orientation(a, b, c)
    o2 = _orientation(a, b, d)
    o3 = _orientation(c, d, a)
    o4 = _orientation(c, d, b)
    epsilon = 1.0e-9
    if ((o1 > epsilon and o2 < -epsilon) or (o1 < -epsilon and o2 > epsilon)) and (
        (o3 > epsilon and o4 < -epsilon) or (o3 < -epsilon and o4 > epsilon)
    ):
        return True
    if abs(o1) <= epsilon and _point_distance_to_segment(c, a, b) <= epsilon:
        return True
    if abs(o2) <= epsilon and _point_distance_to_segment(d, a, b) <= epsilon:
        return True
    if abs(o3) <= epsilon and _point_distance_to_segment(a, c, d) <= epsilon:
        return True
    if abs(o4) <= epsilon and _point_distance_to_segment(b, c, d) <= epsilon:
        return True
    return False


def _segment_intersects_rect(start: Point2, end: Point2, rect: Rect) -> bool:
    if _point_in_rect(start, rect) or _point_in_rect(end, rect):
        return True
    x0, y0, x1, y1 = rect
    corners = ((x0, y0), (x1, y0), (x1, y1), (x0, y1))
    return any(
        _segments_intersect(start, end, corners[index], corners[(index + 1) % 4])
        for index in range(4)
    )


def _primitive_distance(primitive: ProjectedPrimitive, point: Point2) -> float:
    if primitive.shape == "point":
        distance = math.hypot(
            point[0] - primitive.points[0][0],
            point[1] - primitive.points[0][1],
        )
        return max(0.0, distance - primitive.radius)
    if primitive.shape == "segment":
        return max(
            0.0,
            _point_distance_to_segment(point, primitive.points[0], primitive.points[1])
            - primitive.radius,
        )
    if _point_in_polygon(point, primitive.points):
        return 0.0
    return min(
        _point_distance_to_segment(
            point, primitive.points[index - 1], primitive.points[index]
        )
        for index in range(len(primitive.points))
    )


def _primitive_crosses_rect(
    primitive: ProjectedPrimitive, rect: Rect, bbox: Optional[Rect] = None
) -> bool:
    """``bbox`` may be the primitive's already computed ``primitive.bbox``."""
    if primitive.shape == "point":
        return _point_in_rect(primitive.points[0], (
            rect[0] - primitive.radius,
            rect[1] - primitive.radius,
            rect[2] + primitive.radius,
            rect[3] + primitive.radius,
        ))
    if not _bbox_intersects(primitive.bbox if bbox is None else bbox, rect):
        return False
    if primitive.shape == "segment":
        return _segment_intersects_rect(primitive.points[0], primitive.points[1], rect)
    if any(_point_in_rect(point, rect) for point in primitive.points):
        return True
    x0, y0, x1, y1 = rect
    corners = ((x0, y0), (x1, y0), (x1, y1), (x0, y1))
    if any(_point_in_polygon(corner, primitive.points) for corner in corners):
        return True
    return any(
        _segment_intersects_rect(
            primitive.points[index - 1], primitive.points[index], rect
        )
        for index in range(len(primitive.points))
    )


def _primitive_inside_rect(primitive: ProjectedPrimitive, rect: Rect) -> bool:
    pad = primitive.radius if primitive.shape == "point" else 0.0
    inner = (rect[0] + pad, rect[1] + pad, rect[2] - pad, rect[3] - pad)
    if inner[0] > inner[2] or inner[1] > inner[3]:
        return False
    return all(_point_in_rect(point, inner) for point in primitive.points)


def _primitive_crosses_polygon(
    primitive: ProjectedPrimitive, polygon: Sequence[Point2]
) -> bool:
    if len(polygon) < 3:
        return False
    if primitive.shape == "point":
        return _point_in_polygon(primitive.points[0], polygon)
    if type(polygon) is _LassoPolygon:
        fast = polygon.crosses(primitive)
        if fast is not None:
            return fast

    def segment_crosses(start: Point2, end: Point2) -> bool:
        return (
            _point_in_polygon(start, polygon)
            or _point_in_polygon(end, polygon)
            or any(
                _segments_intersect(
                    start, end, polygon[index - 1], polygon[index]
                )
                for index in range(len(polygon))
            )
        )

    if primitive.shape == "segment":
        return segment_crosses(primitive.points[0], primitive.points[1])
    if any(_point_in_polygon(point, polygon) for point in primitive.points):
        return True
    if any(_point_in_polygon(point, primitive.points) for point in polygon):
        return True
    return any(
        segment_crosses(primitive.points[index - 1], primitive.points[index])
        for index in range(len(primitive.points))
    )


def _float_exact(value: object) -> bool:
    """True when ``value`` is a plain Python number exact in float64.

    The screened front query runs only on plain Python floats and integers
    up to 2**53: their scalar arithmetic and comparisons are the float64
    arithmetic the vectorised screen uses.  Any other numeric type (numpy
    scalars of any precision, bools, decimals) keeps the scalar query.
    """
    kind = type(value)
    if kind is float:
        return True
    if kind is int:
        return -(2 ** 53) <= value <= 2 ** 53
    return False


def _plain_key(value: object) -> bool:
    """True for a plain, non-NaN Python float or int ordering key component."""
    kind = type(value)
    return kind is int or (kind is float and value == value)


def _sample_key(sample: Point2) -> Tuple[object, ...]:
    """Cache key that also distinguishes the numeric types of a sample."""
    if len(sample) == 2:
        x, y = sample
        return (type(x), x, type(y), y)
    return tuple((type(value), value) for value in sample)


_ABSENT = object()
# Front-query methods whose override (on the class or the instance) keeps every
# visibility sample going through the override: the cross-gesture memo is then off.
_FRONT_HOOKS = (
    "_fronts", "_front_primitive_at", "_front_many", "_front_block", "_front_scan",
    "_front_reference", "_front_geometry", "_tile_csr", "_opaque", "_rank",
    "_front_exact_only", "_indices_for_rect",
)


def _memoizable(key: Tuple[object, ...]) -> bool:
    """True for a :func:`_sample_key` of plain, finite, nonzero int/float pixels.

    Zero is excluded so that ``0.0`` and ``-0.0`` (equal keys) are never merged,
    and NaN fails the comparisons.  Numpy scalars and other types never match.
    """
    if len(key) != 4:
        return False
    kind_x, x, kind_y, y = key
    return (
        (kind_x is float or kind_x is int)
        and (kind_y is float or kind_y is int)
        and 0.0 < abs(x) <= 1.0e6
        and 0.0 < abs(y) <= 1.0e6
    )


class ProjectedSelectionIndex:
    """Spatial index and deterministic screen-space selection queries."""

    def __init__(
        self,
        primitives: Iterable[ProjectedPrimitive],
        width: int,
        height: int,
        *,
        tile_size: int = 16,
    ) -> None:
        self.primitives = tuple(primitives)
        self.width = max(1, int(width))
        self.height = max(1, int(height))
        self.tile_size = max(8, int(tile_size))
        self._tiles: Dict[Tuple[int, int], List[int]] = {}
        self._global: List[int] = []
        self._owners: Dict[str, List[int]] = {}
        self._owner_values: Dict[str, PickOwner] = {}
        self._bboxes: List[Rect] = []
        self._build()
        # Projected primitives are immutable for this index. Reuse their
        # deterministic occlusion order across all visibility sample pixels.
        self._front_keys = tuple((p.depth, -p.layer, -index)
                                 for index, p in enumerate(self.primitives))
        # Visibility samples are answered by screened, batched front queries
        # (see ``_front_many``); their caches live and die with this index.
        self._bbox_array = np.asarray(self._bboxes, dtype=np.float64).reshape((-1, 4))
        self._front_exact: Optional[bool] = None
        self._front_rank: Optional[np.ndarray] = None
        self._front_order: Optional[np.ndarray] = None
        # ``None``: not built yet; ``()``: the tile table is not retainable
        # (see ``_tile_csr``); otherwise the tile arrays.
        self._front_csr: Optional[Tuple[np.ndarray, ...]] = None
        self._front_triangles: Optional[Tuple[np.ndarray, ...]] = None
        self._front_opaque: Dict[object, np.ndarray] = {}
        # The retained candidate arrays (the tile table, by name) and their
        # cost in candidate-id units, bounded by ``_FRONT_CACHE_IDS``.
        self._front_fine: Dict[str, np.ndarray] = {}
        self._front_retained = 0
        # Cross-gesture memo of front answers (radius 0.75) for one exact
        # built-in filter configuration; see ``_fronts_keyed``.
        # The configuration and the dict filled under it are one published
        # state, ``(config, memo)``; a changed configuration replaces the whole
        # tuple and never reconfigures a dict that a batch may still hold.
        self._front_memo_state: Tuple[
            Optional[Tuple[object, ...]], Dict[Tuple[object, ...], Optional[int]]
        ] = (None, {})

    @property
    def _front_memo(self) -> Dict[Tuple[object, ...], Optional[int]]:
        """The currently published memo dict (read-only view of the state)."""
        return self._front_memo_state[1]

    @property
    def _front_memo_config(self) -> Optional[Tuple[object, ...]]:
        """The configuration the published memo was created for."""
        return self._front_memo_state[0]

    def _build(self) -> None:
        max_x = max(0, (self.width - 1) // self.tile_size)
        max_y = max(0, (self.height - 1) // self.tile_size)
        for index, primitive in enumerate(self.primitives):
            if primitive.binding is not None:
                for owner in primitive.binding.owners:
                    self._owners.setdefault(owner.key, []).append(index)
                    current = self._owner_values.get(owner.key)
                    if current is None or owner.priority > current.priority:
                        self._owner_values[owner.key] = owner
            x0, y0, x1, y1 = bbox = primitive.bbox
            self._bboxes.append(bbox)
            if x1 < 0 or y1 < 0 or x0 > self.width or y0 > self.height:
                continue
            low_x = max(0, min(max_x, math.floor(x0 / self.tile_size)))
            high_x = max(0, min(max_x, math.floor(x1 / self.tile_size)))
            low_y = max(0, min(max_y, math.floor(y0 / self.tile_size)))
            high_y = max(0, min(max_y, math.floor(y1 / self.tile_size)))
            cell_total = (high_x - low_x + 1) * (high_y - low_y + 1)
            if cell_total > 256:
                self._global.append(index)
                continue
            for cell_y in range(low_y, high_y + 1):
                for cell_x in range(low_x, high_x + 1):
                    self._tiles.setdefault((cell_x, cell_y), []).append(index)

    def _tile_range(self, rect: Rect):
        x0, y0, x1, y1 = _rect_normalized(rect)
        if x1 < 0 or y1 < 0 or x0 > self.width or y0 > self.height:
            return None
        max_x = max(0, (self.width - 1) // self.tile_size)
        max_y = max(0, (self.height - 1) // self.tile_size)
        low_x = max(0, min(max_x, math.floor(x0 / self.tile_size)))
        high_x = max(0, min(max_x, math.floor(x1 / self.tile_size)))
        low_y = max(0, min(max_y, math.floor(y0 / self.tile_size)))
        high_y = max(0, min(max_y, math.floor(y1 / self.tile_size)))
        return low_x, high_x, low_y, high_y

    def _indices_for_rect(self, rect: Rect) -> List[int]:
        cells = self._tile_range(rect)
        if cells is None:
            return []
        low_x, high_x, low_y, high_y = cells
        found = set(self._global)
        for cell_y in range(low_y, high_y + 1):
            for cell_x in range(low_x, high_x + 1):
                found.update(self._tiles.get((cell_x, cell_y), ()))
        return sorted(found)

    # Screening only ever drops a primitive that the exact scalar test would
    # also reject.  The half-plane screen is applied to pixels and triangles
    # within this coordinate range, where the rounding of both the screen
    # and the scalar test is orders of magnitude below the margins used.
    _SCREEN_LIMIT = 1.0e6
    # Candidate ids (8 bytes each) the retained tile arrays may hold; a tile
    # table that would cost more is not built and samples take the scalar query.
    _FRONT_CACHE_IDS = 4_000_000
    # Overhead of one retained array, in candidate-id units.
    _FRONT_ENTRY_COST = 32
    # Tile grids with more cells than this keep the scalar query, so that tile
    # ids and the visit products below stay far inside int64.
    _FRONT_GRID_CELLS = 1 << 31
    # Most (sample, primitive) pairs or tile visits expanded at once; larger
    # batches are halved, and a single sample above it takes the scalar query.
    _FRONT_BLOCK = 1 << 19
    # Distinct selection filters whose opacity masks are retained.
    _FRONT_FILTER_MASKS = 8
    # Most visibility samples whose front answers are remembered across queries.
    _FRONT_MEMO_ENTRIES = 16384

    def _front_exact_only(self) -> bool:
        """True when screened queries cannot reproduce the scalar order.

        Depth and layer keys must be plain, non-NaN Python numbers so that
        one global order equals every per-tile sort (NaN or numpy scalars can
        make comparisons unordered or non-transitive), and box coordinates
        must be plain Python numbers exact in float64.  Other indexes keep
        the scalar query.
        """
        exact = self._front_exact
        if exact is None:
            exact = not all(
                _plain_key(key[0]) and _plain_key(key[1]) for key in self._front_keys
            ) or any(
                not _float_exact(value) for box in self._bboxes for value in box
            )
            self._front_exact = exact
        return exact

    def _rank(self) -> np.ndarray:
        """Position of every primitive in the deterministic front-to-back order."""
        rank = self._front_rank
        if rank is None:
            order = np.asarray(
                sorted(range(len(self.primitives)), key=self._front_keys.__getitem__),
                dtype=np.int64,
            )
            rank = np.empty(len(order), dtype=np.int64)
            rank[order] = np.arange(len(order), dtype=np.int64)
            self._front_order = order
            self._front_rank = rank
        return rank

    def _front_geometry(self) -> Tuple[np.ndarray, ...]:
        """Screening data of every primitive.

        Returns ``(screenable, origin, edge, length, scale)``.  ``screenable``
        marks counter-clockwise-normalised, clearly non-degenerate triangles
        inside the screening range; their edge origins, edge vectors, edge
        lengths and coordinate scale feed the conservative half-plane test.
        """
        geometry = self._front_triangles
        if geometry is None:
            count = len(self.primitives)
            corners = np.zeros((count, 3, 2), dtype=np.float64)
            screenable = np.zeros(count, dtype=bool)
            for index, primitive in enumerate(self.primitives):
                points = primitive.points
                if primitive.shape == "polygon" and len(points) == 3 and all(
                    _float_exact(value) for point in points for value in point
                ):
                    corners[index] = points
                    screenable[index] = True
            with np.errstate(all="ignore"):
                scale = np.max(np.abs(corners), axis=(1, 2))
                edge = np.roll(corners, -1, axis=1) - corners
                length = np.sqrt(np.einsum("tij,tij->ti", edge, edge))
                area = edge[:, 0, 0] * edge[:, 1, 1] - edge[:, 0, 1] * edge[:, 1, 0]
                # The area estimate's rounding is far below this bound, so a
                # screened triangle's orientation is certain.
                bound = 1.0e-9 * (length[:, 0] * length[:, 1] + scale * (length[:, 0] + length[:, 1])) + 1.0e-9
                screenable &= (
                    np.isfinite(area)
                    & (np.abs(area) > bound)
                    & (scale <= self._SCREEN_LIMIT)
                )
                flip = area < 0.0
                corners[flip] = corners[flip][:, ::-1]
                edge = np.roll(corners, -1, axis=1) - corners
                length = np.sqrt(np.einsum("tij,tij->ti", edge, edge))
            geometry = (screenable, corners, edge, length, scale)
            self._front_triangles = geometry
        return geometry

    def _opaque(self, selection_filter: Optional[SelectionFilter]) -> np.ndarray:
        """Primitives that can answer a front query under ``selection_filter``.

        Under a filter, point and line primitives whose owners the filter
        rejects are transparent: the scalar scan skips them unconditionally,
        so leaving them out cannot change its answer.
        """
        mask = self._front_opaque.get(selection_filter)
        if mask is None:
            if len(self._front_opaque) >= self._FRONT_FILTER_MASKS:
                # One boolean per primitive and filter: keep only a few.
                self._front_opaque.clear()
            if selection_filter is None:
                mask = np.ones(len(self.primitives), dtype=bool)
            else:
                mask = np.fromiter(
                    (
                        primitive.shape == "polygon"
                        or (
                            primitive.binding is not None
                            and any(selection_filter.accepts(owner) for owner in primitive.binding.owners)
                        )
                        for primitive in self.primitives
                    ),
                    dtype=bool,
                    count=len(self.primitives),
                )
            self._front_opaque[selection_filter] = mask
        return mask

    def _tile_csr(self) -> Optional[Tuple[np.ndarray, ...]]:
        """Tile lists as arrays: ``(tile ids, offsets, members, globals)``.

        A tile id is ``tile_y * columns + tile_x``; ids are sorted so tiles
        are found by binary search, and empty tiles are simply absent.  The
        arrays are retained in ``_front_fine`` and counted in
        ``_front_retained``.  Their cost is computed from the tile lists
        before anything is allocated: a table above ``_FRONT_CACHE_IDS``
        candidate ids, or on a grid of more than ``_FRONT_GRID_CELLS`` tiles,
        is never built and this returns ``None``.
        """
        csr = self._front_csr
        if csr is None:
            tiles = self._tiles
            columns = max(0, (self.width - 1) // self.tile_size) + 1
            cells = columns * (max(0, (self.height - 1) // self.tile_size) + 1)
            cost = (sum(map(len, tiles.values())) + 2 * len(tiles) + 1 + len(self._global)
                    + 4 * self._FRONT_ENTRY_COST)
            if cells > self._FRONT_GRID_CELLS or cost > self._FRONT_CACHE_IDS:
                csr = ()
            else:
                keys = list(tiles)
                ids = np.fromiter((y * columns + x for x, y in keys), np.int64, len(keys))
                order = np.argsort(ids, kind="stable")
                sizes = np.fromiter((len(tiles[key]) for key in keys), np.int64, len(keys))[order]
                offsets = np.zeros(len(keys) + 1, dtype=np.int64)
                np.cumsum(sizes, out=offsets[1:])
                members = np.fromiter(
                    chain.from_iterable(tiles[keys[i]] for i in order.tolist()),
                    np.int64, int(offsets[-1]),
                )
                csr = (ids[order], offsets, members, np.asarray(self._global, dtype=np.int64))
                self._front_fine = dict(zip(("ids", "offsets", "members", "globals"), csr))
                self._front_retained = sum(
                    len(array) + self._FRONT_ENTRY_COST for array in csr
                )
            self._front_csr = csr
        return csr or None

    def _front_reference(
        self,
        point: Point2,
        radius: float = 0.75,
        selection_filter: Optional[SelectionFilter] = None,
    ) -> Optional[int]:
        """The unscreened scalar front query: all tile candidates, sorted."""
        rect = (point[0] - radius, point[1] - radius, point[0] + radius, point[1] + radius)
        candidates = sorted(self._indices_for_rect(rect), key=self._front_keys.__getitem__)
        for index in candidates:
            primitive = self.primitives[index]
            x0, y0, x1, y1 = self._bboxes[index]
            if point[0] < x0-radius or point[0] > x1+radius or point[1] < y0-radius or point[1] > y1+radius:
                continue
            if selection_filter is not None and primitive.shape != "polygon":
                binding = primitive.binding
                if binding is None or not any(selection_filter.accepts(owner) for owner in binding.owners):
                    continue
            if _primitive_distance(primitive, point) <= radius:
                return index
        return None

    def _front_many(
        self,
        points: Sequence[Point2],
        radius: float = 0.75,
        selection_filter: Optional[SelectionFilter] = None,
    ) -> List[Optional[int]]:
        """Front primitive at each point, as :meth:`_front_reference` defines it.

        All on-screen samples are answered together.  Each sample's candidates
        are, as in the scalar query, the global list plus the members of the
        tiles its box touches; they are expanded ragged for a whole block of
        samples (:meth:`_front_block`).  A vectorised bounding-box test (the
        scalar test's exact complement) and a conservative triangle
        half-plane test screen candidates out, the survivors are ordered
        front to back, and the exact scalar test visits them in that order.
        A sample is answered by the first survivor that passes; every
        candidate before it was screened out or failed the exact test, so the
        answer is the scalar query's.  Samples the batch cannot treat
        identically (other numeric types, non-finite boxes, or more work than
        one block) take the scalar query itself, as does every sample when the
        tile table is not retainable (:meth:`_tile_csr`).
        """
        results: List[Optional[int]] = [None] * len(points)
        if self._front_exact_only() or type(radius) is not float or self._tile_csr() is None:
            return [self._front_reference(point, radius, selection_filter) for point in points]
        rows: List[int] = []
        for position, point in enumerate(points):
            if _float_exact(point[0]) and _float_exact(point[1]):
                rows.append(position)
            else:
                results[position] = self._front_reference(point, radius, selection_filter)
        if not rows:
            return results
        xy = np.array([(points[position][0], points[position][1]) for position in rows],
                      dtype=np.float64)
        with np.errstate(all="ignore"):
            first, second = xy - radius, xy + radius
            low, high = np.minimum(first, second), np.maximum(first, second)
        finite = np.isfinite(low).all(axis=1) & np.isfinite(high).all(axis=1)
        for local in np.flatnonzero(~finite).tolist():
            results[rows[local]] = self._front_reference(points[rows[local]], radius, selection_filter)
        # Same off-screen rule and tile clamping as ``_tile_range``.
        off = (high[:, 0] < 0) | (high[:, 1] < 0) | (low[:, 0] > self.width) | (low[:, 1] > self.height)
        live = np.flatnonzero(finite & ~off)
        if len(live):
            tile = self.tile_size
            last = np.maximum(0, np.array([(self.width - 1) // tile, (self.height - 1) // tile]))
            self._front_block(
                points,
                np.asarray(rows, dtype=np.int64)[live],
                xy[live],
                np.clip(np.floor(low[live] / tile), 0, last).astype(np.int64),
                np.clip(np.floor(high[live] / tile), 0, last).astype(np.int64),
                radius,
                selection_filter,
                results,
            )
        return results

    def _front_block(
        self,
        points: Sequence[Point2],
        rows: np.ndarray,
        xy: np.ndarray,
        low_tile: np.ndarray,
        high_tile: np.ndarray,
        radius: float,
        selection_filter: Optional[SelectionFilter],
        results: List[Optional[int]],
    ) -> None:
        """Answer on-screen samples ``rows`` (positions in ``points``) in one ragged batch.

        ``xy`` holds their coordinates and ``low_tile``/``high_tile`` their
        clamped tile ranges.  A block that would expand to more than
        ``_FRONT_BLOCK`` tile visits or candidate pairs is halved; a single
        sample that is still too large takes the scalar query.
        """
        count = len(rows)
        ids, offsets, members, globals_ = self._tile_csr()
        span = high_tile - low_tile + 1
        visits = span[:, 0] * span[:, 1]
        total = int(visits.sum())
        sizes = None
        if total <= self._FRONT_BLOCK:
            owner = np.repeat(np.arange(count, dtype=np.int64), visits)
            step = np.arange(total, dtype=np.int64) - np.repeat(np.cumsum(visits) - visits, visits)
            columns = max(0, (self.width - 1) // self.tile_size) + 1
            tile = (
                (low_tile[owner, 1] + step // span[owner, 0]) * columns
                + low_tile[owner, 0] + step % span[owner, 0]
            )
            if len(ids):
                at = np.minimum(np.searchsorted(ids, tile), len(ids) - 1)
                sizes = np.where(ids[at] == tile, offsets[at + 1] - offsets[at], 0)
            else:
                at = np.zeros(total, dtype=np.int64)
                sizes = np.zeros(total, dtype=np.int64)
        if sizes is None or int(sizes.sum()) + count * len(globals_) > self._FRONT_BLOCK:
            if count == 1:
                position = int(rows[0])
                results[position] = self._front_reference(points[position], radius, selection_filter)
                return
            half = count // 2
            for part in (slice(0, half), slice(half, count)):
                self._front_block(points, rows[part], xy[part], low_tile[part], high_tile[part],
                                  radius, selection_filter, results)
            return
        # Candidate pairs (sample, primitive): tile members, then globals.
        used = int(sizes.sum())
        first = np.cumsum(sizes) - sizes
        sample = np.concatenate((
            np.repeat(owner, sizes),
            np.repeat(np.arange(count, dtype=np.int64), len(globals_)),
        ))
        prim = np.concatenate((
            members[np.repeat(offsets[at] - first, sizes) + np.arange(used, dtype=np.int64)],
            np.tile(globals_, count),
        ))
        del owner, step, tile, at, sizes, first
        x = xy[sample, 0]
        y = xy[sample, 1]
        boxes = self._bbox_array
        with np.errstate(all="ignore"):
            # Scalar rejection was ``x < x0-r or x > x1+r or y < y0-r or
            # y > y1+r``; keep exactly its complement (NaN-safe), and only
            # primitives the filter does not make transparent.  One box
            # column at a time keeps the temporaries one array per pair.
            keep = self._opaque(selection_filter)[prim]
            keep &= ~(x < boxes[prim, 0] - radius)
            keep &= ~(x > boxes[prim, 2] + radius)
            keep &= ~(y < boxes[prim, 1] - radius)
            keep &= ~(y > boxes[prim, 3] + radius)
        del x, y
        # One sorted, de-duplicated key per pair: sample, then front-to-back rank.
        rank = self._rank()
        stride = max(1, len(rank))
        key = np.unique(sample[keep] * stride + rank[prim[keep]])
        del sample, prim, keep
        sample = key // stride
        prim = self._front_order[key % stride]
        del key
        screenable, origin, edge, length, scale = self._front_geometry()
        if radius >= 0.0 and len(prim):
            triangle = screenable[prim]
            if triangle.any():
                # A pixel farther than ``radius`` outside an edge line of a
                # triangle is farther than ``radius`` from the triangle.  The
                # margins (relative to the radius and to the coordinate
                # scale) are orders of magnitude above the rounding of this
                # estimate and of the exact scalar test inside the screening
                # range, so only primitives the exact test rejects are dropped.
                # Only screenable triangle pairs are evaluated, edge by edge.
                px = xy[sample, 0]
                py = xy[sample, 1]
                pixel_scale = np.maximum(np.abs(px), np.abs(py))
                active = np.flatnonzero(triangle & (pixel_scale <= self._SCREEN_LIMIT))
                if len(active):
                    tri = prim[active]
                    ax, ay = px[active], py[active]
                    with np.errstate(all="ignore"):
                        margin = radius * (1.0 + 1.0e-6) + 1.0e-6 + 1.0e-9 * (scale[tri] + pixel_scale[active])
                        outside = np.zeros(len(active), dtype=bool)
                        for corner in range(3):
                            cross = (
                                edge[tri, corner, 0] * (ay - origin[tri, corner, 1])
                                - edge[tri, corner, 1] * (ax - origin[tri, corner, 0])
                            )
                            outside |= cross < -margin * length[tri, corner]
                    survive = np.ones(len(prim), dtype=bool)
                    survive[active[outside]] = False
                    sample = sample[survive]
                    prim = prim[survive]
        counts = np.bincount(sample, minlength=count).tolist()
        flat = prim.tolist()
        positions = rows.tolist()
        offset = 0
        for position, number in zip(positions, counts):
            if number:
                results[position] = self._front_scan(
                    points[position], flat[offset:offset + number], radius, selection_filter
                )
                offset += number

    def _front_scan(
        self,
        point: Point2,
        candidates: Iterable[int],
        radius: float,
        selection_filter: Optional[SelectionFilter],
    ) -> Optional[int]:
        """First candidate, in the given order, within ``radius`` of ``point``."""
        for index in candidates:
            primitive = self.primitives[index]
            # Filtered point/line annotations are transparent; surfaces remain
            # occluders even when their owners do not match the selection filter.
            if selection_filter is not None and primitive.shape != "polygon":
                binding = primitive.binding
                if binding is None or not any(selection_filter.accepts(owner) for owner in binding.owners):
                    continue
            if _primitive_distance(primitive, point) <= radius:
                return index
        return None

    def _front_primitive_at(
        self,
        point: Point2,
        radius: float = 0.75,
        selection_filter: Optional[SelectionFilter] = None,
    ) -> Optional[int]:
        # The answer is the first primitive, in the deterministic
        # front-to-back order, whose exact distance to the pixel is within
        # ``radius``; farther primitives cannot change it.
        return self._front_many((point,), radius, selection_filter)[0]

    def _fronts(
        self, points: Sequence[Point2], selection_filter: SelectionFilter
    ) -> List[Optional[int]]:
        """Front primitives for visibility samples.

        A subclass that redefines :meth:`_front_primitive_at` (a reference
        implementation, for instance) keeps its own definition per point.
        """
        if type(self)._front_primitive_at is not ProjectedSelectionIndex._front_primitive_at:
            return [
                self._front_primitive_at(point, selection_filter=selection_filter)
                for point in points
            ]
        return self._front_many(points, selection_filter=selection_filter)

    def _front_memo_for(
        self, selection_filter: Optional[SelectionFilter]
    ) -> Optional[Dict[Tuple[object, ...], Optional[int]]]:
        """The memo for ``selection_filter``, or None when memoising is unsafe.

        Only an exact built-in :class:`SelectionFilter` of plain strings, on an
        index whose front methods are all the base ones, is memoised.  The memo
        holds one filter configuration for one primitive tuple and canvas: any
        other configuration, or a replaced primitive tuple, publishes a new
        empty dict.  A returned dict is never cleared for another
        configuration, so a batch that captured it keeps filling only its own.
        """
        if type(selection_filter) is not SelectionFilter:
            return None
        kinds, prefixes = selection_filter.kinds, selection_filter.key_prefixes
        if type(kinds) is not frozenset or type(prefixes) is not tuple:
            return None
        if any(type(value) is not str for value in kinds) or any(
            type(value) is not str for value in prefixes
        ):
            return None
        own, cls = self.__dict__, type(self)
        for name in _FRONT_HOOKS:
            if name in own or getattr(cls, name) is not getattr(ProjectedSelectionIndex, name):
                return None
        state = self._front_memo_state
        config = state[0]
        if (
            config is None
            or config[0] != kinds
            or config[1] != prefixes
            or config[2] is not self.primitives
            or config[3:] != (self.width, self.height, self.tile_size)
        ):
            state = (
                (kinds, prefixes, self.primitives, self.width, self.height, self.tile_size),
                {},
            )
            self._front_memo_state = state
        return state[1]

    def _fronts_keyed(
        self, needed: Dict[Tuple[object, ...], Point2], selection_filter: SelectionFilter
    ) -> List[Optional[int]]:
        """:meth:`_fronts` of ``needed.values()``, reusing earlier answers.

        ``needed`` maps :func:`_sample_key` keys to their samples.  Answers for
        plain pixels are remembered (at most ``_FRONT_MEMO_ENTRIES``) and only
        unseen samples reach :meth:`_fronts`, whose answers for a sample do not
        depend on the rest of its batch.  Everything else, including every
        override or custom filter, goes straight to :meth:`_fronts`.  The memo
        dict is captured once: a query nested in :meth:`_fronts` for another
        filter publishes a new dict, and this batch's answers land in its own.
        """
        samples = list(needed.values())
        memo = self._front_memo_for(selection_filter)
        if memo is None or len(samples) > self._FRONT_MEMO_ENTRIES:
            return self._fronts(samples, selection_filter)
        if not samples:
            return []
        get = memo.get
        results = [get(key, _ABSENT) for key in needed]
        missing = [position for position, front in enumerate(results) if front is _ABSENT]
        if missing:
            fresh = self._fronts([samples[position] for position in missing], selection_filter)
            keys = list(needed)
            stored = []
            for position, front in zip(missing, fresh):
                results[position] = front
                if _memoizable(keys[position]):
                    stored.append((keys[position], front))
            if stored:
                if len(memo) + len(stored) > self._FRONT_MEMO_ENTRIES:
                    memo.clear()
                memo.update(stored)
        return results

    def _visible_owners(
        self,
        owners: Dict[str, Sequence[int]],
        samples_of: Callable[[ProjectedPrimitive], Iterable[Point2]],
        selection_filter: SelectionFilter,
    ) -> set:
        """Owners with at least one sample whose front primitive is theirs.

        ``samples_of`` is consumed lazily: a sample (and the containment test
        that filters it) is only produced when its round asks for it.  Each
        owner's first round is a single sample (a polygon's centroid comes
        first), then rounds grow fourfold, so plainly visible owners stop
        after one evaluation while hidden owners get their remaining samples
        batched.  An owner is dropped only when its samples are exhausted.
        The result is an existence test per owner and does not depend on the
        order.
        """

        def pairs(indices: Sequence[int]) -> Iterator[Tuple[int, Point2]]:
            for index in indices:
                for sample in samples_of(self.primitives[index]):
                    yield index, sample

        pending = {key: pairs(indices) for key, indices in owners.items()}
        visible = set()
        fronts: Dict[object, Optional[int]] = {}
        chunk = 1
        while pending:
            batch = {}
            for key, iterator in pending.items():
                items = [(index, sample, _sample_key(sample))
                         for index, sample in islice(iterator, chunk)]
                if items:
                    batch[key] = items
            pending = {key: pending[key] for key in batch}
            needed = {}
            for items in batch.values():
                for _index, sample, sample_key in items:
                    if sample_key not in fronts and sample_key not in needed:
                        needed[sample_key] = sample
            fronts.update(zip(needed, self._fronts_keyed(needed, selection_filter)))
            for key, items in batch.items():
                for index, sample, sample_key in items:
                    if sample_key in fronts:
                        front = fronts[sample_key]
                    else:  # NaN keys never compare equal
                        front = self._fronts((sample,), selection_filter)[0]
                    if front is None:
                        continue
                    binding = self.primitives[front].binding
                    if front == index or (
                        binding is not None
                        and any(owner.key == key for owner in binding.owners)
                    ):
                        visible.add(key)
                        del pending[key]
                        break
            chunk *= 4
        return visible

    def point_hits(
        self,
        x: float,
        y: float,
        selection_filter: SelectionFilter,
        *,
        radius: float = 4.0,
    ) -> Tuple[SelectionHit, ...]:
        point = (float(x), float(y))
        query = (x - radius, y - radius, x + radius, y + radius)
        primitive_hits: List[Tuple[int, float]] = []
        for index in self._indices_for_rect(query):
            primitive = self.primitives[index]
            distance = _primitive_distance(primitive, point)
            if distance <= radius:
                primitive_hits.append((index, distance))
        if not primitive_hits:
            return ()

        selectable_front = [
            index
            for index, _distance in primitive_hits
            if self.primitives[index].shape == "polygon"
            or (
                self.primitives[index].binding is not None
                and any(
                    selection_filter.accepts(owner)
                    for owner in self.primitives[index].binding.owners
                )
            )
        ]
        if not selectable_front:
            return ()
        front = min(
            selectable_front,
            key=lambda index: (
                self.primitives[index].depth,
                -self.primitives[index].layer,
                -index,
            ),
        )
        best: Dict[str, SelectionHit] = {}
        for index, distance in primitive_hits:
            primitive = self.primitives[index]
            if primitive.binding is None:
                continue
            visible = index == front
            for owner in primitive.binding.owners:
                if not selection_filter.accepts(owner):
                    continue
                hit = SelectionHit(
                    owner=owner,
                    primitive=primitive.index,
                    depth=primitive.depth,
                    screen_distance=distance,
                    visible=visible,
                    item=primitive.item,
                )
                current = best.get(owner.key)
                if current is None or self._hit_order(hit) < self._hit_order(current):
                    best[owner.key] = hit
        return tuple(sorted(best.values(), key=self._hit_order))

    @staticmethod
    def _hit_order(hit: SelectionHit) -> Tuple[object, ...]:
        return (
            not hit.visible,
            -hit.owner.priority,
            hit.screen_distance,
            hit.depth,
            hit.primitive,
            hit.owner.key,
        )

    @staticmethod
    def _sample_iter(primitive: ProjectedPrimitive) -> Iterator[Point2]:
        """Lazily yield exactly the points of :meth:`_samples`, in its order.

        A polygon's centroid comes first, so a consumer that stops early never
        builds the vertex or midpoint samples.
        """
        points = primitive.points
        if primitive.shape == "point":
            yield from points
        elif primitive.shape == "segment":
            start, end = points
            yield start
            yield ((start[0] + end[0]) * 0.5, (start[1] + end[1]) * 0.5)
            yield end
        else:
            yield (
                sum(point[0] for point in points) / len(points),
                sum(point[1] for point in points) / len(points),
            )
            yield from points
            for index in range(len(points)):
                yield (
                    (points[index - 1][0] + points[index][0]) * 0.5,
                    (points[index - 1][1] + points[index][1]) * 0.5,
                )

    @staticmethod
    def _samples(primitive: ProjectedPrimitive) -> Tuple[Point2, ...]:
        if primitive.shape == "point":
            return primitive.points
        return tuple(ProjectedSelectionIndex._sample_iter(primitive))

    @staticmethod
    def _rectangle_sample_iter(primitive: ProjectedPrimitive, rect: Rect) -> Iterable[Point2]:
        """:meth:`_rectangle_samples`, lazy for every shape but a clipped line."""
        if primitive.shape != "segment":
            return ProjectedSelectionIndex._sample_iter(primitive)
        return ProjectedSelectionIndex._rectangle_samples(primitive, rect)

    @staticmethod
    def _rectangle_samples(primitive: ProjectedPrimitive, rect: Rect) -> Tuple[Point2, ...]:
        """Sample the portion of a line actually inside the gesture rectangle."""
        if primitive.shape != "segment":
            return ProjectedSelectionIndex._samples(primitive)
        start, end = primitive.points
        dx, dy = end[0]-start[0], end[1]-start[1]
        low, high = 0.0, 1.0
        for direction, distance in ((-dx,start[0]-rect[0]), (dx,rect[2]-start[0]),
                                    (-dy,start[1]-rect[1]), (dy,rect[3]-start[1])):
            if direction == 0:
                if distance < 0:
                    return ()
                continue
            fraction = distance/direction
            if direction < 0:
                low = max(low, fraction)
            else:
                high = min(high, fraction)
            if low > high:
                return ()
        return tuple((start[0]+dx*t, start[1]+dy*t) for t in ((low+high)*0.5,low,high))

    def rectangle_hits(
        self,
        rect: Sequence[float],
        selection_filter: SelectionFilter,
        *,
        crossing: bool,
        depth: SelectionDepth,
    ) -> Tuple[SelectionHit, ...]:
        area = _rect_normalized(rect)
        touched = self._indices_for_rect(area)
        # Crossing-through is the high-volume FE workflow: it needs one best
        # primitive per semantic owner, but neither the complete per-owner
        # primitive lists required by window containment nor visible-depth
        # samples.  Avoiding 50k one-item lists keeps a full-model drag within
        # the interaction budget and materially lowers transient memory.
        if crossing and depth == SelectionDepth.THROUGH:
            best_indices: Dict[str, int] = {}
            for index in touched:
                primitive = self.primitives[index]
                if primitive.binding is None or not _primitive_crosses_rect(
                    primitive, area, self._bboxes[index]
                ):
                    continue
                for owner in primitive.binding.owners:
                    if not selection_filter.accepts(owner):
                        continue
                    current_index = best_indices.get(owner.key)
                    if current_index is None:
                        best_indices[owner.key] = index
                        continue
                    current = self.primitives[current_index]
                    if (primitive.depth, -primitive.layer, primitive.index) < (
                        current.depth,
                        -current.layer,
                        current.index,
                    ):
                        best_indices[owner.key] = index
            hits = tuple(
                SelectionHit(
                    owner=self._owner_values[owner_key],
                    primitive=self.primitives[index].index,
                    depth=self.primitives[index].depth,
                    visible=True,
                    item=self.primitives[index].item,
                )
                for owner_key, index in best_indices.items()
            )
            return tuple(sorted(hits, key=self._hit_order))

        qualified_owners: Dict[str, Sequence[int]] = {}
        if crossing:
            for index in touched:
                primitive = self.primitives[index]
                if primitive.binding is None or not _primitive_crosses_rect(
                    primitive, area, self._bboxes[index]
                ):
                    continue
                for owner in primitive.binding.owners:
                    if selection_filter.accepts(owner):
                        qualified_owners.setdefault(owner.key, []).append(index)
        else:
            # Window: an owner qualifies only if all its primitives are inside.
            # Count the touched primitives already proven inside; only when the
            # owner has others (untouched, offscreen, or failing) are its
            # primitives tested again.  The owner's own immutable list is used.
            inside_counts: Dict[str, int] = {}
            for index in touched:
                primitive = self.primitives[index]
                if primitive.binding is None or not _primitive_inside_rect(primitive, area):
                    continue
                for owner in primitive.binding.owners:
                    if selection_filter.accepts(owner):
                        inside_counts[owner.key] = inside_counts.get(owner.key, 0) + 1
            for owner_key, inside in inside_counts.items():
                all_indices = self._owners.get(owner_key, ())
                if not all_indices:
                    continue
                if inside != len(all_indices) and not all(
                    _primitive_inside_rect(self.primitives[index], area)
                    for index in all_indices
                ):
                    continue
                qualified_owners[owner_key] = all_indices
        visible_owners = None
        if depth == SelectionDepth.VISIBLE:
            if type(self)._rectangle_samples is ProjectedSelectionIndex._rectangle_samples:
                sampler = self._rectangle_sample_iter
            else:
                sampler = self._rectangle_samples
            visible_owners = self._visible_owners(
                qualified_owners,
                lambda primitive: (
                    sample for sample in sampler(primitive, area)
                    if _point_in_rect(sample, area)
                ),
                selection_filter,
            )

        hits: List[SelectionHit] = []
        for owner_key, qualified in qualified_owners.items():
            visible = True
            if visible_owners is not None and owner_key not in visible_owners:
                continue
            primitive = min(
                (self.primitives[index] for index in qualified),
                key=lambda value: (value.depth, -value.layer, value.index),
            )
            hits.append(
                SelectionHit(
                    owner=self._owner_values[owner_key],
                    primitive=primitive.index,
                    depth=primitive.depth,
                    visible=visible,
                    item=primitive.item,
                )
            )
        return tuple(sorted(hits, key=self._hit_order))

    def polygon_hits(
        self,
        points: Sequence[Point2],
        selection_filter: SelectionFilter,
        *,
        depth: SelectionDepth,
    ) -> Tuple[SelectionHit, ...]:
        """Crossing query for a lasso polygon."""

        polygon = tuple((float(point[0]), float(point[1])) for point in points)
        if len(polygon) < 3:
            return ()
        area = (
            min(point[0] for point in polygon),
            min(point[1] for point in polygon),
            max(point[0] for point in polygon),
            max(point[1] for point in polygon),
        )
        polygon = _prepare_lasso(polygon)
        owner_candidates: Dict[str, List[int]] = {}
        for index in self._indices_for_rect(area):
            primitive = self.primitives[index]
            if primitive.binding is None or not _primitive_crosses_polygon(
                primitive, polygon
            ):
                continue
            for owner in primitive.binding.owners:
                if selection_filter.accepts(owner):
                    owner_candidates.setdefault(owner.key, []).append(index)

        visible_owners = None
        if depth == SelectionDepth.VISIBLE:
            if type(self)._samples is ProjectedSelectionIndex._samples:
                sampler = self._sample_iter
            else:
                sampler = self._samples
            visible_owners = self._visible_owners(
                owner_candidates,
                lambda primitive: (
                    sample for sample in sampler(primitive)
                    if _point_in_polygon(sample, polygon)
                ),
                selection_filter,
            )
        hits: List[SelectionHit] = []
        for owner_key, qualified in owner_candidates.items():
            visible = True
            if visible_owners is not None and owner_key not in visible_owners:
                continue
            primitive = min(
                (self.primitives[index] for index in qualified),
                key=lambda value: (value.depth, -value.layer, value.index),
            )
            hits.append(
                SelectionHit(
                    owner=self._owner_values[owner_key],
                    primitive=primitive.index,
                    depth=primitive.depth,
                    visible=visible,
                    item=primitive.item,
                )
            )
        return tuple(sorted(hits, key=self._hit_order))


__all__ = [
    "PickBinding",
    "PickOwner",
    "ProjectedPrimitive",
    "ProjectedSelectionIndex",
    "SelectionConfig",
    "SelectionDepth",
    "SelectionEvent",
    "SelectionFilter",
    "SelectionGesture",
    "SelectionHit",
    "SelectionOperation",
    "SelectionTool",
]
