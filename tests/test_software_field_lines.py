"""The software painter colours lines by a node field, as the graphics card does."""
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtGui import QImage, QPainter

from any3dview import MeshArrays, qt
from any3dview.appearance import scalar_color, scalar_line_pieces
from any3dview.retained_viewer import RetainedViewer

SIZE = (280, 180)
NONE = np.empty((0, 3), dtype=np.uint32)


class Viewer(RetainedViewer):
    backend_name = "software"

    def __init__(self):
        self.initialize_state(width=SIZE[0], height=SIZE[1])
        self._renderer = qt._SoftwareResources()
        self._software_prep = {}
        self._hud = qt._PainterHud()
        self._render_hud = lambda _: None
        self.surface = SimpleNamespace(devicePixelRatioF=lambda: 1.0)
        self._host = SimpleNamespace(make_current=lambda: None, framebuffer_size=lambda: SIZE)
        for name in ("_software_prep_signature", "_software_chunk_prep", "_prune_software_prep", "_software_field_lines"):
            setattr(self, name, getattr(qt.QtViewer, name).__get__(self))

    def redraw(self):
        pass


def rgb(color):
    return np.array([int(color[i:i + 2], 16) for i in (1, 3, 5)], dtype=int)


def paint(viewer):
    image = QImage(*SIZE, QImage.Format_RGBA8888)
    qt.QtViewer._paint_software(viewer, QPainter(image))
    return np.asarray(image.constBits()).reshape(SIZE[1], SIZE[0], 4)[..., :3].astype(int)


def at(viewer, image, point):
    x, y, _ = viewer.project_point(point)
    return image[int(y), int(x)]


def follows(viewer, image, point, value, limits, reach=0.06):
    """The pixel has the colour of the field at the point, give or take a pixel along the line."""
    exact = [rgb(scalar_color(value(point[0] + d), *limits)) for d in np.linspace(-reach, reach, 25)]
    return np.abs(at(viewer, image, point) - exact).max(axis=1).min() <= 8


def pieces_of(start, end, *limits):
    """The pieces of each line as (from, to, colour)."""
    line, low, high, colors = scalar_line_pieces(start, end, *limits)
    return [[(low[k], high[k], colors[k]) for k in np.flatnonzero(line == i)] for i in range(len(start))]


def line_mesh(values, **fields):
    return MeshArrays(np.array([[-2.0, 0.0, 0.0], [2.0, 0.0, 0.0]]), NONE, lines=np.array([[0, 1]], dtype=np.uint32),
                      node_scalars=np.asarray(values, dtype=float), **fields)


def view(*meshes, **options):
    viewer = Viewer()
    options = {"line_width": 9, "line_color": "#000000", **options}
    handles = [viewer.add_mesh_arrays(mesh, **options) for mesh in meshes]
    viewer.set_top_view()
    viewer.fit_to_scene()
    return viewer, handles


@pytest.mark.parametrize("colormap", [None, ((0.0, "#0000ff"), (0.4, "#00ff00"), (0.4, "#ffff00"), (1.0, "#ff0000"))])
@pytest.mark.parametrize("ends", [(-1.0, 1.0), (1.0, -1.0), (-3.0, 2.0), (0.2, 0.2), (0.21, 0.22), (5.0, 6.0), (-1.0, -1.0)])
def test_pieces_follow_the_interpolated_value(ends, colormap):
    _, pieces, _ = pieces_of([0.0, ends[0], 1.0], [1.0, ends[1], -1.0], -1.0, 1.0, colormap)
    assert pieces[0][0] == 0.0 and pieces[-1][1] == 1.0
    assert all(p[1] == q[0] for p, q in zip(pieces, pieces[1:])) and all(p[0] < p[1] for p in pieces)
    for start, end, color in pieces:
        low, high = (ends[0] + (ends[1] - ends[0]) * s for s in (start, end))
        # No colour stop inside a piece, and small colour steps.
        inside = [rgb(scalar_color(low + (high - low) * s, -1.0, 1.0, colormap)) for s in (1e-6, 0.5, 1 - 1e-6)]
        assert np.abs(rgb(color) - inside).max() <= 7


def test_pieces_without_a_value_or_without_a_range():
    assert pieces_of([np.nan, 0.0, np.inf], [0.0, np.nan, 0.0], 0.0, 1.0) == [[(0.0, 1.0, None)]] * 3
    assert not len(scalar_line_pieces([], [], 0.0, 1.0)[0])
    (((start, end, color),),) = pieces_of([2.0], [2.0], 2.0, 2.0)
    assert (start, end) == (0.0, 1.0) and np.abs(rgb(color) - rgb(scalar_color(2.0, 2.0, 2.0))).max() <= 7


def test_painted_line_has_the_field_colours():
    viewer, (handle,) = view(line_mesh([-1.0, 1.0]), scalar_range=(-0.8, 0.8))
    image = paint(viewer)
    for x in (-1.9, -1.0, -0.3, 0.4, 1.1, 1.9):
        assert follows(viewer, image, (x, 0.0, 0.0), lambda x: x / 2, (-0.8, 0.8))
    # A new field recolours the retained line; a warm and a cold paint agree.
    handle.update_node_scalars([1.0, -1.0])
    turned = paint(viewer)
    assert follows(viewer, turned, (1.0, 0.0, 0.0), lambda x: -x / 2, (-0.8, 0.8))
    viewer._software_prep.clear()
    assert np.array_equal(paint(viewer), turned)
    handle.update_appearance(scalar_range=(-8.0, 8.0))
    assert follows(viewer, paint(viewer), (1.8, 0.0, 0.0), lambda x: -x / 2, (-8.0, 8.0))


def test_missing_value_uses_the_invalid_colour():
    viewer, _ = view(line_mesh([np.nan, 1.0]), scalar_range=(0.0, 1.0), invalid_color="#ff00ff")
    image = paint(viewer)
    assert all(np.array_equal(at(viewer, image, (x, 0.0, 0.0)), (255, 0, 255)) for x in (-1.5, 0.0, 1.5))


def test_nearer_surface_hides_the_line_unless_lines_are_not_occluded():
    viewer, _ = view(line_mesh([-1.0, 1.0]), scalar_range=(-1.0, 1.0))
    lid = MeshArrays(np.array([[-0.5, -0.5, 1.0], [0.5, -0.5, 1.0], [0.5, 0.5, 1.0], [-0.5, 0.5, 1.0]]),
                     np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32))
    viewer.add_mesh_arrays(lid, color="#808080", two_sided_shell=True)
    image = paint(viewer)
    assert np.array_equal(at(viewer, image, (0.1, 0.03, 0.0)), (128, 128, 128))
    assert follows(viewer, image, (1.5, 0.0, 0.0), lambda x: x / 2, (-1.0, 1.0))
    viewer.set_occlude_lines(False)
    assert follows(viewer, paint(viewer), (0.1, 0.03, 0.0), lambda x: x / 2, (-1.0, 1.0))


def test_section_selection_and_hidden_lines():
    viewer, (handle,) = view(line_mesh([-1.0, 1.0]), scalar_range=(-1.0, 1.0))
    background = paint(viewer)[2, 2]
    viewer.set_section_plane((1.0, 0.0, 0.0), 0.5)
    image = paint(viewer)
    assert np.array_equal(at(viewer, image, (0.0, 0.0, 0.0)), background)
    assert follows(viewer, image, (1.0, 0.0, 0.0), lambda x: x / 2, (-1.0, 1.0))
    viewer.clear_section_plane()
    viewer._renderer.masks[id(handle)] = {"selected_lines": (0,)}
    assert np.array_equal(at(viewer, paint(viewer), (0.0, 0.0, 0.0)), rgb(viewer._highlight_fill))
    viewer._renderer.masks[id(handle)] = {"hidden_lines": (0,)}
    assert np.array_equal(paint(viewer), np.broadcast_to(background, (SIZE[1], SIZE[0], 3)))


def sheet(**fields):
    points = np.array([[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [4.0, 2.0, 0.0], [0.0, 2.0, 0.0]])
    return MeshArrays(points, np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32),
                      lines=np.array([[0, 1], [1, 2], [2, 3], [0, 3], [0, 2]], dtype=np.uint32), **fields)


def test_coloured_surface_keeps_its_field_on_the_edges():
    # As ANYmarine's wave surface: triangles and all their edges, one node field, a plain line colour that must not show.
    viewer, _ = view(sheet(node_scalars=np.array([0.0, 1.0, 1.0, 0.0])), scalar_range=(0.0, 1.0), line_width=5,
                     line_color="#00ff00", two_sided_shell=True)
    image = paint(viewer)
    assert not np.all(np.abs(image - (0, 255, 0)) <= 60, axis=2).any()
    assert follows(viewer, image, (3.4, 2.0, 0.0), lambda x: x / 4, (0.0, 1.0))


def test_an_element_field_leaves_unmapped_lines_in_their_own_colour():
    viewer, _ = view(sheet(node_scalars=np.zeros(4), element_scalars=np.array([0.0, 1.0])), scalar_range=(0.0, 1.0),
                     line_width=5, line_color="#00ff00", two_sided_shell=True)
    assert np.array_equal(at(viewer, paint(viewer), (2.0, 1.99, 0.0)), (0, 255, 0))


def test_fields_on_lines_of_elements_stay_refused():
    viewer = Viewer()
    with pytest.raises(NotImplementedError, match="mapped to elements"):
        viewer.add_mesh_arrays(line_mesh([0.0, 1.0], line_to_element=[0], element_ids=[7]))
    assert not viewer._entries
