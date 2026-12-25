"""The software painter colours lines by a node field, as the graphics card does."""
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6.QtGui import QImage, QPainter

from any3dview import MeshArrays, qt
from any3dview.appearance import scalar_color, scalar_line_pieces
from any3dview.retained_viewer import RetainedViewer, _FrameProjection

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


def test_an_end_on_a_colour_stop_leaves_no_sliver():
    # The first end lies on the stop at 0.5 but for rounding; a sliver would be painted as a dot of the wrong colour.
    colormap = ((0.10771756818072054, "#ca474d"), (0.5, "#77e0dd"), (0.5, "#33104c"))
    _, low, high, _ = scalar_line_pieces([140.8374524190102], [-34.61363172128023], 18.448431293126795,
                                         263.22647354489357, colormap)
    assert (high - low).min() > 1e-3


@pytest.mark.parametrize("second", [1.0, 0.5005])
def test_pieces_with_a_colour_scale_that_starts_above_zero(second):
    from any3dview import core
    before = core._active_color_stops
    core.set_color_stops(((0.5, "#8080c0"), (second, "#ffffc4")))
    try:
        (pieces,) = pieces_of([0.0], [1.0], 0.0, 1.0)
        for low, high, color in pieces:
            assert np.abs(rgb(color) - [rgb(scalar_color(t, 0.0, 1.0)) for t in (low, high)]).max() <= 7
    finally:
        core.set_color_stops(before)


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


def test_line_through_a_surface_is_hidden_behind_it_only():
    mesh = line_mesh([-1.0, 1.0])
    slanted = MeshArrays(np.array([[-2.0, 0.0, -2.0], [2.0, 0.0, 2.0]]), NONE, lines=mesh.lines, node_scalars=mesh.node_scalars)
    viewer, _ = view(slanted, scalar_range=(-1.0, 1.0))
    # A wide plate at z = 0: the line is under it for x < 0 and above it for x > 0.
    plate = MeshArrays(np.array([[-3.0, -1.0, 0.0], [3.0, -1.0, 0.0], [3.0, 1.0, 0.0], [-3.0, 1.0, 0.0]]),
                       np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32))
    viewer.add_mesh_arrays(plate, color="#808080", two_sided_shell=True)
    image = paint(viewer)
    assert np.array_equal(at(viewer, image, (-1.0, 0.0, -1.0)), (128, 128, 128))
    assert not np.array_equal(at(viewer, image, (1.0, 0.0, 1.0)), (128, 128, 128))


@pytest.mark.parametrize("far", [(0.0, 0.0, 2.0), (0.0, 0.0, -2.0)])
def test_edges_of_a_sloping_triangle_are_painted_after_it(far):
    # Vertices 0 and 1 at one height, the third above or below: one of the edges is farther away than the triangle's middle.
    points = np.array([[-2.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, far[2]]])
    mesh = MeshArrays(points, np.array([[0, 1, 2]], dtype=np.uint32), lines=np.array([[0, 1], [2, 1], [0, 2]], dtype=np.uint32),
                      node_scalars=np.ones(3))
    viewer, _ = view(mesh, face_colors=["#808080"], scalar_range=(0.0, 1.0), two_sided_shell=True, line_width=9)
    image = paint(viewer)
    centre = points.mean(axis=0)
    assert np.array_equal(at(viewer, image, centre), (128, 128, 128))
    for a, b in ((0, 1), (1, 2), (0, 2)):
        middle = 0.5 * (points[a] + points[b])
        inside = middle + 0.03 * (centre - middle)          # the half of the line's width that lies on the triangle
        assert np.abs(at(viewer, image, inside) - rgb(scalar_color(1.0, 0.0, 1.0))).max() <= 7


@pytest.mark.parametrize("remove", ["hidden", "inactive", "cut away"])
def test_only_painted_triangles_bring_their_edges_forward(remove):
    # The edge 0-1 is under a lid; the third corner reaches far above the lid.  Without its triangle the edge is hidden.
    points = np.array([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.5, 6.0]])
    fields = {"active_elements": np.array([False])} if remove == "inactive" else {}
    mesh = MeshArrays(points, np.array([[0, 1, 2]], dtype=np.uint32), lines=np.array([[0, 1]], dtype=np.uint32),
                      node_scalars=np.ones(3), **fields)
    viewer, (handle,) = view(mesh, scalar_range=(0.0, 1.0), two_sided_shell=True)
    lid = MeshArrays(np.array([[-1.5, -0.5, 1.0], [1.5, -0.5, 1.0], [1.5, 0.5, 1.0], [-1.5, 0.5, 1.0]]),
                     np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32))
    viewer.add_mesh_arrays(lid, color="#808080", two_sided_shell=True)
    if remove == "hidden":
        viewer._renderer.masks[id(handle)] = {"hidden_elements": (0,)}
    elif remove == "cut away":
        viewer.set_section_plane((0.0, 0.0, -1.0), -1.05)            # keeps what is below z = 1.05
    # On the camera's line of sight to the edge, just on the side without the triangle.
    assert np.array_equal(at(viewer, paint(viewer), (0.4, -0.02, 0.0)), (128, 128, 128))


@pytest.mark.parametrize("lid_distance, hidden", [(8.0, True), (12.0, False)])
def test_an_edge_that_runs_past_the_camera_is_sorted_by_its_visible_part(lid_distance, hidden):
    # The edge is seen from 10 away to far behind the camera, so its triangle is not painted and its middle is not in view.
    viewer, _ = view(two_sided_shell=True)
    viewer.set_top_view()
    frame = _FrameProjection(viewer)
    right, up, ahead = np.asarray(frame.basis)
    eye = np.asarray(frame.origin)
    end = eye+10.0*ahead
    points = np.array([end-0.5*right-90.0*ahead, end-0.5*right, end+30.0*right])
    viewer.add_mesh_arrays(MeshArrays(points, np.array([[0, 1, 2]], dtype=np.uint32),
                                      lines=np.array([[0, 1]], dtype=np.uint32), node_scalars=np.array([0.0, 1.0, 1.0])),
                           scalar_range=(0.0, 1.0), two_sided_shell=True, line_width=6.0)
    corners = [eye+lid_distance*ahead+x*right+y*up for x, y in ((-1.5, -1.0), (0.5, -1.0), (0.5, 1.0), (-1.5, 1.0))]
    viewer.add_mesh_arrays(MeshArrays(np.array(corners), np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32)),
                           color="#808080", two_sided_shell=True)
    color = at(viewer, paint(viewer), end-0.5*right-0.3*ahead)
    assert np.array_equal(color, (128, 128, 128)) == hidden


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
