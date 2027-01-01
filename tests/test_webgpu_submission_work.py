"""Submission/first-frame work on the Qt WebGPU path: pure equivalence + real hardware checks."""
import os

import numpy as np
import pytest

from any3dview.arrays import MeshArrays
from any3dview.appearance import MeshAppearance


def _reference_validate(mesh, scale=0.):
    """The previous validate_gpu_mesh, kept as an oracle."""
    limit = np.finfo(np.float32).max
    origin = mesh.positions[0] if mesh.node_count else np.zeros(3)
    relative = np.asarray(mesh.positions, dtype=np.float64) - origin
    displacement = np.zeros_like(relative)
    if mesh.displacements is not None and mesh.node_count:
        displacement = np.asarray(mesh.displacements, dtype=np.float64) - mesh.displacements[0]
    with np.errstate(over='ignore', invalid='ignore'):
        deformed = relative + float(scale) * displacement
    domains = [("positions", relative), ("displacements", displacement), ("deformed positions", deformed)]
    if mesh.normals is not None:
        domains.append(("normals", mesh.normals))
    for name, values in domains:
        if not np.isfinite(values).all() or np.any(np.abs(values) > limit):
            raise ValueError(f"WebGPU relative {name} exceed float32")


def _outcome(function, *args):
    try:
        function(*args)
    except (ValueError, FloatingPointError) as error:
        return type(error).__name__, str(error)
    return None


def _mesh(positions, displacements=None, normals=None, node_scalars=None, element_scalars=None):
    return MeshArrays(positions, [[0, 1, 2]], displacements=displacements, normals=normals,
                      node_scalars=node_scalars, element_scalars=element_scalars)


BASE = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
HUGE = 3e38


@pytest.mark.parametrize("scale", [0., -0., 1., 2.5, np.nan, np.inf, 1e300])
def test_validate_gpu_mesh_matches_reference(scale):
    from any3dview.webgpu.renderer import validate_gpu_mesh
    positions = [BASE, BASE + [[0, 0, 0], [HUGE, 0, 0], [0, 0, 0]], BASE * 1e39,
                 BASE + [[0, 0, 0], [np.nan, 0, 0], [0, 0, 0]], BASE + [[0, 0, 0], [np.inf, 0, 0], [0, 0, 0]],
                 BASE.astype(np.float32), BASE.astype(np.int64)]
    displacements = [None, np.zeros((3, 3)), BASE * HUGE, BASE * 1e39, BASE + [[0, 0, 0], [np.nan, 0, 0], [0, 0, 0]],
                     BASE + [[0, 0, 0], [np.inf, 0, 0], [0, 0, 0]], BASE.astype(np.float32)]
    normals = [None, np.ones((3, 3), dtype=np.float32), np.full((3, 3), np.nan)]
    for p in positions:
        for d in displacements:
            for n in normals:
                try:
                    mesh = _mesh(p, d, n)
                except ValueError:
                    continue  # MeshArrays rejects this position/displacement/normal combination
                assert _outcome(validate_gpu_mesh, mesh, scale) == _outcome(_reference_validate, mesh, scale), (
                    p.dtype, None if d is None else d.tolist(), scale)


def test_validate_gpu_mesh_scale_semantics():
    from any3dview.webgpu import renderer
    big = _mesh(BASE, displacements=BASE * HUGE)
    renderer.validate_gpu_mesh(big, 0.)  # finite displacement, zero scale: deformed == positions
    renderer.validate_gpu_mesh(big)  # default scale
    with pytest.raises(ValueError, match="deformed positions"):
        renderer.validate_gpu_mesh(big, 1e10)
    with pytest.raises(ValueError, match="deformed positions"):
        renderer.validate_gpu_mesh(_mesh(BASE), np.inf)  # 0*inf is NaN, as before
    renderer.validate_gpu_mesh(_mesh(BASE), 1e300)


def test_validate_gpu_mesh_keeps_caller_error_policy():
    from any3dview.webgpu.renderer import validate_gpu_mesh
    wide = np.array([[-1.7e308, 0., 0.], [1.7e308, 0., 0.], [0., 1., 0.]])  # subtraction overflows
    for mesh in (_mesh(wide), _mesh(BASE, displacements=wide), _mesh(BASE, displacements=BASE * 1e300)):
        for policy in ({"over": "ignore", "invalid": "ignore"}, {"over": "raise", "invalid": "ignore"},
                       {"over": "ignore", "invalid": "raise"}, {"all": "raise"}):
            for scale in (0., 1., 1e10):
                with np.errstate(**policy):
                    assert _outcome(validate_gpu_mesh, mesh, scale) == _outcome(_reference_validate, mesh, scale), (
                        policy, scale)


@pytest.mark.parametrize("bad", [np.inf, -np.inf])
def test_mesh_arrays_rejects_infinite_scalars_before_admission(bad):
    for kind in ("node_scalars", "element_scalars"):
        values = np.array([0., bad, 1.]) if kind == "node_scalars" else np.array([bad])
        with pytest.raises(ValueError):
            _mesh(BASE, **{kind: values})


@pytest.mark.parametrize("scalars", [np.array([0., 1., 2.]), np.array([np.nan, np.nan, np.nan]),
                                     np.array([-1e300, 1e300, 0.]), np.array([np.nan, 1e300, 0.]),
                                     np.array([1e38, -1e38, 0.]), np.array([1, 2, 3]),
                                     np.array([0., 1., 2.], dtype=np.float32)])
@pytest.mark.parametrize("scalar_range", [None, (0., 1.), (0., 1e-30), (-1e300, 1e300)])
def test_scalar_admission_matches_payload(scalars, scalar_range):
    from any3dview.webgpu.renderer import scalar_payload, validate_scalar_payload
    appearance = MeshAppearance(scalar_range, None)
    for kind in ("node_scalars", "element_scalars"):
        mesh = _mesh(BASE, **({kind: scalars} if kind == "node_scalars" else {kind: scalars[:1]}))
        assert _outcome(validate_scalar_payload, mesh, appearance) == _outcome(scalar_payload, mesh, appearance)


@pytest.mark.parametrize("policy", [{}, {"under": "raise"}, {"all": "raise"}])
@pytest.mark.parametrize("scalars", [np.array([1e-300, 0., 1.]), np.array([0., 1., 2.]), np.array([0., 1e300, 1.])])
@pytest.mark.parametrize("scalar_range", [None, (0., 1e300), (0., 1e-30)])
def test_scalar_admission_matches_payload_under_caller_error_policy(policy, scalars, scalar_range):
    from any3dview.webgpu.renderer import scalar_payload, validate_scalar_payload
    appearance = MeshAppearance(scalar_range, None)
    mesh = _mesh(BASE, node_scalars=scalars)
    with np.errstate(**policy):
        assert _outcome(validate_scalar_payload, mesh, appearance) == _outcome(scalar_payload, mesh, appearance)


def test_scalar_payload_values_exact():
    from any3dview.webgpu.renderer import scalar_payload
    values = np.array([2., np.nan, 6.])
    mode, bounds, nodes, elements = scalar_payload(_mesh(BASE, node_scalars=values),
                                                   MeshAppearance(None, None))
    assert (mode, bounds) == (1, (2., 6.))
    np.testing.assert_array_equal(nodes[:, 0], np.array([0., 0., 1.], dtype=np.float32))
    np.testing.assert_array_equal(nodes[:, 1], [1, 0, 1])
    assert nodes.dtype == np.float32 and values[1] != values[1] and values[0] == 2.  # source untouched
    np.testing.assert_array_equal(elements, [[0, 1, 0, 0]])
    # Relative precision: a large offset survives the float64 rebasing.
    offset = np.array([1e12 + 1., 1e12 + 2., 1e12 + 3.])
    _, _, nodes, _ = scalar_payload(_mesh(BASE, node_scalars=offset), MeshAppearance(None, None))
    np.testing.assert_array_equal(nodes[:, 0], np.array([0., .5, 1.], dtype=np.float32))


def test_canonical_face_colors_equivalence_and_errors():
    from any3dview.errors import FaceColorUpdateError
    from any3dview.face_colors import normalize_face_colors
    from any3dview.webgpu.renderer import _canonical_face_colors
    source = ["#ff0000", "not-a-colour", "#00ff00"]
    result = _canonical_face_colors(source)
    assert type(result) is tuple and result == normalize_face_colors(source)[0] == tuple(source)
    source[0] = "#0000ff"  # caller mutation after admission cannot reach the copy
    assert result[0] == "#ff0000"
    assert _canonical_face_colors(tuple(source)) == tuple(source)
    assert _canonical_face_colors(iter(source)) == tuple(source)
    numeric = np.array([[255, 0, 0], [0, 255, 0]], dtype=np.uint8)
    assert _canonical_face_colors(numeric) == ("#ff0000", "#00ff00")
    assert _canonical_face_colors([(1., 0., 0.)]) == ("#ff0000",)
    for bad in ("#ff0000", b"#ff0000", ["#ff0000", (0, 0, 0)], [(0, 0, 0), "#ff0000"]):
        with pytest.raises(TypeError):
            _canonical_face_colors(bad)
    with pytest.raises(FaceColorUpdateError) as caught:  # numeric but wrong shape
        _canonical_face_colors([1, 2])
    assert isinstance(caught.value, ValueError) and not isinstance(caught.value, TypeError)
    assert _canonical_face_colors([]) == ()


def test_canonical_face_colors_does_not_probe_user_objects():
    from any3dview.webgpu.renderer import _canonical_face_colors

    class Str(str):
        pass

    class Spy:
        probed = []

        def __getattr__(self, name):
            Spy.probed.append(name)
            raise AttributeError(name)

        def __iter__(self):
            return iter(["#ff0000"])

    assert _canonical_face_colors(Spy()) == ("#ff0000",) and Spy.probed == []
    result = _canonical_face_colors([Str("#00ff00")])  # not exact str: full normalisation
    assert result == ("#00ff00",) and type(result[0]) is str


pytestmark_hw = pytest.mark.skipif(os.environ.get("ANY3DVIEW_TEST_WEBGPU") != "1",
                                   reason="opt-in hardware WebGPU check")


@pytest.fixture
def viewer():
    from PySide6.QtWidgets import QApplication
    from any3dview.qt_webgpu import QtWebGPUViewer

    app = QApplication.instance() or QApplication([])
    view = QtWebGPUViewer(width=320, height=240, shading=False)
    try:
        view.surface.resize(320, 240)  # the surface, not just the host, sets the framebuffer
        app.processEvents()
        width, height = view.framebuffer_size()
        assert width >= 320 and height >= 240, (width, height)
        view.set_top_view()
        yield view, app
    finally:
        view.destroy()
        app.processEvents()


def _plate(**extra):
    points = np.array([[-1., -1., 0.], [1., -1., 0.], [1., 1., 0.],
                       [-1., -1., 0.], [1., 1., 0.], [-1., 1., 0.]])
    return MeshArrays(points, [[0, 1, 2], [3, 4, 5]], **extra)


def _count(pixels, rgb):
    return int(np.all(pixels[..., :3] == rgb, axis=-1).sum())


@pytestmark_hw
def test_face_colours_parsed_once_before_first_frame_and_render_exact(viewer, monkeypatch):
    import any3dview.face_colors as face_colors
    view, _ = viewer
    parses = []
    real = face_colors._parse_strings
    monkeypatch.setattr(face_colors, "_parse_strings", lambda strings: parses.append(len(strings)) or real(strings))
    colours = ["#ff0000", "#00ff00"]
    handle = view.add_mesh_arrays(_plate(), face_colors=colours, cull_backface=False, line_color="#ff0000",
                                  width=1)
    colours[0] = "#0000ff"  # mutating the caller's list must not change the submission
    admitted = len(parses)
    assert admitted == 0  # an ordinary list of strings is not RGB-parsed at submission
    view.fit_to_scene()
    pixels = view._render_pixels()
    assert pixels.shape[:2] == view.framebuffer_size()[::-1]
    assert len(parses) == admitted + 1 and parses[-1] == 2  # exactly one parse at first frame
    assert _count(pixels, (0, 255, 0)) > 500 and _count(pixels, (0, 0, 255)) == 0
    assert _count(pixels, (255, 0, 0)) > 500
    before = view._webgpu.field_uploads
    view._render_pixels()
    assert len(parses) == admitted + 1 and view._webgpu.field_uploads == before
    handle.update_face_colors(["#0000ff", "#00ff00"])
    pixels = view._render_pixels()
    assert _count(pixels, (0, 0, 255)) > 500
    assert view._webgpu.field_uploads == before + 1


@pytestmark_hw
def test_submission_builds_no_scalar_payload_and_first_frame_builds_once(viewer, monkeypatch):
    from any3dview.webgpu import renderer
    view, _ = viewer
    calls = []
    real = renderer.scalar_payload
    monkeypatch.setattr(renderer, "scalar_payload", lambda *a: calls.append(1) or real(*a))
    view.add_mesh_arrays(_plate(node_scalars=np.array([0., 1., 2., 0., 2., 3.])), scalar_range=(0., 3.))
    assert calls == []
    view.fit_to_scene()
    view._render_pixels()
    assert len(calls) == 1
    view._render_pixels()
    assert len(calls) == 1


@pytestmark_hw
def test_live_handle_updates_validate_without_payload_and_render_updates(viewer, monkeypatch):
    from any3dview.webgpu import renderer
    view, _ = viewer
    payloads = []
    real = renderer.scalar_payload
    monkeypatch.setattr(renderer, "scalar_payload", lambda *a: payloads.append(1) or real(*a))
    good = np.array([0., 1., 2., 0., 2., 1e30])  # normalizes within float32 for range (0, 3)
    handle = view.add_mesh_arrays(_plate(node_scalars=good), scalar_range=(0., 3.), cull_backface=False)
    view.fit_to_scene()
    first = view._render_pixels()
    events, published = [], []
    forward = handle._callback
    handle._callback = lambda target, generation: events.append(generation) or forward(target, generation)
    payloads.clear()
    gpu = view._webgpu

    def snapshot():
        return id(handle.mesh), handle.appearance, handle.generations, len(handle.chunks), list(events)

    overflow = np.array([0., 1., 2., 0., 2., 1e300])
    before = snapshot()
    with pytest.raises(ValueError):
        handle.update_scalar_fields(node_scalars=overflow, before_publish=published.append)
    with pytest.raises(ValueError):
        handle.update_node_scalars(overflow)
    with pytest.raises(ValueError):
        handle.update_appearance(scalar_range=(0., 1e-20))
    with pytest.raises(ValueError):
        handle.add_chunk("bad", _plate(node_scalars=overflow))
    assert published == [] and snapshot() == before
    assert payloads == []  # admission alone builds no float32 payload

    uploads = gpu.field_uploads
    handle.update_scalar_fields(node_scalars=np.zeros(6), before_publish=published.append)
    handle.update_appearance(scalar_range=(0., 6.))
    assert len(published) == 1 and events == ["scalar", "appearance"] and payloads == []
    second = view._render_pixels()
    assert len(payloads) == 1 and gpu.field_uploads > uploads
    assert not np.array_equal(first, second)


@pytestmark_hw
def test_invalid_submissions_refuse_before_publish(viewer):
    view, _ = viewer
    before = len(view._entries)
    refused = [
        (dict(mesh=_plate(node_scalars=np.array([0., 1e300, 0., 0., 0., 0.])), scalar_range=(0., 1e-30)), ValueError),
        (dict(mesh=_plate(), face_colors=["#ff0000", (0, 0, 0)]), TypeError),
        (dict(mesh=_plate(), face_colors="#ff0000"), TypeError),
        (dict(mesh=_plate(displacements=np.full((6, 3), 3e38) * np.arange(6)[:, None])), ValueError),
        (dict(mesh=_plate(), color="not-a-colour"), ValueError),
    ]
    for options, error in refused:
        mesh = options.pop("mesh")
        with pytest.raises(error):
            view.add_mesh_arrays(mesh, **options)
        assert len(view._entries) == before
    assert view._webgpu.fields == {} and view._webgpu.cache == {}  # nothing uploaded for refused meshes
    ok = view.add_mesh_arrays(_plate(), color="#ff0000", cull_backface=False)  # still usable after refusals
    view.fit_to_scene()
    assert _count(view._render_pixels(), (255, 0, 0)) > 500 and not ok.removed
    # Renderer callers can supply appearance data directly. One string does
    # not establish that every entry is a canonical string.
    uploads = view._webgpu.field_uploads
    with pytest.raises(TypeError, match="all strings or all numeric"):
        view._webgpu._sync_fields(ok, {"face_colors": ("red", 1)})
    assert view._webgpu.field_uploads == uploads


@pytestmark_hw
def test_replacement_and_scale_zero_keep_bindings(viewer):
    view, _ = viewer
    handle = view.add_mesh_arrays(_plate(displacements=np.zeros((6, 3)) + [0, 0, 1.]),
                                  face_colors=["#ff0000", "#00ff00"], cull_backface=False)
    view.fit_to_scene()
    view._render_pixels()
    gpu = view._webgpu
    record = gpu.fields[id(handle)]
    buffers = list(record["buffers"])
    assert len(buffers) == 8
    handle.set_deformation_scale(0.)
    view._render_pixels()
    assert gpu.fields[id(handle)]["buffers"] == buffers
    with pytest.raises(ValueError):
        handle.set_deformation_scale(np.inf)
    assert handle.deformation_scale == 0.
    view._render_pixels()
    assert gpu.fields[id(handle)]["buffers"] == buffers
