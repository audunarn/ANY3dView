# ANY3dView

Backend-neutral geometry, retained mesh arrays, camera, shading, clipping and
selection contracts for scientific 3D viewers. The base package depends only
on NumPy and imports without Tk, OpenGL, ANYtk3D or ANYgeometry.

ANY3dView contains the toolkit-independent core shared by rendering backends.
It does not create windows or process native input during normal core imports.
[ANYtk3D](https://github.com/audunarn/ANYtk3D) provides the compatible Tk
Canvas backend. The default host embeds the optional ModernGL backend in the
same Tk application without adding a second event loop. Other desktop
toolkits can provide a `ViewerHostAdapter` without changing scene data or the
renderer contract.

The conversion candidate also provides `any3dview.qt.QtViewerHostAdapter`.
Install the candidate's `qt` extra for its QPainter software host, or `qt,gpu`
for QOpenGLWidget rendering. Pass the host explicitly:

```python
from any3dview import create_viewer
from any3dview.qt import QtViewerHostAdapter

viewer = create_viewer(parent_widget, "auto", host=QtViewerHostAdapter())
```

The application owns QApplication and its event loop. Qt owns buffer presentation;
the host renders into the widget framebuffer and releases resources with its
context. Automatic fallback retains the scene and reports GPU diagnostics.
The Qt host loads neither Tk nor ANYtk3D. These additions are source candidates,
not a claim that an existing published wheel contains the Qt host.

## Installation

```bash
pip install ANY3dView                # requires Python 3.14
pip install "ANY3dView[gpu]"       # ModernGL + bundled TkGL + Pillow capture
pip install "ANY3dView[geometry]"  # ANYgeometry adapter
```

Geometry display requires the complete geometry extra, including mapbox-earcut.
Missing triangulation support raises an actionable `UnsupportedDisplayGeometry`;
there is no triangle-fan fallback for concave faces. The supported earcut range
includes 2.x, which provides Python 3.14 wheels, as well as NumPy-2-compatible 1.x.

`TessellationPolicy` controls sampled chord deviation and angular variation.
The distance limit is `max(chord_tolerance, relative_chord_tolerance * extent)`;
both distance and angle limits are multiplied by `2 ** (lod_levels - 1 - lod)`.
The finest LOD uses the specified limits. Curved edges are subdivided adaptively;
curved surfaces receive conforming interior refinement using public kernel
evaluation and normals. Kernel trim loops, including holes, are retained in UV.
Boundary preservation is always enabled (also when `preserve_boundaries=False`);
that compatibility option does not permit topology simplification.
`max_curve_segments` and `max_surface_triangles` bound work: exhausting either
raises an error rather than accepting an out-of-policy approximation. These are
sampled display error checks, not certified geometric or engineering bounds.

Failed geometry updates retain the previous display and revision, record a
diagnostic, and raise to the caller. After resolving the cause, call
`process_pending()` to retry; applications should indicate that the display is
stale until its revision catches up. A failed initial attachment closes the layer.

Portable `ViewerState` now includes a copied light and immutable selection
configuration. The new optional fields default to `None`, preserving the
receiver's settings for callers constructing the older state shape.

The `Viewer compatibility` workflow runs on Python 3.14: core contracts on
Windows, Linux and macOS, geometry extras, installed wheel pairs, Linux desktop
rendering, and ANYfem/ANYstructure consumer contracts.
The workflow checks sibling repositories at their default branch. Manual runs
accept a `peer_ref` branch or commit for testing coordinated viewer changes
before merging them. Consumer repositories must contain their matching changes.

## Interactive demo

Run the retained-array showcase from an installed package:

```bash
pip install "ANY3dView[gpu]"  # or install ANYtk3D for the software backend
any3dview-demo --backend auto
```

Or run it directly from a source checkout; the launcher also discovers a
sibling `ANYtk3D` checkout for software fallback:

```powershell
python C:\Github\ANY3dView\run_gui.py --backend auto
```

Use `--backend gpu` to require ModernGL or `--backend software` to require
ANYtk3D. The demo includes scalar colouring, deformation animation, section
clipping and backend/fallback diagnostics. Its Renderer selector can replace
the live viewport with the GPU or Tk implementation without restarting the
application.

## Core API

```python
from any3dview import Camera3D, Mesh, PickBinding, Point3D, SectionPlane

camera = Camera3D()
camera.set_target(Point3D(0, 0, 0))

plane = SectionPlane(normal=(1, 0, 0), offset=2.0)
assert plane.contains((3, 0, 0))
assert not plane.contains((1, 0, 0))

binding = PickBinding.one("element:42", "mesh.element")
```

## Retained arrays

`MeshArrays` validates indexed NumPy data once. Compatible C-contiguous arrays
are retained zero-copy and must stay immutable while registered; use
`owned_copy()` when the producer cannot guarantee that lifetime.

```python
import numpy as np
from any3dview import MeshArrays

mesh = MeshArrays(
    positions=np.asarray([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32),
    triangles=np.asarray([[0, 1, 2]], np.uint32),
    element_ids=np.asarray([42], np.uint64),
    element_scalars=np.asarray([180.0], np.float32),
)

handle = viewer.add_mesh_arrays(mesh)
handle.update_element_scalars(np.asarray([205.0], np.float32))
handle.set_selected_elements([0])
```

`MeshHandle` also supports positions, displacements, deformation scale,
active masks, transforms, visibility, local chunk replacement and idempotent
removal. Independent generation counters let backends update only changed
buffers or display batches. Cross-thread producers can call
`viewer.submit_update(handle.update_displacements, immutable_array)`; the
callback runs on the viewer's owning UI thread.

Packed CSR owner tables avoid allocating owner objects per primitive.
`EntityHandle` or `PickOwner` values are materialized only for selection hits.
Incremental chunks can carry their own stable primitive ownership without
changing the legacy `handle.chunks` view:

```python
handle.add_chunk("crack-tip", local_mesh, owners=local_owner_table)
handle.replace_chunk("crack-tip", updated_mesh)  # preserves ownership
handle.set_chunk_ownership("crack-tip", replacement_owner_table)
```

`handle.chunk_records` and `handle.chunk_ownership(id)` expose the optional
chunk-local table and resolver. Triangle, line and point CSR spans are checked
against each chunk, so replacement cannot silently rebind local primitive
indices. Passing `None` to `set_chunk_ownership()` explicitly clears the
semantic mapping; a handle-level legacy tag remains a stable fallback binding.

## Backends

```python
from any3dview import create_viewer

viewer = create_viewer(parent, backend="auto")
```

`backend="gpu"` requires OpenGL 3.3 and raises `GPUUnavailableError` with
diagnostics on failure. `backend="software"` lazily imports ANYtk3D. `auto`
tries GPU first and falls back to software while retaining diagnostics.
The omitted `host` selects `TkViewerHostAdapter`. A different toolkit supplies
an adapter that creates its native widget:

```python
viewer = create_viewer(qt_parent, backend="auto", host=qt_host)
```

The returned widget implements `ViewerBackend`; renderer-neutral application
code does not import its desktop toolkit. See
[`docs/HOST_ADAPTERS.md`](docs/HOST_ADAPTERS.md).

The GPU path provides persistent indexed buffers, frustum culling,
camera-relative float32 positions, derivative flat normals, instanced
screen-space lines, point markers, node and element result fields,
deformation, active masks, distinct compact selection/preselection masks for
triangles, lines and points, sorted alpha, cached integer point picking, and
visible/through rectangle and lasso queries. Rendering is demand-driven. Text,
legends, rulers and interaction overlays use a cached Pillow-generated OpenGL
atlas rather than child Tk label widgets.
It also implements the established ANYtk3D scene surface (`add_faces`, lines,
markers, text, shape builders, camera presets, legends, highlighting,
animation and image capture), so existing scenes can be populated without a
renderer-specific branch. Backend-specific pixels and Tk Canvas item IDs are
not part of that portable contract.

`tkinter-gl` 1.1 has no OpenGL 3.3 profile token. On Windows, ANY3dView prefers
its OpenGL 4.1 core profile because recent NVIDIA drivers can terminate a
process inside the driver when TkGL and ModernGL share a legacy compatibility
context. Set `ANY3DVIEW_GL_PROFILE=legacy` before creating the viewer only when
using Windows hardware limited to OpenGL 3.3/4.0. ModernGL remains the final
version gate, and unsupported contexts fail with an actionable diagnostic.

### Visual quality

Translucent surfaces, lines and points use weighted-blended order-independent
transparency (no sorting, no screen-door dither); round-joined thick polylines
keep one uniform alpha at joints; points are analytically antialiased discs.
Opaque geometry is multisampled: Qt hosts request samples through
`QSurfaceFormat`, Tk hosts through an internal framebuffer that is resolved
into the window. On HiDPI displays `viewer.pixel_ratio` scales line widths,
point sizes, overlay text and the default pick radius; an explicit
`query_point(..., radius=)` stays in device pixels.

| Variable | Effect |
| --- | --- |
| `ANY3DVIEW_MSAA` | Sample count (`0` disables; default 4, reduced to what the driver offers). |
| `ANY3DVIEW_OIT=0` | Use sorted alpha blending instead of order-independent transparency. |
| `ANY3DVIEW_PIXEL_RATIO` | Override the detected device pixel ratio (for example `2`). |
| `ANY3DVIEW_ROUND_JOINS=0` | Draw thick polylines as plain segment strips (notches at sharp corners). |

Features the driver cannot provide (float render targets, multisampled
renderbuffers) are never dropped silently: the viewer keeps rendering with the
fallback and lists the reason in `viewer.backend_diagnostics`.

Display meshes drawn flat by default can be smoothed per call with a crease
angle: `viewer.add_faces(..., smooth_angle=35.0)`. Edges sharper than the angle
stay hard, so boxes and plate junctions keep their corners. Producers can also
supply `MeshArrays.normals` (one unit normal per vertex); `ViewerCapabilities.
smooth_normals` reports support. Finite element meshes should stay flat so each
element remains distinguishable.

`ViewerBackend`, `ViewerCapabilities`, `Pick` and `ViewerState` describe the
shared integration boundary. Applications can switch renderers
transactionally by populating a candidate and copying the view policy:

```python
candidate = create_viewer(parent, backend="gpu")
populate_scene(candidate)
candidate.apply_view_state(current.export_view_state())
candidate.pack(fill="both", expand=True)
current.destroy()
```

Both bundled backends expose `backend_name`, `event_widget`, `viewport_size`,
`project_point(s)`, `screen_ray()` and `unproject_to_plane()`. These replace
direct access to Tk canvas dimensions or private projection methods.

## LLM-safe viewer commands

ANY3dView 0.5.2 exposes a vendor-neutral JSON Schema 2020-12 command manifest.
It contains only JSON-safe camera, display, section, semantic selection,
visibility, observation, and undo/redo operations; it accepts no callbacks,
expressions, or executable objects.

```python
from any3dview import ViewerCommand, ViewerCommandController

controller = ViewerCommandController(viewer, entity_exists=model.contains_ref)
result = controller.execute(ViewerCommand(
    "viewer.visibility.isolate",
    {"entities": [{
        "source": "model", "model_id": str(model.uuid),
        "kind": "face", "key": 42,
    }]},
))
assert result.status == "ok"
```

`viewer_command_manifest()` is suitable for native tool calling or a strictly
validated JSON fallback and has no dependency on an LLM vendor. Hosts assign
trusted queue priorities, may pause AI work during pointer gestures, and get a
bounded 50-step transactional history. `set_model_identity()` clears history
when an application model changes; `revalidate()` removes stale same-model
semantic references after a revision.

## ANYgeometry adapter

```python
from any3dview.adapters.anygeometry import DisplayPolicy, GeometryLayer

layer = GeometryLayer(model, DisplayPolicy(mode="combined"))
viewer.add_layer(layer)
```

The optional adapter requires ANYgeometry 0.4.5 or later. It uses public records and
change sets. Stable chunks, entity-generation tessellation caches, bounded
cross-thread polling, revision-gap resynchronization and replacement-lineage
selection keep geometry ownership separate from display data. Geometry,
structural, topology-debug, relationships and combined policies are available.

Shape tessellation is available through `any3dview.shapes`; every builder
returns a `Mesh` without importing a renderer. Selection queries are provided
by `ProjectedSelectionIndex`, allowing a backend to expose point, directional
box and lasso selection with visible/through depth policy.

The section-plane convention retains the half-space where
`normal · point >= offset`. The normal is normalized and the offset remains a
world-space distance.

## Performance qualification

The standalone benchmark records platform, driver, commit plus dirty-tree GPU
source digest, scene, median/p95 CPU and GPU frame times, upload and cached-pick
timings, camera-motion upload deltas, Python allocation deltas, a defined
30-second no-redraw idle sample, per-frame draw calls and array memory as JSON:

```powershell
$env:PYTHONPATH = "C:\Github\ANY3dView\src"
python C:\Github\ANY3dView\benchmarks\run_gpu.py `
  --output C:\Github\ANY3dView\benchmark-results\reference-current.json
```

It exercises approximately one million opaque triangles, the same scene with
structural edges, one million scalar values and one million displacement
vectors at 1920x1080 with a two-second warm-up per render scene and ten-second
orbit samples. Field latency is conservatively measured from the retained
handle update through a rendered frame and an OpenGL completion barrier after
the unchanged topology has already been synchronized.

## Development

```bash
pip install -e .[dev]
pytest
python -m build
twine check dist/*
```

Native TkGL lifecycle tests are opt-in:

```powershell
$env:ANY3DVIEW_RUN_GUI_TESTS = "1"
python -m pytest tests/test_gpu_widget.py
```

## License

Starting with version 0.5.5, ANY3dView is licensed under the Mozilla Public
License 2.0. See [LICENSE](LICENSE). Earlier releases remain under the license
terms that accompanied those releases.

The optional GPU backend bundles the separately licensed native TkGL component;
see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).


### Retained beam fields

`MeshArrays(..., line_to_element=indices)` optionally maps each explicit line
primitive to a zero-based row of the element table, using the same semantics as
`triangle_to_element`. It is a trailing optional field, so existing positional
arguments and unmapped solid-wire rendering remain compatible. Mixed meshes
can map triangles and lines into one explicit `element_ids`/scalar table;
indices must be integer, in range and have one entry per line.

Mapped lines display the supplied element scalar exactly. Explicit node fields
interpolate their endpoint values for rendering. No stresses are inferred or
averaged. NaN samples use `invalid_color`; mapped active elements and semantic
visibility apply to both rendering and picking. Line primitive indices and
semantic keys stay unchanged; fallback picks expose the supplied element ID
through `SelectionHit.identity`. Explicit semantic owners retain precedence.

`handle.update_element_scalars(...)` and `update_node_scalars(...)` retain
geometry, topology, displacement, mapping and picking buffers. Only field
buffers/textures are uploaded. Calculated/archive values stay float64; the
rendering fields are float32. The added line textures retain no extra converted
CPU field arrays; GPU/driver allocations are separate from application cache
accounting. ANYpostFE accounts its retained display conversion under its reader
cache ceiling.

GPU Tk and Qt hosts support these line fields. The Qt software host draws node
fields along lines that are not mapped to elements, in constant-colour pieces
within about 6 of 255 levels of the exact colour. They are sorted by depth with
the surfaces; where a line pierces a surface the hidden part is approximate.
Fields on lines mapped to elements (element scalars, active elements, node
scalars) are still refused explicitly before attachment or mutation. Automatic
Qt software fallback similarly reports the refusal instead of attaching an
unsupported field. Opt-in small host checks
are `ANY3DVIEW_RUN_BEAM_HOST_TESTS=1 pytest tests/test_beam_hosts.py`.

`MeshHandle.update_scalar_fields(node_scalars=..., element_scalars=...)` validates both scalar domains together before one scalar generation/redraw. An optional `before_publish(candidate)` reservation hook runs after backend acceptance. Validation or reservation refusal preserves the prior mesh and generations; geometry/deformation buffers remain retained. Existing single-domain setters are unchanged.

If an atomic scalar change callback raises after publication, the handle restores its old mesh and advances the scalar generation again. It does not invoke the failing callback again; the next draw/update resynchronizes the display. Validation/reservation refusal still precedes publication and leaves mesh/generation unchanged.

ANY3dView0.5.6 adds retained scalar appearance updates:
`handle.update_appearance(scalar_range=(minimum,maximum),
colormap=((0.0,'#0000ff'),(0.5,'#00ff00'),(1.0,'#ff0000')))`.
Both arguments are optional; omitted values stayunchanged and explicitNone restores
auto scalar limits/default palette. `add_mesh_arrays` accepts the same initial
options; `handle.appearance` is an immutable validated snapshot. Ranges must be
finite and ordered; palette positions are finite ordered0..1 values and colors
RGB hex. Equalpositions select the rightmost stop at that position. Updates run
on the owner thread, refuse removed handles, and validate before publication.
Callback failure restores old appearance with a fresh monotonic generation;
consumers redraw/replay from the authoritative handle on the next draw/update.

GPU updates scalar-range uniforms and the existing256-entry palette texture only;
geometry, topology, deformation/scalar buffers, owners and integerpick structures
are retained. Palette/appearance update counters are reported separately from
geometry uploads. Qtsoftware uses the same stop interpolation for supported
triangle scalar fields; unsupported mapped line fields remain explicit refusals.
Appearance persists through renderer recreation/animation snapshots. This is
rendering metadata; engineering result arrays and source certification are untouched.
A failed palette upload is restored best-effort and marks all palette textures
for a full retry; the original GPU exception is retained. Initial palette failure
releases unpublished retained resources. The earlier239B wheel is superseded.
