# Experimental WebGPU development

This optional experimental backend supports the shared retained/legacy viewer routes used by the Qt ANYfem integration. Platform and presentation limits below remain explicit.
Existing defaults remain unchanged. Install `pip install -e ".[webgpu]"` and run
`python examples/webgpu_mesh.py` or `python examples/webgpu_results.py` or `python examples/webgpu_scene.py`.
The class is `any3dview.qt_webgpu.QtWebGPUViewer`. The public factory accepts `backend="webgpu"` with `QtViewerHostAdapter`; this
explicit route takes precedence over the default GPU API environment policy.
The default Tk host explicitly refuses WebGPU. The compatibility route also selects
WebGPU for `QtViewerHostAdapter`, backend `auto` or `gpu`, when
`ANY3DVIEW_GPU_API=webgpu`. Explicit opt-in fails on admission errors, including
`ANY3DVIEW_DISABLE_GPU=1`; unknown GPU API names refuse rather than silently
selecting another API.

Hardware Vulkan is selected on Windows/Linux; Metal on macOS. Actual enumerated
adapter backend/type/vendor/device are recorded in `diagnostic_snapshot()`.
Direct3D, OpenGL and CPU adapters are not selected. The GPU performs indexed
perspective rasterization, field interpolation, deformation and depth testing.
In the default bitmap mode, finished RGBA pixels are synchronously read back and
painted by an ordinary QWidget. The copy/readback cost is explicit: no
zero-copy, performance or freeze-prevention claim is made. Optional
native presentation uses rendercanvas and keeps scene pixels on the GPU; see
`RENDERER_ROADMAP.md`.

Indexed `MeshArrays` triangles, GPU screen-space wide lines and point discs support
uniform colors, face culling, affine transforms, position updates, visibility,
removal and RGBA capture. Existing camera, scheduler, MeshHandle and CPU semantic
owner/tag selection services are reused. Fit/orbit/pan/zoom and semantic
visibility/highlighting work on retained arrays. `integer_picking=False`; CPU
selection has its existing CPU cost. Gesture hit testing, drag HUD, axes, rulers, labels, legends
and world text reuse shared services. Ordinary Qt QPainter draws these overlays
on the finished genuine GPU geometry image; geometry is never CPU-rasterized.
Selected-face outlines are drawn on the GPU. Right drag orbits, middle drag pans and the
wheel zooms; the commercial profile supports left selection. Default click
radius remains four logical pixels, including outside primitive edges. Settle
Qt layout before measuring physical-pixel captures or pick distances.

## Supplied result fields

The results demo displays illustrative arrays, not solver recovery or new
engineering truth. Numerical data, units and ownership remain with their existing
owners. The viewer does not mutate supplied arrays or construct replacement
handles to display field/range/deformation changes.

- **Element scalars take precedence** when both scalar domains exist, matching
  the existing OpenGL/Qt painter contract. Clearing elements switches to nodal
  scalars; clearing both restores the mesh/line base color.
- Nodal scalar values are interpolated over triangles and thin lines before
  colorization. Element scalars are constant through `triangle_to_element` and
  explicitly mapped `line_to_element`. Unmapped lines retain base color under
  element fields and ignore element activity; nodal fields still color them.
- `validated_appearance` and `palette_data` supply the same 256-entry LUT.
  Linear clamped texture-sampling semantics are reproduced in WGSL. Custom
  palettes/ranges, finite automatic ranges, equal ranges, endpoint clamps and
  NaN `invalid_color` are supported. Automatic range uses finite values from the
  selected scalar domain; no finite values falls back to `(0,1)`. Equal ranges
  use the established minimum span `1e-20`.
- Scalars are rebased/normalized in float64 before float32 upload, without
  clamping the normalized values before interpolation. Thus fields such as
  `1e12+[0,.5,1]` retain contrast. Fragment colorization clamps endpoints after
  scalar interpolation, rather than interpolating RGB endpoint colors.
- The vertex shader computes reference position plus deformation scale times
  supplied displacement before model transform. Float64 reference/displacement
  origins and camera/model composition preserve common large translations;
  relative vectors are uploaded to the GPU. CPU picks and bounds consume the
  same deformed retained coordinates. Display scale zero restores reference
  geometry; displacement arrays may be updated or cleared in place.
- `active_elements` masks triangles by element mapping and mapped lines by their
  explicit mapping. GPU depth/drawing, shared CPU selection and fitting bounds
  agree. Unmapped lines stay independent of element activity.

`update_node_scalars`, `update_element_scalars`, `update_scalar_fields`,
`update_displacements`, `set_deformation_scale`, `set_active_elements` and
`update_appearance` use existing retained APIs. The reservation hook in
`update_scalar_fields(before_publish=...)` runs before publication and can
refuse atomically. Field shapes, mapping IDs, palette/range validation, owner
thread and closed-viewer guards remain enforced before mutation. Relative
coordinate/displacement domains, normalized scalars or scalar-range spans that
cannot be represented by this GPU path are explicitly refused before retained
publication. Source float64 fields remain unchanged.

Position storage, static indexed corner references, scalar/displacement/activity
storage and palette storage have separate dependencies. Corner references retain
node and element IDs and fetch original indexed scientific positions from shared
GPU storage; they do not duplicate geometry or result truth. Scalar/range/palette
and scale changes retain position and index buffer identities. Scale-only updates
write uniforms, including float64-composed origin, without field uploads.
`renderer_diagnostics` exposes position/geometry, index, field and palette upload
counts. These counts establish invalidation behavior, not measured speedups.

## Opaque lighting, face colors and section clipping

The existing WebGPU default remains unlit (`shading=False`, mesh `lit=False`).
Enable global shading and per-mesh `lit=True` for shared `Light` directional
ambient + Lambert + Blinn-Phong response. Light enabled/follow-camera flags,
world direction, coefficients and shininess follow the shared contract. Shades
up to1 multiply base RGB; shades above1 blend toward white over the established
0.5 interval. Unlit meshes bypass surface lighting. On lit
triangles, lighting is applied after scalar and contour coloring. Thin lines stay
unlit, matching their existing display contract.

Flat normals come from derivatives of the **deformed** world-space surface in
WGSL. Supplied `MeshArrays.normals` describe the undeformed reference geometry;
they are interpolated and transformed by the affine inverse transpose, then
normalized. This deliberately corrects the existing OpenGL `u_linear` normal
transformation for nonuniform scale/shear; OpenGL/shared services are unchanged.
Exact inversion failure or nonfinite inverse on a singular transform uses flat
normals instead, without a determinant tolerance. Zero/degenerate supplied
normals use the established flat fallback; zero flat derivative uses ambient
response. No physical material or new engineering law is inferred.

`face_colors` add and `MeshHandle.update_face_colors` use the shared
`normalize_face_colors`: strings, integer RGB(A)0..255 and float RGB(A)0..1 are
accepted; per-face alpha that is not 255 after 8-bit rounding is refused before
mutation. Face counts resolve
as per-triangle first, otherwise per-element via `triangle_to_element`. Updating
face colors retains mesh identity, selection metadata and position/index buffers.
Unknown color-string fallback remains the canonical normalizer's behavior.

Color priority reproduces the complete existing OpenGL branch: base/back color
first; face colors override on front faces or when no back color exists;
otherwise scalar color overrides when present. Thus a back face with both back
color and face colors uses scalar color if a scalar field is supplied. Without
that scalar, the explicit opaque back color is used. `back_color` and
`two_sided_shell` disable backface culling through the shared admission rule.

`set_section_plane(normal,offset,enabled=True)` uses canonical normalized
`SectionPlane` semantics `normal.dot(world)>=offset`. Triangle/line fragments are
clipped after deformation and model transform. The plane is transformed/rebased
in float64 at each mesh's world origin before float32 interpolation, preserving
small kept/discarded differences at1e9 world offsets. CPU semantic point/region
picking uses the same canonical plane; active/deformed/clipped fitting bounds
use shared polygon/segment clipping. Disabled planes and clear restore the scene.
Light/plane/shading edits write uniforms/policy and do not upload unchanged
position/index/field buffers. Face-color-only updates write their own storage.
The renderer uses eight read-only storage bindings within portable WebGPU
minimum guarantees. New owned buffers participate in existing partial-failure
cleanup and attempt-all teardown. New scene setters reject
foreign-thread/closed-viewer access before mutation; retained handle guards remain
intact. Call capture only on the owning thread of an open viewer: custom-size
capture swaps render targets before the render guard runs. `destroy` rejects a
foreign thread on an open viewer and does nothing on a closed one. Background producers use the shared thread-safe `submit_update` scheduler
and updates drain on the owning Qt thread.

## Transparency, primitives, legacy scenes and integration

Per-mesh opacity uses GPU weighted blended order-independent transparency:
depth-only geometry first, then opaque color with depth, transparent
accumulation/reveal and GPU compositing. The weight is the existing renderer's `1+3*nearness` and
alpha is bounded below1 for weighted accumulation. Transparent input order does
not determine gross color composition; opaque depth rejects occluded fragments.
This is the existing approximate weighted OIT doctrine, not exact sorted physical
refraction or exact multilayer alpha compositing. Explicit stipple uses the same
8x8 Bayer windows, builtins/generated names/phase, with matching CPU point-pick
masking. Plain opacity is blended, not silently converted to stipple.

Wide lines and point markers are GPU triangle geometry expanded in clip space.
Widths/sizes follow shared logical-pixel policy multiplied by the effective pixel
ratio. Lines use butt-ended screen-space quads; exact OpenGL round-cap/join and
fringe-antialiasing pixels are not claimed. Points use disc coverage with an
optional one-device-pixel outline. Shared point semantics keep point base colors;
nodal/element scalar coloring remains the established triangle/mapped-line
contract. Deformation, section planes, owners, selection and visibility apply.
Mapped line element fields/activity and unmapped independence remain as above.
Wide line CPU pick footprints follow retained widths and invalidate on width or
opacity edits.

`depth_only` objects write depth before opaque color without painting color.
Explicit line/point overlays and disabled line occlusion render in a final layer-
ordered alpha pass. Such overlays intentionally take screen priority; overlapping
transparent overlays use layer-ordered alpha, rather than unordered scene OIT.
Equal-depth opaque layers follow existing layer order. Mesh-line visibility and
per-mesh styles are honored without replacing position/index buffers.

The full shared legacy facade is enabled: layers, shapes, mesh/face/polygon batches,
lines, markers, text, annotation groups, thickness legend, axes/rulers and selection
HUD. Geometry generation stays in existing shared services. Chunk views retain
canonical arrays and ownership tables; replacements resize owned storage when
node/element/triangle counts change, bounds include children and unused proxies
and buffers retire. Shared animation capture/play/stop/restore APIs are enabled.
No numerical result recovery or duplicated solver/geometry truth is introduced.

Scalar/range/palette/scale/opacity/width/point-size edits preserve unchanged
position/index storage. Semantic mask changes may rebuild primitive index groups;
chunk topology/size changes legitimately recreate affected resources. The
existing partial-allocation cleanup, owner-thread/closed guards and attempt-all
teardown apply to all new buffers and transparency targets. In bitmap mode, Qt
rendering failures emit `render_error`. Exceptions in the native draw
callback are recorded in `diagnostic_snapshot()` and schedule a fallback to bitmap. Explicit WebGPU never silently changes to OpenGL/CPU.

The actual Qt ANYfem integration uses the explicit public route and can exercise
geometry/mesh/results, construction overlays, stored results and renderer
switching through shared application contracts. Acceptance binds the specific
application tests/evidence collected by the integration owner, not a blanket
claim about every project or feature. Windows Vulkan is the measured platform;
Linux Vulkan and macOS Metal physical acceptance remain unverified. GPU readback,
Qt raster HUD, CPU semantic picking and weighted-OIT approximations stay disclosed.
No release, zero-copy, speedup or freeze-prevention claim is made.

Set `ANY3DVIEW_TEST_WEBGPU=1` and run
`python tests/test_webgpu_foundation.py` and
`python tests/test_webgpu_results.py`, `python tests/test_webgpu_scene.py`,
`python tests/test_webgpu_integration.py` and `python tests/test_webgpu_primitives.py`
with the optional runtime and hardware
Vulkan/Metal. `QT_QPA_PLATFORM=offscreen` exercises GPU readback and Qt admission
without physical windows. Pure matrix/payload/fault tests remain optional-runtime
independent. Physical interaction, installed-artifact acceptance and platform
acceptance are separate. Windows Vulkan is the measured development platform;
Linux/macOS physical acceptance and full backend parity are not established.

The Windows retained-results development slice passed 14 foundation/results
checks and an independent real-Vulkan source/installed-wheel oracle covering
pixel colors, field precedence, mappings, large scalar offsets, deformation,
active-element selection, retained updates and refusal atomicity. The user also
confirmed the results demo was responsive and its controls worked. This does
not establish prevention of the original recurring slowdown: Windows had been
 restarted before these comparisons. Full ANYfem integration was pending at that milestone.

The opaque scene slice subsequently passed all 21 foundation/results/scene
checks and independent Vulkan source/installed-wheel image and policy oracles.
The user confirmed that lighting, supplied-normal, face-color, section and
deformation controls remained responsive in the scene demo. Source-module and
wheel identity plus preservation of the pre-existing tracked work were checked.
This remains Windows development acceptance, with the platform, performance,
remaining-feature and application-integration limits stated above.

Dependencies: wgpu 0.32.0 (installed Python BSD-2-Clause license), optional
PySide6 6.10 through the existing LGPL route, and Pillow. Upstream wgpu-native is
MIT/Apache-2.0; this project does not bundle the wheel/native library. A future
bundled application requires a full transitive native-notice audit. wgpu
itself requires rendercanvas (2.7.2 inspected, BSD-2-Clause), which native
presentation uses.
WGSL and Python renderer code here are original project code.

## Accelerated CPU point selection

Point/hover queries use conservative vectorized bounds rather than constructing
all Python projected primitives and a full tile index after each camera change.
Deformed world coordinates cache separately from camera projection. Dense
canonical primitive ordinals are counted in traversal order using vectorized
admission and prefix sums. Plane/near/far straddlers use the existing exact clip
helpers; nondefault semantic visibility resolves through canonical owner bindings
and caches across camera changes. Only surviving compact candidate subsets pass
through the shared canonical projection, binding and `point_hits` service. Thus
owners, filters, depth/distance, visibility/order, primitive IDs, chunks, active
masks, deformation, clipping, wide-line footprints and stipple semantics remain.
Box/lasso queries retain the full canonical projected index.
No integer GPU picking or suppressed/deferred selection is claimed.

The Windows Vulkan 60m geometry-only application fixture measured native point
queries at 2.275–2.349 seconds before this repair and 26.999–34.872 milliseconds
afterward in the same parent harness. The corresponding OpenGL route measured
5.721–8.012 milliseconds. These are fixture-specific observations, not a general
speed guarantee. The vector route still visits primitive bounds after a camera
change and can spend more time on scenes with many clipping straddlers. Exact
installed-reference comparison covered 224 public queries, including 58 positive
query results, with no differences in ordered owners, primitive/item IDs,
depth/distance or visibility. Focused tests also forbid full-scene projection on
a 51,200-triangle point-query fixture and check cache reuse/teardown. No solver or
mesher was run for this presentation investigation.

## Visual quality API

QtWebGPUViewer.set_render_quality(samples=1, gradient=False, feature_edges=False)
configures display quality without replacing scientific arrays or owners. Supported
sample counts are 1 and 4; other values are refused before mutation. Four-sample
color/depth attachments resolve opaque and weighted-transparency layers, then the
composite and overlay passes resolve to the existing readback texture. Resizing or
switching sample counts recreates attachments; close releases both resolved and
multisampled textures. Renderer diagnostics expose the effective quality settings.

Feature-edge classification is display-only, uses a fixed 30-degree crease angle
and exact coincident rendering vertices for split normals, and keeps boundaries,
unmatched lines, degenerate and nonmanifold edges. It applies to surface-outline
lines attached to triangle meshes; explicit line geometry is unchanged. Masks and
selection restore complete outlines. Camera motion reuses the retained draw cache.
Studio lighting is configured through the existing set_light/set_shading APIs.

## SSAO pipeline

set_render_quality additionally accepts ambient_occlusion='Off'|'Low'|'High',
ao_strength=0.8 (finite 0..2) and ao_radius=24 (finite 1..256 logical pixels).
Validation precedes state mutation. Library default remains Off. The renderer
reports requested and effective quality; High becomes Low during camera drag or
wheel input, with a release/settle redraw returning to High. Strength zero or no
opaque triangles turns AO off; shadows, when enabled, still run the shared passes.

A single-sample r32float view-depth prepass draws only opaque triangles with the
same active/clip/stipple admission shader and existing buffers. AO reconstructs
view-space positions and normals, samples the oriented neighborhood, then uses
horizontal/vertical depth-aware filtering. Low is half-resolution/eight taps;
High full-resolution/sixteen taps. Normal estimates lacking neighbors on either
screen axis remain neutral. The final composite applies AO to opaque coverage
before transparency and overlays. No scientific buffers or semantic picking
contracts are changed. Low/High target sets are pooled per framebuffer size;
the next active pass at a new size destroys the old sets, and close destroys all AO targets and uniform buffers.

Checks cover an exactly neutral isolated plate, visible contact shading, strength
zero, radius change, zero-opacity geometry leaving AO unchanged, interaction refinement/reuse,
clipping, resize, rejected settings without mutation and lifecycle cleanup.
ANYfem bypasses AO for numerical result fields, including a modeling preset
selected while a result contour is on screen.
