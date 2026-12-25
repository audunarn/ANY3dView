# Integrated WebGPU display controls

The renderer requires Vulkan on Windows/Linux and Metal on macOS. It never selects Direct3D. CPU semantic selection remains authoritative. These controls change display policy and preserve original coordinates, scalar arrays and owner identifiers.

- `set_section_box(center, half_extents, orientation=(0,0,0,1), enabled=True)` uses a normalized xyzw quaternion. Its six inward planes intersect the optional legacy section plane. Rendering, transparent and AO depth passes, point/region picking, clipped scene bounds and exports use that same intersection. `clear_section_box()` removes only the box. The HUD exposes six face handles, a center translation handle and RX/RY/RZ local-axis rotation handles. Drag a rotation handle around the projected center. Escape/focus loss restores the starting box.
- `set_contours(mode='Continuous', levels=(), zero_contour=False, threshold=None)` supports Continuous, Banded and Isolines. Levels are strictly increasing original scalar values, at most 16. Empty noncontinuous levels use nine evenly spaced boundaries. Threshold is `{'direction':'above'|'below','value':number}`. Invalid fields retain the configured invalid color. No scalar interpolation values are written back or fabricated.
- `set_selection_outline(enabled=True, through_geometry=False)` draws GPU edges around selected/preselected faces. Through geometry uses a separate depth-independent overlay pass. CPU semantic owners and selection remain unchanged.
- `set_shadows(quality='Off', strength=.5)` supports Off/Low/High, off by default. The current soft directional implementation traces visible screen depth toward the configured light and filters the result; offscreen and hidden casters are unavailable. It is a visual contact-shadow approximation, not a complete shadow-map solution. Numerical contours should disable shadows in the application.
- `set_cut_caps(enabled=True, hatch=True, provider=None)` requires an explicitly installed owner-qualified closed-volume provider. A provider receives `(viewer, planes)` and returns `CutCap(mesh, source_handle, owners)`. Every mesh is neutral triangles with no displacement/scalar fields, the source handle must belong to this viewer, and owners use the existing semantic owner table. Validation precedes replacement. Caps participate in GPU clipping, picking, SSAO, capture and selection; source visibility hides derived caps. No provider means enabled caps refuse explicitly. Structural shells are not inferred to be solids.

`any3dview.webgpu.caps.box_volume_cap_provider(volume, source_handle, owner)` adapts canonical `ANYgeometry.volume_cut.BoxVolume` through its qualified display-cap API. The caller certifies the association between the world-coordinate BoxVolume and displayed source; owner is its `PickBinding`. The adapter triangulates convex output polygons for display, preserves owner identity and never supplies numerical scalar values. A transformed/deformed retained source requires an owner-updated custom provider.

`capture_image(width=None, height=None)` renders the requested offscreen framebuffer dimensions. An omitted dimension preserves current surface aspect; neither supplied uses current framebuffer dimensions. The renderer uses requested aspect in its camera matrix and restores the dimension override in `finally`. Images are not enlarged from a lower resolution.

`set_present_method('bitmap'|'native'|'auto')` uses bitmap by default and for auto. Native is an optional rendercanvas Qt screen-surface prototype. Scene textures remain on the GPU; the same QPainter HUD is uploaded as a separate transparent texture. Explicit native failure reports diagnostics and retains or falls back to bitmap. Native is not promoted automatically: platform, capture/HUD and frame measurements are required. `diagnostic_snapshot()` reports actual method, presentation error and native frame count. Rendercanvas remains optional; no global installation is required.

ViewerState stores box and display policy additively. Providers and scene geometry remain application-owned and are not serialized; a restored enabled cap state requires reinstallation by the owner. Native presentation is explicitly selected after candidate validation rather than during portable state restoration.

Custom capture validates the actual device texture dimension and a 2 GiB temporary
attachment estimate before detaching the live targets or allocating output. The
estimate includes multisampled color/depth plus enabled AO/shadow workspace. 4K at
4x MSAA remains admitted; oversized requests are refused with guidance to reduce
resolution or antialiasing. This is an allocation admission ceiling, not a claim
about available VRAM or measured memory savings.
