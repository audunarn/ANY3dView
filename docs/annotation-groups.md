# Temporary annotations and display outlines

`with viewer.annotation_group() as group:` captures new retained mesh submissions and world text added in that context. Existing scene objects are not included. `group.remove()` removes only captured objects and is idempotent. An exception leaving the context removes the partial group. Nested groups own their nested additions as well; removing either group never removes earlier, unrelated objects. Clearing the viewer remains valid; group removal afterward is safe.

`viewer.add_faces(polygons, outline_groups=labels)` accepts one hashable display-surface label per polygon. Within each declared group and retained batch (faces with the same style and color), exactly coincident display vertices share outline identity, suppressing internal subdivision edges both in ordinary outlines and selection highlighting. WebGPU selected-face outlines ignore the labels and join all coincident vertices. This changes neither mesh positions/connectivity nor picking ownership. Labels are sliced with style/color batches. Omit `outline_groups` to retain the existing independent-polygon boundaries, including finite element outlines.

This API concerns presentation lifetimes and display boundaries. It does not establish geometry or mesh conformity.
