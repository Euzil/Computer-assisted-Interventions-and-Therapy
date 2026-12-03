# 3D navigation viewer

The replay and live tools share the same viewer. It uses locally bundled Three.js,
OrbitControls and OBJLoader; no frontend build, CDN or additional Python dependency
is needed.

Default live hybrid + STOP / Execute-1 uses the [reviewed demonstration catalog](DEMO_SELECTION.md).
Pass `--all-starts` to show all test starts. The header identifies the active catalog;
its arrival count describes the current run directory, not an aggregate benchmark.

- **3D** opens an oblique view of the current CT section and probe. **Plane** faces
  the section directly and follows it during playback. **Front** and **Side** are
  fixed anatomical directions; drag to orbit, scroll to zoom and right-drag to pan.
- **Cutaway**, enabled initially, removes the anatomy between the camera and the
  current imaging plane. Turning it off restores the complete translucent organs.
- **Skin** controls the translucent body surface; **Anatomy** hides all CT anatomy.
- **Plans**, enabled initially, displays every available candidate prediction:
  gold for the chosen branch, blue-grey for the other branches, and dark teal for
  the executed path. Small endpoints mark the displayed horizon. The default is
  the first **30 predicted frames**; choose **10 frames** or **All frames** in
  **Prediction horizon**. This only changes the display, not the planner.
- Predictions update at each planning round. Between rounds and at the terminal
  state, the last applicable round remains visible; **Prediction from step …**
  identifies its starting observation. Predictions are cleared while a new round
  loads, including during rapid scrubbing or case changes.
- **Inspect branches** opens the candidate comparison and predicted scene graph.
  Selecting a branch highlights its path in blue, while the planner's chosen path
  remains gold. The predicted-frame slider shows an outline of that probe plane;
  inspecting a frame beyond the displayed horizon switches to **All frames**.
- **Goals** shows evaluation goal positions and the nearest goal plane. Goal poses
  are used for display/evaluation only.
- **Labels** overlays observed segmentation on both the CT image and its 3D plane.

The anatomy OBJ files and stored probe poses use the CT world frame in millimetres.
The L15 display mesh uses the sampler viewer's alignment: scale by 1000, rotate
90 degrees about x, and offset the contact footprint from the bounding-box centre
by 73.8 mm along local z. The CT image lies in the probe's local x-z plane using
the sampler's sector angle, near radius and imaging depth. The probe mesh is a
visual aid; the image is a CT-derived slice.

Only an executed observation receives a CT texture. Imagined poses have an outline
plane, not a synthetic CT image. Slice loading rejects stale frames and mesh loading
rejects stale cases. Missing anatomy meshes fall back to the supplied CT point cloud;
missing CT assets leave the timeline and scene graphs available.

Both packaged examples include all candidate traces. Live and batch tools save
them by default. Runs produced with `--no-traces` (including the local full-test
audit replay index) show **Predictions unavailable**; their candidate scores remain
inspectable, but trajectories require a new run with trace saving enabled.

Scene metadata and allowlisted meshes are served by `sonograph/visualization/closed_loop.py`;
the renderer and controls live in `sonograph/visualization/static/viewer.js`.
The trajectory endpoint reads only saved poses for the current round. SG distance
curves and predicted graph details are loaded when a branch is inspected, keeping
normal playback independent of full candidate graph scoring.
