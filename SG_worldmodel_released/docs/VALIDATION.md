# Release verification

- 98 tests passed with the local assets.
- An earlier source-only copy in /tmp: 76 passed, 12 asset-dependent tests skipped.
- All 878 asset hashes passed, including the added CT collection; original model, matching, selection and STOP source
  files retained identical SHA256 values.
- CPU model inference and a two-sample training forward/backward/optimizer check passed.
- GPU closed-loop reruns: gallbladder case 00037/start 025 reached STOP at step 29;
  pancreas case 00001/start 007 reached STOP at step 15. Every executed pose and
  selected branch matched the original saved episodes exactly.
- Browser checks at 1440×1100 and 390×844: no horizontal page overflow or JavaScript
  exceptions. Verified labels, camera views, branch selection, predicted SG,
  playback speeds and arrival jump.
- Live pancreas case 00001/start 007 reached STOP in 15 steps. The curated menu
  exposed four starts; `--all-starts` exposed all 120 starts. A hidden start was
  rejected by the curated live API before execution.
- Earlier repeat-run/stop checks preserved the previous episode and excluded the
  interrupted run from completed trial counts.

These two reruns verify the packaging/refactor and are not new aggregate benchmark
estimates. See `metadata/release_validation.json` for the recorded checks and
`benchmarks/` for the existing 20-trial-per-organ results.

The earlier 2026-11-30 visualization revision was checked in both replay modes and live
pancreas navigation. All four cases expose eight anatomy surfaces. Cutaway, skin,
anatomy, plan and goal toggles were exercised, with no browser script errors.
That live example reached STOP at step 18. The model, planning and frozen
STOP files retain their recorded hashes.

The subsequent all-start review covered all 240 initial views, 32 goal views and
240 complete episodes (40 previous + 200 new), totaling 11,182 observed frames.
Fresh CT observations, contact checks, recomputed STOP and world/body coordinate
consistency passed. All 240 endpoint views were inspected, and the browser loaded
all 480 initial/final observations with anatomy surfaces and no JavaScript errors.
A viewer bug found during this sweep was fixed: switching from a longer episode
to a shorter one now resets the active frame before camera framing. The complete
240-start browser sweep exercises this transition; all 88 Python tests passed.
All-start STOP arrivals were 78/120 for gallbladder and 109/120 for pancreas.
See [demo selection](DEMO_SELECTION.md) and `metadata/demo_review.json` for every
review decision, full coverage and the separate original subset benchmark counts.

The candidate-trajectory update was checked through all 46 observed states of the
two packaged examples, including terminal deep links. All available branches are
visible by default, with 10/30/all display horizons. Browser checks covered delayed
responses during scrubbing, intermediate states between planning rounds, empty or
missing traces, branch inspection, and desktop/mobile layouts. Normal playback
showed consecutive prediction rounds without stale trajectories. Pose loading is
independent of SG scoring; the trajectory API test checks registration, cache
invalidation and missing files. All 89 Python tests and Ruff passed.

A real live pancreas case 00001/start 007 run displayed successive prediction
rounds and reached STOP at step 15. Every executed pose and selected branch matched
the packaged episode exactly. Model, planning and STOP source hashes are unchanged.
Checks are recorded under `prediction_trajectory_visualization` in
`metadata/release_validation.json`.

The original-volume addition includes all 24 split patients: 24 CTs, 24 fused
labelmaps and 210 available source part segmentations (258 new files). Each copied
file matches its source SHA256. CT/fused-label arrays are readable; dimensions and
affines agree within each pair and with each part segmentation. CT values are
finite, and fused labels contain integer IDs from the project's label dictionary.
The four test pairs also match both existing organ demonstration packages
byte-for-byte. The full asset check passed for all 878 registered files.
Patient IDs were checked against both organs' train/test HDF5 caches.

The [Chinese command reference](COMMANDS_zh-CN.md) covers all 11 public tool
entry points. Each `--help` invocation passed; all 27 distinct documented tool
commands across that guide, data preparation and the two READMEs passed argument parsing without
starting training, inference or navigation. Local documentation links were checked.

The data-preparation tools were checked on real CTs and a small synthetic
trajectory fixture. Surface export produced 120,000 skin points per case and
1,818 / 4,332 base poses for test case 00037 / training case 00018. Case 00037's
points, 1,818 base poses and 7,272 base/rotation-variant poses match the archived
sampler exactly. Both splits of the 17-sample packing fixture match all 80 HDF5
arrays produced by the archived packer. The generated caches also passed one
CPU training forward/backward/update using a small model with the released tensor
dimensions. Nine new tests cover these interfaces, coordinate alignment, temporal
windows, train-only statistics, invalid actions, patient overlap and output
preservation. All 98 tests and Ruff passed. No expert trajectory generator was
reconstructed, and the packaged training caches were not regenerated.
