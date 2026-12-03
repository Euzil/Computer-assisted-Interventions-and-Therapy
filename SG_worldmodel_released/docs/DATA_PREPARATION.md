# Data preparation

Two tools expose the available preprocessing code: CT/label-map surface sampling
and HDF5 packing of existing SG/pose/action trajectories. The original expert
trajectory generator between these stages is not present in the supplied sources.
The packaged training caches remain ready to use.

## Surface points and scan poses

```bash
python tools/sample_surface.py --case 00037 --output outputs/surface/00037
```

The tool reads `data/ct_volumes/<case>/ct.nii.gz` and `labelmap.nii.gz`; all 24
patients can be selected. `--data-root` accepts another collection with this
layout. CT and labels must have matching dimensions and voxel-to-world affines.
Labels use the project's fused dictionary, with skin at ID 13.

It reuses `sonograph/scene_graph/slice_sampler.py`: sample skin voxels, fit the
shell, scan axial/angular coordinates, project probe poses toward the skin, and
filter base poses by centre contact. Outputs are:

| File / NPZ key | Content |
| --- | --- |
| `manifest.json` | Input paths, settings, fitted shell and sample counts |
| `surface_samples.npz`: `skin_points_world_mm` | Sampled Skin=13 voxels, `[P,3]` |
| `pose_world_T` | Contact-filtered base poses, `[N,4,4]` |
| `variant_pose_world_T` | Base pose plus local rotation variants, `[N,V,4,4]` |
| `axial_mm_theta_rad` | Shell coordinates corresponding to the base poses, `[N,2]` |

Coordinates are RAS world millimetres. Point sampling uses the original fixed
seed; rotation variants follow the configured seed. Variants are not independently
contact-filtered. Ordered scan poses are sampling locations, not goal-directed
expert trajectories: transitions between them have no execution-validity guarantee.

Use `--settings sampler.json` to override existing sampler settings, for example:

```json
{
  "mode_2": {"axis_step_mm": 6.0, "theta_step_deg": 4.0},
  "random_local_rotation_per_pose": {"enabled": false}
}
```

`initial_position_mm` and `initial_rotation_deg` set the original sampler's anchor.
The effective settings are saved in the manifest. Sampling creates no files in
the input volume collection.

## Pack existing trajectories

Given a directory of SG/pose/action trajectory JSON files:

```bash
python tools/build_dataset.py --source path/to/trajectory_sg \
  --schema configs/gallbladder/graph_schema.json --output outputs/dataset
```

`path/to/trajectory_sg` is an input you supply, not a bundled directory or the
output of `sample_surface.py`. Its layout is:

```text
trajectory_sg/
  manifest.json
  trajectories/<case>/<trajectory_id>.json
  goal_sg_sets/<case>.json
```

The manifest defines the patient split, for example:

```json
{"train_cases": ["00018"], "test_cases": ["00037"]}
```

Use the intended split for your experiment; the example is deliberately small.
Case IDs are five-digit strings. Both splits must be nonempty and disjoint.
An optional `cases` list must contain exactly those IDs as `{"case_id": "00018"}`
records. `--manifest` selects a differently named manifest; the historical
`P3V2_DATASET_MANIFEST.json` filename is also detected. If supplied, source audit
status must be `PASS` and `all_checks_pass` must be true.

Each trajectory contains `trajectory_id` (matching its filename),
`terminal_goal_id`, and at least two ordered `frames`. Each frame has:

| Field | Meaning |
| --- | --- |
| `frame_idx` | Consecutive index starting at zero |
| `pose_body_T` | 4×4 body-frame probe pose |
| `observable_graph` | Clean SG with `nodes`, `triplets`, `pair_features` |
| `has_next_action` | True except for the final frame |
| `delta_next_T` | Local 4×4 action: `pose[t] @ delta_next_T == pose[t+1]` |
| `delta_translation_local_mm` | Action translation, three values |
| `delta_rotvec_local_rad` | Action rotation vector, three values |

The final frame may omit the three action fields. Each goal file has a `goals`
list whose entries contain a unique `goal_id` and `observable_graph`. The terminal
goal must occur in that patient's list. SG fields follow [DATA.md](DATA.md);
`sonograph/data/graph.py` defines their tensor order. World-frame sampled poses
must first be registered to the intended body frame before creating trajectories.

The builder writes `cache/train.h5`, `cache/test.h5`, `graph_schema.json`,
`normalization.json`, `sample_index.jsonl`, and `manifest.json`. It preserves the
original H10/F10 windows, padding masks, local actions and goal SG conditioning.
Normalization, including future relative translations, uses training patients
only. Splits and expected sample counts come from the inputs. Invalid action/pose
alignment, patient overlap, insufficient schema capacity and nonempty output
directories are rejected.

Providing `--schema` preserves the released model's vocabulary order and tensor
capacities. Without it, capacities and vocabularies are inferred from the inputs.
To train on the new caches, copy an organ YAML and update `dataset`,
`normalization` and `graph_schema` to the output paths. If you inferred a different
schema, also adapt the model dimensions in `model_config`. Use the new training
normalization rather than the packaged statistics.

## Code provenance

- `sonograph/scene_graph/slice_sampler.py` retains the original
  `ct_labelmap_slice_sampler.py` sampling functions.
- `sonograph/data/build_dataset.py` adapts
  `build_p4v2_joint_future_sg_pose_dataset.py`, sharing graph packing with the
  existing release and replacing historical fixed paths, splits and counts.
- Clean SG extraction is in `sonograph/scene_graph/clean.py` and `extractor.py`.
- The absent upstream expert trajectory generators are not exposed as runnable
  tools. Surface exports do not regenerate the packaged expert dataset by themselves.
