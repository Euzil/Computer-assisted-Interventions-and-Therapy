# Data format

The release includes tensor caches, original CT/label volumes for all 24 patients,
CT demonstration data and standalone navigation resources.
See [ASSETS.md](ASSETS.md) for the release layout and verification commands.
Surface-point/pose export and packing existing SG trajectories are documented in
[data preparation](DATA_PREPARATION.md).

## Training datasets

| Target | Split | Patients | Trajectories | Waypoints | Samples |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Gallbladder | Train | 20 | 2,850 | 87,237 | 84,387 |
| Gallbladder | Test | 4 | 600 | 17,707 | 17,107 |
| Pancreas | Train | 20 | 1,687 | 39,862 | 38,175 |
| Pancreas | Test | 4 | 360 | 8,404 | 8,044 |

Counts come from the supplied dataset manifests and HDF5 sample indices. Both
targets use the same patient split. Test IDs are `00001`, `00007`, `00037`,
and `00093`.

Each `data/<organ>_p4/` includes `cache/train.h5` and `cache/test.h5`.
Normalization, schema and split metadata are in `configs/<organ>/`.
Runtime paths come from the top-level YAML configuration.

## Original CT and label volumes

`data/ct_volumes/` holds one shared copy per patient: 20 training patients and four
test patients, with the same IDs as both organs' HDF5 caches. Each case contains
`ct.nii.gz`, `labelmap.nii.gz`, and `labelmap_parts/` with the available source part
segmentations. The labelmap is the source `fused_label.nii.gz`, using the project's
fused label IDs; the part files retain their own original label spaces.

The files are copied without resampling, relabelling or recompression. All 24
CT/fused-label pairs and all part segmentation headers share the same grid within
each patient. CT/fused-label voxel arrays were read successfully; CT values were
finite and fused labels were integer IDs in the documented label set. The four
test cases are byte-identical to the existing `ct_demo/` volumes for both organs.
Hashes, original source filenames, shape, spacing, affine and split membership are
recorded in `metadata/ct_volumes.json`. See [volume layout](../data/ct_volumes/README.md).

The full collection supplies original volume assets. Training continues to use
the HDF5 caches. Navigation and its 30 starts per case remain defined for the four
test patients, so adding training CT does not expand the test menu.

## Tensor conventions

A dataset item contains:

| Field | Shape / content |
| :--- | :--- |
| `history` | 10 SG/pose states |
| `history_valid_mask` | `[10]`; real history is right aligned |
| `condition_action_vector` | `[6]`; local translation in mm, rotation vector in rad |
| `condition_action_delta_T` | `[4, 4]`; local SE(3) transform |
| `goal_sg_set` | 22 padded graph slots |
| `goal_sg_valid_mask` | `[22]`; only valid goal slots are attended |
| `future` | 10 SG/pose targets |
| `future_valid_mask` | `[10]`; real future states are left aligned |
| `future_relative_pose_T` | `[10, 4, 4]`; relative to the current history pose |

Each graph has seven anatomical node slots, 21 unordered pair slots, and a
capacity of 53 relation triplets. Node features are component count,
`bbox(x,y,w,h)`, centroid `(x,y)`, and visible-area ratio. Pair features are
horizontal displacement, relative depth, normalized distance, and adjacency
score. The three relation labels are adjacent to, left of, and superficial to.

Node labels, in slot order, are `(1, 2, 3, 4, 6, 7, 14)`. Absent discrete
indices use `-1`; validity masks control padding. Raw HDF5 values are normalized
inside the model using training-only statistics.

Gallbladder has five valid model-conditioning goals; pancreas has three.
The stopping-rule goals are loaded from `data/navigation/<organ>/<case>/goals.json`.
Goal poses are not inputs to the model.

## CT demo data

```text
data/ct_demo/<organ>/
  smoke_input.npz
  sim_data/<case>/
    input_ct_vol/
      abdomenct1k_Case_<case>_0000.nii.gz
      fused_label.nii.gz
    output_mesh/
  support/exterior_mask_cache/
```

Both organ directories contain the same four patient IDs. Some files are
duplicated across the organ packages. CT graph extraction uses the CT, fused
labels, imaging geometry, bone shadow handling, and the supplied component
filtering convention. Original training volumes are in the shared `ct_volumes/`
collection above; `ct_demo/` remains the four-patient navigation package.

## Custom inference input

`tools/infer.py --input example.npz` accepts the same layout as
`data/ct_demo/<organ>/smoke_input.npz`:

- History tensors use keys `history__<field>`.
- Goal tensors use keys `goals__<field>`.
- Masks are `history_valid_mask` and `goal_sg_valid_mask`.
- An optional `condition_action_vector` has shape `[B,6]`. Without it, the first
  saved action prototype is used for the packaged batch-one demo.

Predictions include decoded `graph__*` arrays, unprocessed `raw__*` network
outputs, node probabilities, and body-frame probe poses. The graph extraction
entry accepts a JSON world-frame 4x4 probe transform.
