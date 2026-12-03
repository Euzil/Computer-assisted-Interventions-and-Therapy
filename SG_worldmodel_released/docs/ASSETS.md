# Assets

The local release contains real copies, with no parent-directory symlinks:

| Path | Content |
| --- | --- |
| `data/<organ>_p4/cache/{train,test}.h5` | SG/pose history, action, target SG, future targets |
| `data/ct_volumes/<case>/` | Shared original CT, fused labelmap and available source part segmentations for 20 train / 4 test patients |
| `data/ct_demo/<organ>/` | Four CT cases, fused labels, mesh/support assets and smoke inputs |
| `data/navigation/<organ>/<case>/` | 30 starts, goal SGs/poses, body frame and visualization point cloud |
| `checkpoints/<organ>_final.pt` | Original model weights |
| `examples/<organ>/` | One complete, selected replay with candidate predictions |

Both organs use the same 20 train / 4 test patient split. Train samples:
84,387 gallbladder; 38,175 pancreas. Test samples: 17,107 and 8,044.
Original CT and labelmaps for all 24 patients are included in `data/ct_volumes/`.
Training uses the supplied tensor caches. The four-case `ct_demo/` and `navigation/`
directories retain the fixed navigation test protocol. File provenance, patient
splits, NIfTI geometry and label IDs are recorded in `metadata/ct_volumes.json`.

`metadata/assets.json` records each asset's size and SHA256. Run
`python tools/check_assets.py --full` to verify everything, or omit `--full` for
size checks plus HDF5/model hashes. Model and STOP checks are also enforced at runtime.

For a source-only Git release, the ignored `data/`, `checkpoints/*.pt` and example
payloads need separate distribution. Extract packages into the exact paths above.
No public download URLs have been invented: attach the approved asset packages and
add their actual URLs when publishing. Keep dataset/model terms with those packages.

Navigation resource JSON is a packaging change only. Goal order, start poses, and
body-frame registrations are preserved. Goal poses are for visualization/evaluation;
the planner and model receive goal SGs only. The navigation resource files avoid any
runtime dependency on the old `results/precomputed` directory.

The viewer uses the existing OBJ anatomy surfaces in each case’s `output_mesh/`.
Missing viewer surfaces for gallbladder case 00037 and pancreas case 00007 were
copied from the same case in the other organ package after verifying byte-identical
CT and fused-label files. These 16 additional files are included in the inventory.
No surface reconstruction or CT resampling was performed.
