# Pretrained models

`gallbladder_final.pt` and `pancreas_final.pt` are unchanged copies of the supplied
final checkpoints. Their SHA256 values are recorded in the organ YAML configs.
The loader checks those hashes before loading packaged weights. Custom training
checkpoints can be loaded with `--checkpoint`.
