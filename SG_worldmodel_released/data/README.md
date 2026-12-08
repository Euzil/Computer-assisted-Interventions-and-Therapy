# Data / 数据目录

本目录包含 **24 个不同患者：20 例训练、4 例测试**。胆囊和胰腺使用相同患者划分。

| 位置 | 内容 | 病例范围 |
| --- | --- | --- |
| `ct_volumes/<case>/` | 原始 CT、合并 labelmap、源分部标签；两个器官共用 | 20 训练 + 4 测试 |
| `gallbladder_p4/cache/train.h5` | 胆囊训练 SG/位姿/动作张量 | 20 例，84,387 samples |
| `pancreas_p4/cache/train.h5` | 胰腺训练 SG/位姿/动作张量 | 20 例，38,175 samples |
| `gallbladder_p4/cache/test.h5` | 胆囊测试张量 | 4 例，17,107 samples |
| `pancreas_p4/cache/test.h5` | 胰腺测试张量 | 4 例，8,044 samples |
| `trajectory_labelmaps/<organ>/<split>/<case>/` | 从原始轨迹位姿采样的 2D 标签序列，每条轨迹一个 NPZ | 20 训练 + 4 测试 |
| `ct_demo/<organ>/` | 可视化 CT、标签、网格及支持文件 | 4 个测试病例 |
| `navigation/<organ>/` | 导航起点、目标、坐标系和点云 | 4 个测试病例，每例 30 个起点 |

因此，`ct_demo/`、`navigation/` 下只有 `00001`、`00007`、`00037`、`00093` 是正常的。
全部 24 例的体数据在 [ct_volumes/](ct_volumes/)，训练张量位于各器官的 `train.h5`，
其患者 ID 保存在 HDF5 的 `case_ids` 数据集中。

Scene Graph 训练读取 SG/位姿缓存。Label Map 训练沿用同一批 HDF5 样本索引，
并从 `data/trajectory_labelmaps` 加载逐帧标签（`tools/train.py --label-maps data/trajectory_labelmaps`）。
`tools/export_trajectory_labelmaps.py` 默认把重新生成的数据写到该目录。

The shared [CT volume collection](ct_volumes/README.md)
contains the original volume inputs for all split patients. The navigation package
continues to use the four test cases.

[运行命令](../docs/COMMANDS_zh-CN.md) · [Assets](../docs/ASSETS.md) · [Tensor format](../docs/DATA.md)
