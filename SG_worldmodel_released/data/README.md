# Data / 数据目录

本目录包含 **24 个不同患者：20 例训练、4 例测试**。胆囊和胰腺使用相同患者划分。

| 位置 | 内容 | 病例范围 |
| --- | --- | --- |
| `ct_volumes/<case>/` | 原始 CT、合并 labelmap、源分部标签；两个器官共用 | 20 训练 + 4 测试 |
| `gallbladder_p4/cache/train.h5` | 胆囊训练 SG/位姿/动作张量 | 20 例，84,387 samples |
| `pancreas_p4/cache/train.h5` | 胰腺训练 SG/位姿/动作张量 | 20 例，38,175 samples |
| `gallbladder_p4/cache/test.h5` | 胆囊测试张量 | 4 例，17,107 samples |
| `pancreas_p4/cache/test.h5` | 胰腺测试张量 | 4 例，8,044 samples |
| `ct_demo/<organ>/` | 可视化 CT、标签、网格及支持文件 | 4 个测试病例 |
| `navigation/<organ>/` | 导航起点、目标、坐标系和点云 | 4 个测试病例，每例 30 个起点 |

因此，`ct_demo/`、`navigation/` 下只有 `00001`、`00007`、`00037`、`00093` 是正常的。
全部 24 例的体数据在 [ct_volumes/](ct_volumes/)，训练张量位于各器官的 `train.h5`，
其患者 ID 保存在 HDF5 的 `case_ids` 数据集中。

Training consumes the SG/pose caches. The shared [CT volume collection](ct_volumes/README.md)
contains the original volume inputs for all split patients. The navigation package
continues to use the four test cases.

[运行命令](../docs/COMMANDS_zh-CN.md) · [Assets](../docs/ASSETS.md) · [Tensor format](../docs/DATA.md)
