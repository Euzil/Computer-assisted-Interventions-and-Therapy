# SonoGraph 世界模型工作报告

2026 年 12 月 8 日

## 当前工作

在胆囊和胰腺两项机器人超声任务上，比较 Scene Graph 与 2D Label Map 两种解剖表示。核心问题是**哪种模型预测的探头位姿，能从同一病例的 3D 标签体切出更接近真值的目标器官视图**。

两种模型使用相同的病例划分、历史窗口、当前动作和未来预测步长。Scene Graph 模型学习未来图结构和探头位姿。Label Map 版本把图输入和图预测头换成图像编码器和像素分类头，保留时序 Transformer、目标条件和位姿预测。Label Map 模型的训练配置为 30 轮、有效 batch size 256、标签分辨率 96×128。

## 数据和进度

| 项目 | 当前状态 |
|---|---|
| 病例与原始轨迹 | 已对齐 24 例的原始 CT、3D 标签体、病例坐标系和轨迹。两器官共用 20 例训练、4 例测试的划分。 |
| 2D 标签数据 | 已用原始逐帧位姿对 3D 标签体做最近邻采样，共 5,497 条轨迹，现位于 `data/trajectory_labelmaps/`。 |
| 模型训练 | 胆囊和胰腺 Label Map 模型均完成 30 轮训练。已保存最终检查点和测试报告。对照使用项目发布的 Scene Graph 检查点。 |
| 配对评估 | 两个器官均已完成全测试集位姿切片评估，并生成单样本对照图。 |
| 后续工作 | 按病例和步长分析配对差异。在获得 Label Map 闭环入口后，再用相同起点验证导航成功率和到达步数。 |

| 器官 | 训练轨迹 | 测试轨迹 | 训练样本 | 测试样本 |
|---|---:|---:|---:|---:|
| 胆囊 | 2,850 | 600 | 84,387 | 17,107 |
| 胰腺 | 1,687 | 360 | 38,175 | 8,044 |

## 结果与指标口径

全测试集评估对每个模型的预测位姿分别切片，并用相同的扇形网格、同一份 3D 标签体和同一个参考帧计算目标器官的 Dice、IoU。每个步长只对真值切片中目标器官可见的帧计算逐帧均值。平移和旋转误差用来诊断单帧差异。

| 器官 | 步长 | 计分帧数 | Scene Graph Dice | Label Map Dice |
|---|---:|---:|---:|---:|
| 胆囊 | +1 | 12,515 | 0.9011 | 0.8856 |
| 胆囊 | +5 | 11,314 | 0.7990 | 0.8023 |
| 胆囊 | +10 | 9,478 | 0.6883 | 0.6829 |
| 胰腺 | +1 | 7,976 | 0.9019 | 0.9046 |
| 胰腺 | +5 | 6,605 | 0.7802 | 0.7488 |
| 胰腺 | +10 | 4,904 | 0.6222 | 0.6004 |

胆囊的两个模型在 +5、+10 的平均 Dice 差距均小于 0.006。胰腺在 +1 接近，Scene Graph 在 +5 和 +10 分别高 0.0314 和 0.0218。差异的来源和闭环导航效果仍待验证。

Label Map 模型直接输出的像素掩膜另有测试指标，胰腺标签 Dice 为 **0.4521**，胆囊标签 Dice 为 **0.3633**。这两个分数衡量直接生成的掩膜，使用各自训练目录中的 `test_losses.json`。上表衡量预测位姿所切出的视图，使用各自配对评估目录中的 `summary.json`。

## 项目结构

| 路径 | 用途 |
|---|---|
| `data/ct_volumes/`、`data/navigation/body_frames/` | 原始 CT、3D 标签体与病例坐标变换 |
| `data/{gallbladder,pancreas}_p4/cache/` | HDF5 轨迹、动作、位姿及训练和测试样本索引 |
| `data/trajectory_labelmaps/<organ>/<split>/<case>/` | 按原始轨迹导出的 2D 标签数据 |
| `checkpoints/{gallbladder,pancreas}_final.pt` | 发布的 Scene Graph 对照模型 |
| `outputs/<organ>_label_maps/` | Label Map 最终检查点、训练日志、TensorBoard 事件和测试报告 |
| `outputs/<organ>_pose_dice_test/` | 全测试集配对评估的 `summary.json` 和 `per_sample.csv` |
| `outputs/gallbladder_sample_11890/`、`outputs/pancreas_same_trajectory/` | 单样本对照图、指标与切片数组 |

## 当前可用的脚本命令

以下命令在项目服务器执行。先进入项目目录。

```bash
cd /home/youran/Computer-assisted-Interventions-and-Therapy/SG_worldmodel_released
```

### 重新导出轨迹标签

导出器默认写入 `data/trajectory_labelmaps`。若要重新生成以供核对，用独立的输出目录保存新版本。

```bash
OMP_NUM_THREADS=2 .venv/bin/python tools/export_trajectory_labelmaps.py \
  --organ all --split all --output data/trajectory_labelmaps_reexport
```

小规模检查可在同一命令中改用 `--organ pancreas --split test --case 00001 --limit-per-case 1`，并指定单独的输出目录。

### 训练和检查训练入口

两个启动脚本可分别放到后台，自动跳过已完成或正在运行的任务，未完成时从已有的 `last.pt` 续训。

```bash
bash tools/train_gallbladder_label_maps.sh
bash tools/train_pancreas_label_maps.sh
```

需要新开独立实验时，指定新的输出目录。下面以胰腺为例。

```bash
OMP_NUM_THREADS=2 .venv/bin/python -u tools/train.py \
  --config configs/pancreas.yaml --device cuda \
  --label-maps data/trajectory_labelmaps \
  --output outputs/pancreas_label_maps_new
```

只验证一次前向、反向和更新时，可在上面的命令中追加 `--smoke-test --batch-size 2`。旧检查点中的数据路径会解析到迁移后的目录。

### 全测试集双模型比较

```bash
for organ in gallbladder pancreas; do
  OMP_NUM_THREADS=2 .venv/bin/python -u tools/compare_scene_graph_slices.py \
    --config "configs/${organ}.yaml" --all-test --device cuda --horizons 1 5 10 \
    --label-map-checkpoint "outputs/${organ}_label_maps/checkpoints/final.pt" \
    --output "outputs/${organ}_pose_dice_test"
done
```

两项评估可独立运行。结果写入指定目录下的 `summary.json` 和 `per_sample.csv`。若要保留已有汇总版本，使用新的输出目录名。

### 选择测试样本并生成单样本图

选择器会列出样本编号、病例、轨迹、起始帧和可用预测步长。下面选胆囊病例 `00037` 的样本 `11890`，从第 42 帧预测第 43、47、52 帧。

```bash
.venv/bin/python tools/compare_scene_graph_slices.py \
  --config configs/gallbladder.yaml --list-samples --case 00037 | less -S

OMP_NUM_THREADS=2 .venv/bin/python tools/compare_scene_graph_slices.py \
  --config configs/gallbladder.yaml --sample-index 11890 --horizons 1 5 10 \
  --label-map-checkpoint outputs/gallbladder_label_maps/checkpoints/final.pt \
  --output outputs/gallbladder_sample_11890
```

按 `q` 退出样本列表后执行画图命令。切换为胰腺时，配置和检查点路径都改为 `pancreas`，并按胰腺样本表选择编号。例如，样本 `35` 是病例 `00001` 的第 9 帧。单样本输出包括 `comparison.png`、`metrics.json` 和 `slices.npz`。

### 查看训练曲线

服务器上的统一 TensorBoard 使用端口 `6008`。在本机终端通过能登录服务器的 SSH 地址转发。下面是校园网或校园 VPN 下的命令。

```bash
ssh -N -L 6008:127.0.0.1:6008 youran@10.152.246.23
```

访问 [localhost:6008](http://localhost:6008)，在 **Time Series → Runs** 选择 `gallbladder` 或 `pancreas`。总损失是 `train/total`，像素交叉熵是 `train/pixel_ce`。如果服务器服务已经停止，在服务器上恢复：

```bash
systemctl --user start training-tensorboard-overview \
  sonograph-gallbladder-tensorboard-feed \
  sonograph-pancreas-tensorboard-feed
```
