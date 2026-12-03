# SonoGraph-WM 发布版

本目录包含独立可运行的代码、数据、原预训练权重和示例回放。默认方法为
**SG 目标匹配 + 最短预测路径 / 最近 SG 回退 + 真实观测 STOP**。

[全部运行命令](docs/COMMANDS_zh-CN.md) · [数据目录](data/README.md) · [可视化操作](docs/VISUALIZATION.md)

![导航界面](docs/images/viewer.png)

## 安装

使用 Python 3.10 或以上版本，先安装适合本机的 PyTorch，再执行：

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python tools/check_assets.py
```

所有数据均位于本目录，无需访问上级研究目录。`data/ct_volumes/` 包含
20 例训练 + 4 例测试的 CT、合并 labelmap 和源分部标签，两个器官共用这一套。
训练读取 `data/<organ>_p4/cache/train.h5`，其中包含 20 例的 SG/位姿/动作张量。
数据说明见 [ASSETS.md](docs/ASSETS.md)。

`tools/sample_surface.py` 导出皮肤点和扫描位姿，`tools/build_dataset.py` 将已有的
SG/位姿/动作轨迹打包为 HDF5。命令与输入格式见 [数据准备](docs/DATA_PREPARATION.md)；
原始专家轨迹生成器尚未包含。

## 可视化

```bash
# 胆囊示例回放
python tools/view_closed_loop.py --results examples/gallbladder --port 5196
# 胰腺示例回放
python tools/view_closed_loop.py --results examples/pancreas --port 5197
# 浏览器选择病例和起点，实时运行
python tools/live_closed_loop.py --config configs/pancreas.yaml --device cuda --port 5198
```

以上两个打包回放各只有一个病例。要查看完整四个测试病例、每例 30 个起点，使用：

```bash
# 在不同终端分别运行
python tools/live_closed_loop.py --config configs/gallbladder.yaml \
  --all-starts --device cuda --port 5230 --output outputs/live/gallbladder_all
python tools/live_closed_loop.py --config configs/pancreas.yaml \
  --all-starts --device cuda --port 5231 --output outputs/live/pancreas_all
```

打开对应端口，选择 Case/Start 后点 **Run**。候选预测默认保存；需要分支可视化时
保留默认设置。`--no-traces` 会关闭预测轨迹保存。全部命令及输出位置见
[运行命令手册](docs/COMMANDS_zh-CN.md)。

两个器官使用同一界面，支持：

- 浅色三维场景、CT 解剖表面和真实探头；CT 截面与探头位姿同步，可自由旋转或切换正面、侧面、切面视角。
- `Cutaway` 沿当前 CT 平面剖开解剖结构；`Skin` 切换半透明体表。`Goals` 显示评估用目标位置及最近目标切面。
- `Plans` 默认显示当前规划轮次的全部可用预测分支：金色为选中分支，蓝灰色为其他候选。默认显示前 30 帧，可切换 10 帧或完整轨迹；终点保留最后一轮预测，并标明起始步。
- 当前 CT 切面与标签叠加；观测、目标和预测 SG。
- 独立显示 STOP 连续计数、完整 SG 匹配和评估用位姿误差。
- 逐帧查看、变速播放、跳转到达帧，以及可切换指标的轨迹图。
- 展开候选分支，查看选择原因、预测 SG 和匹配距离。

方向键切换实际帧，空格播放，Shift + 方向键切换预测帧。
渲染与坐标说明见 [可视化指南](docs/VISUALIZATION.md)。
默认实时演示展示每个器官 4 个经审查的起点；追加 `--all-starts` 可访问全部
4 个测试病例、每例 30 个起点。打包回放为胆囊 `00037 / 025`（29 步）与
胰腺 `00001 / 007`（15 步）。[筛选依据与检查范围](docs/DEMO_SELECTION.md)
有完整说明。正式测试数据、批量评测入口及 `benchmarks/` 中的整体结果保持完整。

## 训练、推理和闭环

```bash
python tools/infer.py --config configs/gallbladder.yaml
python tools/train.py --config configs/gallbladder.yaml --smoke-test --batch-size 2
python tools/train.py --config configs/gallbladder.yaml --device cuda
python tools/run_closed_loop.py --config configs/gallbladder.yaml \
  --cases 00007 --starts 7 --device cuda --output outputs/trial
python tools/view_closed_loop.py --results outputs/trial
```

胰腺使用 `configs/pancreas.yaml`。省略 `--cases` 和 `--starts` 会执行 4 病例 × 30 起点。
默认执行一步后重新规划，最多 120 步。历史原默认策略和无回退的严格 SG 策略位于
`configs/baselines/`。模型结构、原权重和冻结 STOP 规则保持原值。

现有混合模式评测为每器官 20 回合：胆囊 STOP 成功 15/20（75%），胰腺 17/20（85%）。
完整 SG 曾达标分别为 2/20 和 1/20；这些指标采用不同判据。
后续全量核查已完成每器官 120 回合，STOP 成功分别为胆囊 78/120、胰腺 109/120。
逐回合记录见 `metadata/demo_review.json`，汇总见 [DEMO_SELECTION.md](docs/DEMO_SELECTION.md)。
`benchmarks/` 保留原 20 回合子集；原始 CT 的加入不改变训练/测试划分。

## 目录

`sonograph/` 核心实现；`tools/` 命令入口；`configs/` 配置；`data/` 数据；
`checkpoints/` 权重；`examples/` 回放；`benchmarks/` 精简评测；`tests/` 测试。
本地重训和诊断过程、历史大体积轨迹、旧回放器及研究备份保留在上级研究目录。

[英文说明](README.md)包含更多命令；[导航协议](docs/NAVIGATION.md)说明匹配与停止条件。
`LICENSE` 仍保留原项目的待定说明，正式公开发布前需要由项目负责人确定许可。
