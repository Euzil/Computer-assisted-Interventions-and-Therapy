# 运行命令

在 `SG_worldmodel_released/` 内执行。以下以胆囊为例；胰腺使用
`configs/pancreas.yaml`，并更换输出目录。无 GPU 时将 `--device cuda` 改为
`--device cpu` 或 `--device auto`。各入口的完整参数见 `--help`。

## 安装与检查

使用 Python 3.10+，先安装适合本机的 PyTorch，再安装项目依赖。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python tools/check_assets.py
```

完整校验所有数据文件：`python tools/check_assets.py --full`。

## 可视化

**打包示例回放**：每个器官各一条轨迹，无需重新运行模型。

```bash
# 胆囊：http://127.0.0.1:5196
python tools/view_closed_loop.py --results examples/gallbladder --port 5196
# 胰腺：http://127.0.0.1:5197
python tools/view_closed_loop.py --results examples/pancreas --port 5197
```

**全部测试病例实时运行**：每个器官 4 病例 × 30 起点，在浏览器选择 Case、Start 后点击 **Run**。

```bash
# 胆囊：http://127.0.0.1:5230
python tools/live_closed_loop.py --config configs/gallbladder.yaml \
  --all-starts --device cuda --port 5230 --output outputs/live/gallbladder_all
# 胰腺：http://127.0.0.1:5231
python tools/live_closed_loop.py --config configs/pancreas.yaml \
  --all-starts --device cuda --port 5231 --output outputs/live/pancreas_all
```

同时启动服务请使用不同终端和端口。省略 `--all-starts` 并更换输出目录可进入精选演示。
`Plans` 默认显示预测分支：金色为选中分支，蓝灰色为其他候选；可切换 10/30/全部帧。
实时和批量运行均默认保存预测分支，`--no-traces` 会关闭保存。
更多操作见 [可视化指南](VISUALIZATION.md)。

## 批量闭环实验

默认运行全部 120 个测试起点，再回放输出：

```bash
python tools/run_closed_loop.py --config configs/gallbladder.yaml \
  --device cuda --output outputs/gallbladder_test
python tools/view_closed_loop.py --results outputs/gallbladder_test --port 5200
```

- 单一起点：在运行命令中添加 `--cases 00037 --starts 25`，并使用新输出目录。
- 补跑：添加 `--resume`，跳过已有 `episode.json` 的回合；不恢复回合中间步骤。
- 修改代码、配置或实验协议后，使用新输出目录。

## 训练与评估

训练直接读取已打包的 SG 缓存，从头训练世界模型；默认 30 epochs、batch size 256。

```bash
# 单 batch 训练检查
python tools/train.py --config configs/gallbladder.yaml --smoke-test \
  --batch-size 2 --device cuda --output outputs/train_smoke/gallbladder

# 正式训练
python tools/train.py --config configs/gallbladder.yaml \
  --device cuda --output outputs/train/gallbladder

# 评估打包权重
python tools/evaluate.py --config configs/gallbladder.yaml --device cuda \
  --split test --output outputs/gallbladder_losses.json
```

训练权重保存在输出目录的 `checkpoints/last.pt` 和 `checkpoints/final.pt`。
恢复训练时，在原训练命令后添加 `--resume outputs/train/gallbladder/checkpoints/last.pt`，
保持原训练参数和总 epochs。评估新权重时，添加
`--checkpoint outputs/train/gallbladder/checkpoints/final.pt`。
评估输出为 SG/位姿损失；导航成功率通过闭环实验统计。

## 推理、分支预测与 SG 提取

```bash
# 单次模型推理
python tools/infer.py --config configs/gallbladder.yaml \
  --device cuda --output outputs/gallbladder_prediction.npz

# 离线预测 8 条候选分支
python tools/imagine.py --config configs/gallbladder.yaml \
  --device cuda --output outputs/gallbladder_imagination

# 从测试病例的 CT 截面提取 SG
python tools/extract_scene_graph.py --config configs/gallbladder.yaml \
  --case 00037 --output outputs/gallbladder_scene_graph.json
```

推理和分支预测默认读取示例输入，可通过 `--input` 指定 NPZ。
离线分支输出不能直接用于闭环回放。SG 提取默认使用第一个保存的目标位姿，
可通过 `--pose` 指定 4×4 世界坐标变换矩阵 JSON。输入格式见 [数据说明](DATA.md)。

## 表面采样与数据集打包

```bash
python tools/sample_surface.py --case 00037 --output outputs/surface/00037
python tools/build_dataset.py --source path/to/trajectory_sg \
  --schema configs/gallbladder/graph_schema.json --output outputs/dataset
```

第一条导出皮肤点和扫描位姿；第二条需要已有的 SG/位姿/动作轨迹 JSON。
原始专家轨迹生成器尚缺失，两个入口不能直接串联。输入格式见 [数据准备](DATA_PREPARATION.md)。

## 开发检查

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
ruff check sonograph tools tests
```

可视化无需 npm 安装或前端构建。

原始 CT 和标签位于 `data/ct_volumes/`，共 24 例（20 训练 + 4 测试）；
训练/测试缓存位于 `data/<organ>_p4/cache/`。导航使用固定的 4 个测试病例，
详见 [数据目录](../data/README.md)。
