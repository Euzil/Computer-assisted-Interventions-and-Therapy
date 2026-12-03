# SonoGraph-WM

**Scanning While Imagining: A Scene-Graph World Model for Robotic Ultrasound Navigation**

[中文说明](README_zh-CN.md) · [Project](https://noseefood.github.io/us-sonograph-wm/) · [Paper](https://arxiv.org/abs/2609.32837)

[Command reference (中文)](docs/COMMANDS_zh-CN.md) · [Data layout](docs/DATA.md) · [Viewer guide](docs/VISUALIZATION.md)

Predict future anatomical scene graphs and probe poses, select an action, and navigate
with fresh CT feedback. The default configuration uses the packaged world model,
SG goal matching with a closest-graph fallback, and observed organ STOP arrival.

![Navigation viewer](docs/images/viewer.png)

## Install

Use Python 3.10+ and install a PyTorch build suitable for your machine, then:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python tools/check_assets.py
```

This local release includes the two weights, train/test tensor caches, original CT
and label volumes for all 24 split patients (20 train / 4 test), standalone
navigation resources for the four test cases, and two example replays. CT volumes
and source segmentation parts are shared between organs in `data/ct_volumes/`. All
runtime paths resolve inside this release directory. It has no dependency on the
parent research workspace. For source-only distribution, install the separately
provided asset packages into these same paths; see [assets](docs/ASSETS.md).

## Explore the viewer

```bash
python tools/view_closed_loop.py --results examples/gallbladder --port 5196
python tools/view_closed_loop.py --results examples/pancreas --port 5197
```

Each packaged replay contains one selected episode. To select any of the four test
cases and 30 starts per case, launch the full live catalog in separate terminals:

```bash
python tools/live_closed_loop.py --config configs/gallbladder.yaml \
  --all-starts --device cuda --port 5230 --output outputs/live/gallbladder_all
python tools/live_closed_loop.py --config configs/pancreas.yaml \
  --all-starts --device cuda --port 5231 --output outputs/live/pancreas_all
```

Select a case/start and click **Run**. Candidate predictions are saved by default;
`--no-traces` disables saving and therefore prediction-trajectory replay.

The shared viewer places CT anatomy surfaces, a probe mesh, and the current CT
section in the same world frame. **Cutaway** clips anatomy at that section; **Skin**
controls the translucent body outline. **Plans** displays all available candidate
predictions by default: gold for the chosen branch and blue-grey for alternatives.
Choose 10, 30 (default), or all predicted frames; the last round stays visible at
arrival, labelled with its starting step. **Goals** reveals evaluation goal views.
The side panel shows label overlays,
observed/goal/predicted scene graphs, and separate STOP and full-SG readouts. Use the state slider, playback speed, arrow keys, or **Go to arrival**.
The timeline switches between goal distance, full-SG distance, and STOP streak.
Expand **Inspect imagined branches** to compare all eight candidates.
See the [viewer guide](docs/VISUALIZATION.md) for controls and coordinate conventions.

Run navigation interactively, selecting a case and start in the browser:

```bash
python tools/live_closed_loop.py --config configs/pancreas.yaml --device cuda --port 5198
```

Each live run is saved under `outputs/live/` and opens in the same replay viewer.
Default hybrid + STOP / Execute-1 shows four reviewed starts per organ. Add
`--all-starts` to expose all four test cases and 30 starts per case. See
[demo selection and review coverage](docs/DEMO_SELECTION.md). Batch evaluation
with `run_closed_loop.py` continues to use the full configured test set.
A Stop button interrupts execution; interruption is not counted as a completed trial.
Running the same start again preserves its previous artifacts under `previous_runs/`.

## Inference and training

```bash
python tools/infer.py --config configs/gallbladder.yaml
python tools/imagine.py --config configs/gallbladder.yaml
python tools/extract_scene_graph.py --config configs/gallbladder.yaml --case 00037
python tools/train.py --config configs/gallbladder.yaml --smoke-test --batch-size 2
python tools/train.py --config configs/gallbladder.yaml --device cuda
python tools/evaluate.py --config configs/gallbladder.yaml --device cuda
```

Use `configs/pancreas.yaml` for the other organ. Offline imagination has no physical
contact checks. Training and evaluation use the supplied SG/pose tensor caches.
The additional `data/ct_volumes/` collection includes CT and labelmaps for the
20 training patients and four test patients; it does not change the fixed test catalog.

For preprocessing, `tools/sample_surface.py` exports skin points and scan poses;
`tools/build_dataset.py` packs existing SG/pose/action trajectories into HDF5.
See [data preparation](docs/DATA_PREPARATION.md) for commands and input formats.
The upstream expert trajectory generator is not included.

## Closed-loop evaluation

```bash
# One case / one start
python tools/run_closed_loop.py --config configs/gallbladder.yaml \
  --cases 00007 --starts 7 --device cuda --output outputs/gallbladder_trial

# All 4 cases × 30 starts (per organ)
python tools/run_closed_loop.py --config configs/pancreas.yaml \
  --device cuda --output outputs/pancreas_test

python tools/view_closed_loop.py --results outputs/pancreas_test
```

Defaults: eight actions, History-10, ten predictions per forward pass, at most
300 imagined frames, Execute-1, and at most 120 accepted actions. Model inputs
contain target SGs; goal poses are used only for display/evaluation. See
[navigation](docs/NAVIGATION.md) for matching and arrival semantics.

| Configuration | Selection | Arrival |
| --- | --- | --- |
| `configs/<organ>.yaml` | Shortest matching imagined path, otherwise closest SG | Observed STOP |
| `configs/baselines/<organ>_legacy.yaml` | Original consensus selector | Observed STOP |
| `configs/baselines/<organ>_strict.yaml` | Shortest matching path, no fallback | Observed full SG |

## Recorded evaluation subset

The saved benchmark is four cases × five starts per organ, using original weights.
These are recorded results from the integrated hybrid implementation; the example
replays are selected successful episodes, not an evaluation sample.

| Organ | STOP arrivals | Rate | Median successful steps | Episodes ever matching full SG |
| --- | --- | --- | --- | --- |
| Gallbladder | 15 / 20 | 75% | 34 | 2 / 20 |
| Pancreas | 17 / 20 | 85% | 17 | 1 / 20 |

The subsequent full 4 × 30 review is complete: STOP arrivals were 78/120 for
gallbladder and 109/120 for pancreas. Full per-episode review records are in
`metadata/demo_review.json`; see [review coverage](docs/DEMO_SELECTION.md).
The original subset protocols and metrics remain in `benchmarks/`. The pancreas STOP rule was developed on
test case 00037; gallbladder case 00093 has its original liver-relation override.
Both rules are frozen unchanged. CT execution uses the reconstructed
`ct_outer_skin_quadratic_v1` environment; see [navigation](docs/NAVIGATION.md).

## Development

```bash
pip install -r requirements-dev.txt
pytest -q
ruff check sonograph tools tests
```

Core behavior tests do not import the research archive. Tests needing the CT/data
package skip when it is unavailable. Frontend HTML, CSS and JavaScript are separate
files in `sonograph/visualization/static/`; no frontend build or CDN is required.

## Citation and licensing

See `CITATION.cff`. The inherited `LICENSE` is still a pending-license notice;
the project owner must select the code license before public distribution.
Data, checkpoints and bundled third-party resources require their own provenance
and applicable terms. This directory is a prepared local release, not a publication.
