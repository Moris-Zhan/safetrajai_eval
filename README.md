# safetrajai_eval

[![Smoke tests](https://github.com/Moris-Zhan/safetrajai_eval/actions/workflows/smoke-test.yml/badge.svg)](https://github.com/Moris-Zhan/safetrajai_eval/actions/workflows/smoke-test.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Offline CCTV traffic-monitoring pipeline: YOLO11 detection, class-aware BoTSORT / ByteTrack tracking, TrackEval evaluation (HOTA / CLEAR / Identity), and conflict-event analysis (TTC / PET with Homography), with Excel reports.

**Status**

- Runnable, but evaluated on a single camera (C000025): 6 sequences of 15 seconds, so every score below describes that camera only.
- Re-ID is trained locally (DINOv2 ViT-S/14, val mAP 0.783) but switched off for all 6 classes: no class passed the tracking acceptance rule.
- The conflict indicators (TTC, PET, DRAC and the others) are technical signals, not safety conclusions: only cameras with a passed scale check are converted to meters, and nothing was calibrated against field measurements.
- Counting lines, the bird's-eye video and the blind-area analysis are optional stage3 outputs, all disabled by default.
- Detection-data refinement is in progress: person, small_truck, bus and truck are fully reviewed in a self-hosted CVAT, car and scooter went through ranked review plus acceptance sampling with measured residual error rates, the phase-2 measurement found many missed objects. A fine-tuned detector (`r2_t2`) passed the refinement trial gate, but its seed-1 rerun failed the gate, so the formal holdout acceptance was not run and the pipeline still runs `yolo11x_dennis.pt`.
- CI runs the smoke tests on every push; the golden regression comparison (about 16 minutes, needs the full data and weights) is a manual step.

Domain terms are defined in [`CONTEXT.md`](CONTEXT.md), development guidelines are in [`CLAUDE.md`](CLAUDE.md), and the commands and per-task guides start at [`document/HOW-to-USE.md`](document/HOW-to-USE.md) (written in Traditional Chinese).

## Documentation

Every task has its own `HOW-to-USE.md` (commands) and `guide.md` (rules and background) under `document/<task>/`; the entry point is [`document/HOW-to-USE.md`](document/HOW-to-USE.md). The blocks below are the shortest path to a first run.

<details open>
<summary>Install</summary>

Use only the conda env `track_eval`. Always install with `--no-deps` so that pip does not replace the CUDA build of torch with the PyPI one. Dependencies are defined by `pyproject.toml`; `requirement.txt` is an old script and not authoritative.

```bash
conda activate track_eval
pip install -e . --no-deps
pip install pytest huggingface_hub   # tests and data download
```

The data and weights are not in git; restore them first (see [Data and hosting](#data-and-hosting)).

</details>

<details open>
<summary>Run the pipeline</summary>

```bash
python track_eval.py --config config/tracking/bytetrack.yaml                         # stage1 + stage2 (stages.* in the config select the stages)
python track_eval.py --config config/collision/collision_detect.yaml                 # stage1 + stage3 (TTC / PET)
python document/tracking/scripts/pipeline/run_evaluation.py --config config/tracking/bytetrack.yaml    # stage2 only, on existing stage1 output
```

Output goes to `runs/tracking/track_eval/`. Full scans and stage1 reruns are slow and can overwrite existing outputs, so confirm the scope first.

</details>

<details>
<summary>Tests and golden regression</summary>

```bash
pytest                                  # smoke and unit tests (tests/<task>/), about 4 minutes
pytest tests/project/test_smoke.py      # smoke only, seconds; this is what CI runs
tests/golden/run_all.sh <run>           # manual golden run, about 16 minutes, needs data and weights
```

![CI and regression](document/project/diagrams/ci-regression.drawio.svg)

CI runs only `tests/project/test_smoke.py` (`.github/workflows/smoke-test.yml`): module imports, config loading, the class-ID contract, the AST freeze of the tracker override methods, the `sys.path` scan and `--help` of every script. Layers and the unit-test map are in [`document/project/guide.md`](document/project/guide.md#測試與回歸驗證); the golden baseline and tolerance are in [`tests/golden/TOLERANCE.md`](tests/golden/TOLERANCE.md).

</details>

## Why this project

| Area | Evidence |
|---|---|
| Reproducible evaluation | HOTA / CLEAR / Identity on the manually labeled C000025 ground truth over all 6 sequences ([matrix report](document/tracking/reports/2026-12-29-detector-reid-tracking-matrix.md), [baseline scores](document/tracking/baseline-scores.md)) |
| Refactoring without behavior change | The golden comparison runs 6 scenarios plus grid search and homography validation end to end; self-comparison tolerance is 0 ([`tests/golden/TOLERANCE.md`](tests/golden/TOLERANCE.md)) |
| Per-class tracking | Detections are grouped by class before the Hungarian matching; each class has its own thresholds and retention frames; methods overridden from ultralytics are frozen by an AST check in the smoke tests |
| Conflict-event analysis | TTC / PET with Homography; only cameras with `scale_check: passed` are converted to meters, the rest stay in pixels and never fall back to a default scale |
| Honest negative results | Re-ID appearance separability improved, tracking did not: 40 acceptance configurations, no class passed, so Re-ID stays off (see [Re-ID](#re-id)) |
| Data discipline | The evaluation camera never enters any training data (checked by a smoke test), manual ground truth is never modified, doubtful data is moved to `temp/` instead of deleted |
| Human-in-the-loop labeling | Pseudo-labels from the current detector are reviewed in CVAT with scripted triage (dedup, appearance sampling, suspicion ranking) and audited through token-protected web pages |

Diagrams are draw.io files in [`document/project/diagrams/`](document/project/diagrams/) (open them in draw.io to edit); the colors follow one legend:

![Diagram legend](document/project/diagrams/legend.drawio.svg)

A **sequence** (one video) goes in. Stage1 detects objects frame by frame and tracks them per class, writing one 7-column MOT **track** file per class. Stage2 evaluates the tracks with TrackEval and writes an Excel report; stage3 finds **conflict events** where TTC or PET falls below a threshold. The six classes and their IDs are a cross-module contract (`utils/modules/safetrajai/classes.py`): `person=0`, `car=1`, `scooter=2`, `small_truck=3`, `bus=4`, `truck=5`. Stage1 tracks are **not filtered by ROI**; downstream stages apply the region of interest themselves.

![Pipeline overview](document/project/diagrams/pipeline-overview.drawio.svg)

### Detection checkpoints

Detectors evaluated on the 6 project classes (2026-12-24). `fair_val` is independently labeled and is the main comparison; `refine_val` and `tune` use the reference model's own boxes as ground truth, so they favor `yolo11x_base`. Validator: Ultralytics 8.3.x (the `track_eval` runtime).

| Model | Start weights | size<br><sup>(pixels) | fair_val<br><sup>mAP50-95 | fair_val<br><sup>mAP50 | refine_val<br><sup>mAP50 | tune<br><sup>mAP50 | params<br><sup>(M) | latency<br><sup>(ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `yolo11x_base` (reference) | project weights | 640 | 0.5086 | 0.5500 | 0.5832 | **0.9819** | — | — |
| `r2_t2` (fine-tuned) | `yolo11x_base`, 50 epochs | 640 | **0.5390** | **0.6481** | **0.7065** | 0.9625 | 145.6 | 8.44 |
| YOLO11x | COCO, 100 epochs | 640 | 0.4320 | 0.5616 | 0.6748 | 0.6727 | 56.9 | 6.74 |
| YOLOv13x | COCO, 100 epochs | 640 | 0.4249 | 0.5487 | 0.6682 | 0.6492 | 63.9 | 10.03 |
| YOLO12x | COCO, 100 epochs | 640 | 0.4059 | 0.5133 | 0.6538 | 0.6065 | 59.1 | 8.21 |
| RT-DETR-x | COCO, 100 epochs | 640 | 0.3215 | 0.4320 | 0.5645 | 0.5076 | 67.3 | 12.05 |
| YOLO26x† | COCO, 100 epochs | 640 | 0.3976 | 0.5213 | 0.6698 | 0.5481 | 58.8 | 6.48 |

† Scored with Ultralytics 8.4.253 (the `det_bench` runtime); see the table notes.

<details>
<summary>Table notes</summary>

- Source: [`2026-12-24-label-refinement-and-architectures.md`](document/detection/reports/2026-12-24-label-refinement-and-architectures.md), a snapshot of the report generated by `build_eval_report.py`; it also has refine_val / tune mAP50-95, the 8.4.253 scores, the seed-1 rerun and per-class mAP50.
- Evaluation sets: `fair_val` 100 frames (C000012 and C000056, independently labeled), `refine_val` 397 frames, `tune` C000025; none of the three is in any training data.
- `r2_t2` passed the refinement trial gate but **not yet the holdout acceptance**, so the pipeline still runs `yolo11x_dennis.pt`. Its architecture is the project's custom YOLO11x (depth 1.33, width 1.25), 2.56 times the parameters of the official YOLO11x. Training: AdamW, lr0 1e-5, first 10 layers and BatchNorm frozen, export `ft_r2` (2,824 frames), seed 0; a seed-1 rerun gave the same scores within 0.002 but failed the per-class rule (refine_val person −0.0025), so the formal holdout acceptance was not run.
- The COCO-start models were trained without freezing, imgsz 640, seed 0, batch 16 (YOLOv13x: 8). Their trained weights are not kept; only their sha256 is recorded.
- "—": `yolo11x_base` params and latency were not measured separately. FLOPs were not recorded.
- †: YOLO26x is scored with the 8.4.253 validator, the only one that decodes it correctly (on one `fair_val` frame the 8.3.141 validator returned 9 boxes with top confidence 0.735, against 18 boxes and 0.86 under 8.4.253). The trained YOLO26x weights were not kept, so no 8.3.x score exists without retraining.
- Latency includes pre- and post-processing, measured in the `det_bench` env (YOLOv13x in `det_bench_v13`); the hardware is not recorded in the report.
- Tracking on all 6 C000025 sequences (overall HOTA, BoTSORT without Re-ID): `yolo11x_base` 0.8387, `r2_t2` 0.8252, YOLO11x (COCO) 0.6880. The fine-tuned detector scores higher on `fair_val` but tracks slightly worse on C000025.
- Validator 8.4.253 gives different scores for the same weights: `r2_t2` fair_val mAP50-95 is 0.5320 (8.3.x: 0.5390), YOLO11x 0.3696 (8.3.x: 0.4320), YOLO12x 0.3675 (8.3.x: 0.4059), RT-DETR-x 0.3379 (8.3.x: 0.3215). The YOLO26x† row mixes validators, so read its gap to the other rows as approximate.

</details>

### Tracking accuracy: C000025

Tracking on the evaluation camera C000025, all 6 sequences (3,890 ground-truth detections after the ROI), overall over all classes, scores on a 0–100 scale (2026-12-29). The first three rows are the original scenarios with the detector weights replaced by `yolo11x_base.pt`; the other rows are the best tracker and Re-ID combination of each detector in the [matrix report](document/tracking/reports/2026-12-29-detector-reid-tracking-matrix.md), which has all 28 combinations.

| Scenario | Tracker | Re-ID | Detector | HOTA | DetA | AssA | IDSW |
|---|---|---|---|---:|---:|---:|---:|
| [`bytetrack.yaml`](config/tracking/bytetrack.yaml) | ByteTrack | off | `yolo11x_base` | 79.03 | 76.77 | 82.79 | 23 |
| [`botsort_noreid.yaml`](config/tracking/botsort_noreid.yaml) | BoTSORT | off | `yolo11x_base` | 83.79 | 81.65 | **87.20** | **11** |
| [`botsort_reid.yaml`](config/tracking/botsort_reid.yaml) | BoTSORT | per class, YOLO encoder | `yolo11x_base` | 83.07 | 81.62 | 85.73 | 22 |
| matrix `yolo11x_base__botsort_dinov2` | BoTSORT | per class, DINOv2 encoder | `yolo11x_base` | **83.88** | **81.87** | 87.11 | **11** |
| matrix `r2_t2__botsort_dinov2` | BoTSORT | per class, DINOv2 encoder | `r2_t2` | 82.56 | 80.89 | 85.34 | 14 |
| matrix `yolo11x_coco__botsort_native` | BoTSORT | per class, YOLO encoder (native) | `yolo11x_coco` | 69.07 | 63.96 | 75.84 | 15 |
| matrix `yolov13x__botsort_dinov2` | BoTSORT | per class, DINOv2 encoder | `yolov13x` | 67.93 | 62.02 | 76.34 | 16 |
| matrix `yolo12x__botsort_none` | BoTSORT | off | `yolo12x` | 65.81 | 59.07 | 75.07 | 15 |
| matrix `yolo26x__botsort_none` | BoTSORT | off | `yolo26x` | 64.71 | 58.28 | 73.12 | 21 |
| matrix `rtdetr_x__botsort_dinov2` | BoTSORT | per class, DINOv2 encoder | `rtdetr_x` | 64.51 | 58.33 | 73.20 | 27 |

<details>
<summary>Table notes and evaluation protocol</summary>

- Source: `runs/tracking/model_matrix/matrix_20261229/results.jsonl` (matrix rows) and `runs/tracking/model_matrix/matrix_20261229/legacy/results.jsonl` (the two older scenarios); `runs/` is not in git. ByteTrack uses `bytetrack.yaml` with only the detector weights, the detection cache and the output folder replaced (the cache gives the same HOTA as live inference, gap 0.0000 on the parity check). `botsort_noreid.yaml` and `botsort_reid.yaml` were re-run live on all 6 sequences with `yolo11x_base.pt` in place of `yolo11x_dennis.pt`; they keep their own settings (gmc `ecc`, frame rate 30).
- Matrix rows derive from `botsort_reid_timm.yaml` (gmc `sparseOptFlow`, frame rate from the video) with only the detector, Re-ID level and output folder changed, so they are not the same settings as the two older BoTSORT scenarios. For `yolo11x_base`, the native and DINOv2 Re-ID rows tie (83.88); each detector's best row is shown. Differences of a few tenths of HOTA between Re-ID levels have no repeated runs behind them.
- Per-frame tracking time was measured only in the 2026-10-12 Re-ID comparison on all 6 sequences: 0.0081 s with Re-ID off and 0.0767 s with `dinov2s_v3` on (`botsort_reid_timm.yaml`), 0.839 s and 1.181 s for the older `botsort_noreid` / `botsort_reid` structure ([`baseline-scores.md`](document/tracking/baseline-scores.md)).
- `yolo11x_base.pt` and `yolo11x_dennis.pt` are listed by their file names; they were not compared byte for byte.
- Per-class table: bus has only 21 ground-truth detections (a single track), so its score is a single-case signal.
- Scores come from one camera and 6 short sequences, so they cannot be compared with published MOT benchmark numbers.
- **Evaluation camera**: C000025 (Zhonghua 3rd Rd. and Minsheng 2nd Rd., north-east corner), 6 sequences of 15 seconds, about 5 fps, 640×480, 6 classes. Dataset id `cctv_all8_v1`, `role: eval`, used for evaluation only.
- **Subsets**: the tracking scores here use all 6 sequences. The `tune` (4 sequences) and `holdout` (2 sequences) split under `dataset/track/cctv_all8_v1/splits/` is kept for the label-refinement acceptance (holdout is never used for tuning); it is not used to report these scores.
- **ROI**: stage2 marks manual ground truth outside the ROI as ignore (UA-DETRAC style), matches predictions to all ground truth one-to-one at IoU ≥ 0.5, and then removes the ignored matches, so false positives only come from inside the ROI.
- **Detection evaluation**: uses the manual ground truth as the reference and currently applies no ROI; the report says "ROI: not applied (full frame)".
- **Grid-search score** is `HOTA.AssA_mean`, an association metric, not HOTA. The reports also give an arithmetic mean over sequences that have ground truth, and the two can disagree.
- Comparison conditions, older settings, subset sequences and per-class scores: [`document/tracking/baseline-scores.md`](document/tracking/baseline-scores.md).

</details>

<details>
<summary>Per-class baseline (<code>yolo11x_base</code>, BoTSORT without Re-ID, 6 sequences)</summary>

`botsort_reid_timm.yaml` with Re-ID off for all 6 classes, detector `yolo11x_base.pt` (matrix combination `yolo11x_base__botsort_none`, 2026-12-29).

| Class | HOTA | IDSW | GT detections |
|---|---:|---:|---:|
| person | 88.02 | 0 | 234 |
| car | 87.06 | 3 | 2084 |
| scooter | 76.37 | 8 | 1324 |
| small_truck | 92.85 | 0 | 146 |
| bus | 94.53 | 0 | 21 |
| truck | 93.54 | 0 | 81 |

</details>

<details>
<summary>Components</summary>

| Component | Choice | Notes |
|---|---|---|
| Detection | YOLO11 (`ultralytics==8.3.141`) | Weights are not on HF; ask the project maintainer |
| Tracking | class-aware ByteTrack / BoTSORT | Subclasses of the ultralytics trackers; single entry point `create_tracker()` |
| Evaluation | vendored TrackEval | Modified for the 6-class mapping; **read-only** |
| Report | Excel (openpyxl) | Stage2 output |
| Conflict analysis | TTC / PET with Homography | Per-camera configuration in `config/homography/CAMERA.yaml` |
| Re-ID | DINOv2 ViT-S/14 (`dinov2s_v3`) | Trained locally, val mAP 0.783; not enabled |
| Configuration | Scenario YAML (`config/`) | Every file is self-contained |
| Environment | conda env `track_eval` | No uv, no extra venv (the CVAT client has its own) |
| Data hosting | Hugging Face (private) | `safetrajai-eval`, `safetrajai-source` |
| Labeling | self-hosted CVAT with a Nuclio auto-annotation function | Local deployment, not in git |

</details>

## Detection

Refines the detector's training labels in three phases. Phase 1: the current weights generate pseudo-labels on a pilot set of 10 videos, which are reviewed in a self-hosted CVAT with scripted triage. Phase 2: 1,000 human-labelled frames (pilot 150 + `train_r2` 850) are frozen as the label set `hl_v1`, and a held-out part of them becomes the `refine_val` evaluation set. Phase 3: automatic refinement rounds (r1, r2) check every pseudo-label for consistency, let Claude subagents judge the suspect boxes, export the next training set and run up to 8 strategy trials per round against fixed gates. Commands: [`document/detection/HOW-to-USE.md`](document/detection/HOW-to-USE.md) and [`cvat/HOW-to-USE.md`](cvat/HOW-to-USE.md); labeling rules: [`document/detection/guide.md`](document/detection/guide.md#偵測標註規則類別邊界); dataset rules: [`document/detection/dataset-build-rules.md`](document/detection/dataset-build-rules.md); experiment log: [`document/detection/reports/finetune-plan.md`](document/detection/reports/finetune-plan.md).

![Detection refinement loop](document/project/diagrams/detection-refinement-loop.drawio.svg)

<details>
<summary>Phase 1 labeling flow (CVAT review of the pilot set)</summary>

![Phase 1 labeling flow](document/project/diagrams/detection-phase1-labeling.drawio.svg)

- Missed objects (phase-2 measurement) are not auto-fixed: re-detected candidates are only about 55% precise. Suggested mask polygons were confirmed instead (`config/detection_masks/`), but masks tried in experiment E1 (2026-11-30) lowered fair_val by about 0.03 on both seeds, so every later export is built without masks; masks are left for a separate experiment.
- Exports split by sequence (validation: C000012 and C000056, the cameras the baseline never saw), refuse the evaluation camera C000025, and paint ignore regions gray.
- Appearance sampling judges one representative track per group; that verdict cannot be applied safely to the rest of the group. The static-cluster check is valid for scooters only: parked cars are real and must not be flagged.
- The CVAT client (`cvat_sdk`) lives in its own venv (`cvat/deploy/cvat_client_venv`), separate from `track_eval`.

</details>

<details>
<summary>Usage</summary>

```bash
python document/detection/scripts/refine/refine_round.py check --export <ft_rN> --run           # consistency check: stable / suspect / low per box
python document/detection/scripts/refine/refine_round.py export --name <ft_rN+1> --base <ft_rN> --labels hl_v1 --run   # next training set
python document/detection/scripts/refine/refine_round.py train --export <ft_rN+1>               # one strategy trial (resumes after a crash)
python document/detection/scripts/refine/refine_round.py eval --trial <rN_tK>                   # tune / refine_val / fair_val
python document/detection/scripts/refine/refine_round.py decide --trial <rN_tK>                 # apply the trial gate
python document/detection/scripts/data/export_training_set.py --help                            # phase-1 export from the CVAT snapshot
```

</details>

## Tracking

Class-aware ByteTrack / BoTSORT on top of ultralytics, evaluated with the vendored TrackEval; per-class parameters are tuned by grid search on the tune subset. Commands: [`document/tracking/HOW-to-USE.md`](document/tracking/HOW-to-USE.md); background: [`document/tracking/guide.md`](document/tracking/guide.md).

<details>
<summary>Usage</summary>

```bash
python track_eval.py --config config/tracking/botsort_noreid.yaml                                       # BoTSORT without Re-ID
python document/tracking/scripts/grid_search/grid_search_bytetrack.py --target-class scooter --dry-run  # count the combinations before a real run
```

</details>

<details>
<summary>Grid search across the three trackers (2026-11-09 and 2026-11-10)</summary>

Mean AssA over the sequences that have ground truth, baseline to best grid-search setting. This is an association metric, not HOTA. A setting is adopted only when the arithmetic mean improves as well as the grid-search score (which is a 25th percentile, not a mean).

| Class | ByteTrack | BoTSORT (no Re-ID) | BoTSORT + Re-ID |
|---|---|---|---|
| person | 0.856 to 0.791, rejected | 0.886 to 0.886, tie | 0.886 to 0.886, tie |
| car | 0.814 to 0.815, negligible | 0.860 to 0.894, **adopted** | 0.894 to 0.879, rejected |
| scooter | 0.779 to 0.760, rejected | 0.795 to 0.782, rejected | 0.793 to 0.777, rejected |
| small_truck | 0.827 to 0.884, **adopted** | 0.860 to 0.925, **adopted** | 0.925 to 0.925, tie |
| bus | 0.841 to 0.841, tie | 0.951 to 0.951, tie | 0.951 to 0.951, tie |
| truck | 0.721 to 0.721, tie | 0.879 to 0.888, **adopted** | 0.888 to 0.888, tie |

Adopted settings (4 of the 18 class-by-tracker cells; thresholds are `match_thresh / second_match_thresh / unconfirmed_match_thresh`, values read from the config files):

| Class | Tracker | Adopted thresholds | Written to | Best-parameter file of the search | Report |
|---|---|---|---|---|---|
| small_truck | ByteTrack | 0.7 / 0.45 / 0.85 | [`config/tracking/bytetrack.yaml`](config/tracking/bytetrack.yaml) | none saved; search setup in [`gs_bytetrack_all6.yaml`](document/tracking/reports/grid_search/bytetrack_all6_rerun/gs_bytetrack_all6.yaml) | [`bytetrack_all6_report.md`](document/tracking/reports/grid_search/bytetrack_all6_rerun/bytetrack_all6_report.md) |
| car | BoTSORT (no Re-ID) | 0.8 / 0.5 / 0.85 | [`config/tracking/botsort_noreid.yaml`](config/tracking/botsort_noreid.yaml) | [`gs_botsort_noreid_all6_best.yaml`](document/tracking/reports/grid_search/botsort_noreid_all6_rerun/gs_botsort_noreid_all6_best.yaml) | [`botsort_noreid_all6_report.md`](document/tracking/reports/grid_search/botsort_noreid_all6_rerun/botsort_noreid_all6_report.md) |
| small_truck | BoTSORT (no Re-ID) | 0.8 / 0.45 / 0.85 | same file | same file | same report |
| truck | BoTSORT (no Re-ID) | 0.7 / 0.45 / 0.85 | same file | same file | same report |

The raw per-trial CSV files are under `runs/` (not in git), so they are not linked. The BoTSORT + Re-ID search found no better thresholds (best-parameter file [`gs_botsort_reid_all6_best.yaml`](document/tracking/reports/grid_search/botsort_reid_all6_rerun/gs_botsort_reid_all6_best.yaml) is kept for reference only and was not adopted); its report is [`botsort_reid_all6_report.md`](document/tracking/reports/grid_search/botsort_reid_all6_rerun/botsort_reid_all6_report.md).

</details>

## Re-ID

Per-class appearance features for BoTSORT: crops are collected from the source cameras, vetted by data-quality tools, versioned as manifests and used to train a DINOv2 ViT-S/14 backbone locally. The model is available but switched off for all 6 classes. Commands: [`document/reid/HOW-to-USE.md`](document/reid/HOW-to-USE.md); background: [`document/reid/guide.md`](document/reid/guide.md).

<details>
<summary>Re-ID checkpoints</summary>

| Run | Data | Variant | Epoch picked by | val<br><sup>mAP | val<br><sup>Rank-1 | reduced-val<br><sup>mAP | Separability gate<br><sup>(object-pair rule) | Tracking acceptance | Status |
|---|---|---|---|---:|---:|---:|---|---|---|
| `dinov2s_v3` | v3 | baseline, seed 0 | val | 0.7830 | 0.9058 | not recorded | fail (car AUC 0.9370 vs reference 0.9418) | no class passed (all 6 off) | kept in `models/reid/class_reid_weights_dinov2s_v3/` |
| `dinov2s_v2` | v2 | baseline, seed 0 | val | 0.7846 | 0.9093 | not recorded | not measured | same tracking as v3; lost the tie rule | quarantined |
| `dinov2s_v3_both` | v3 | low-res aug 0.5 + distractors 0.5 | reduced_val | 0.7798 | 0.9033 | 0.7205 | pass (car 0.9725 / 0.8866, scooter 0.9473 / 0.7866) | 40 configurations, no class passed | quarantined |
| `dinov2s_v3_distractor` | v3 | distractors 0.5 | reduced_val | 0.7924 | 0.9094 | 0.5005 | fail (car gain too small) | not run | quarantined |
| `dinov2s_v3_lowres` | v3 | low-res aug 0.5 | reduced_val | 0.7721 | 0.9010 | 0.7128 | pass (car 0.9710 / 0.8762) | not run | quarantined |
| `dinov2s_v3_seed1` | v3 | baseline, seed 1 | val | 0.7821 | 0.9039 | 0.4777 | noise-floor reference | not run | quarantined |

- Common setup (each `train_record.json`): `vit_small_patch14_dinov2.lvd142m` backbone with BNNeck, input 224, embedding 384, PK sampling P=32 × K=4 (batch 128), backbone lr 1e-5, head lr 1e-3, 30 epochs, RTX 5090. Parameter counts were not recorded.
- val mAP is a reference only: val identities come from the same sequences, so the scores run optimistic, and a model is enabled only when it passes the tracking acceptance rule below. All full v3 runs share one val split (3,122 identities); v2 uses its own split (3,121 identities), so v2 and v3 are not strictly comparable. Runs that pick the epoch by reduced_val and runs that pick it by val are not selected the same way.
- Gate values are AUC / TPR at 5% FPR for the object-pair rule; under the earlier frame-pair rule all four candidates failed. They survive only in git history: `git show 68523d8^:openspec/changes/archive/2026-10-12-separability-gate-object-pairs/verification.md`.
- Quarantined runs are in `models/reid/temp/` with reasons in `DO_NOT_USE.md`. Not listed: an out-of-memory run stopped at epoch 2, a 2-epoch smoke run, and older `person` / `scooter` / `yolo-reid` weights trained on invalid data with no recorded metrics.

</details>

<details>
<summary>Results: improved features, no tracking gain</summary>

| Experiment | Result |
|---|---|
| `dinov2s_v3` switched on, `botsort_reid_timm` baseline | IDSW, IDP and TP unchanged for all 6 classes; per-frame tracking time about 9.5× higher. Kept off. |
| Appearance-separability gate on 4 candidate models | `_lowres` and `_both` pass the gate after the object-pair rule; the gain did not carry over to tracking. |
| 40 acceptance configurations on `dinov2s_v3_both` (gate, veto, original fusion × person / car / scooter / small_truck / truck) | No class passed. The center gate made car (IDSW 2 up to 18) and scooter (4 up to 28-40) clearly worse; the veto and the original fusion changed nothing. |
| Re-run on the `botsort_noreid` structure (2026-11-10) | Only scooter met the rule: AssA 0.7815 to 0.7933, IDP 0.8997 to 0.9480, IDSW 6 to 8. The report treats it as preliminary, and it does not transfer to the `botsort_reid_timm` baseline, where no class improved. |

The acceptance rule is: on the tuning sequences, not worse than the baseline, and IDSW down or IDP up. A rise in val mAP alone does not count. Details: [`botsort_reid_all6_report.md`](document/tracking/reports/grid_search/botsort_reid_all6_rerun/botsort_reid_all6_report.md).

</details>

## Conflict analysis

Stage3 reads only the stage1 tracks and finds TTC / PET conflict events. Homography is configured per camera (`config/homography/CAMERA.yaml`); conflict metrics in meters are computed only for the 4 cameras with a meters-per-pixel conversion. Counting lines, the bird's-eye video and the blind-area analysis are optional outputs. Commands: [`document/conflict/HOW-to-USE.md`](document/conflict/HOW-to-USE.md); background: [`document/conflict/guide.md`](document/conflict/guide.md).

**Example output (2026-12-30).** Tracks come from the best combination of the [tracking matrix](document/tracking/reports/2026-12-29-detector-reid-tracking-matrix.md), `yolo11x_base__botsort_native` (`yolo11x_base.pt`, BoTSORT, per-class Re-ID with the native YOLO encoder); stage3 uses the default parameters (event threshold 2.5 s, TTC distance 2.0 m). Run: `runs/conflict/demo_refresh/20261230-yolo11x_base__botsort_native/` (not in git). Old-vs-new comparison and limitations: [demo refresh report](document/conflict/reports/2026-12-30-conflict-demo-refresh.md).

| Conflict heatmap (C000085, CCTV view) | Bird's-eye frame (C000085, frame 2293) |
|---|---|
| ![C000085 conflict heatmap](document/conflict/figures/C000085_conflict_heatmap.png) | ![C000085 bird's-eye frame](document/conflict/figures/C000085_bev_frame2293.png) |

C000085 and C000043 are non-evaluation cameras, tracked over the whole 10-minute clips (5,732 and 5,645 frames):

| Camera | Tracks | TTC conflict events | PET pairs |
|---|---:|---:|---:|
| C000085 | 913 | 30 | 615 |
| C000043 | 2045 | 726 | 3495 |

- Heatmap: colors show the relative density of conflict points (min-max normalized), not a count. Stage1 tracks are not ROI-filtered, so hot spots can lie outside the green polygon. C000043 is not shown because its 726 events cover almost the whole ROI.
- Bird's-eye frame: drawn on a plain canvas (`bev_video.background: plain`) with the ROI outline, tracks with id and speed, a red link between the two tracks of an active conflict event, the blind-area shadow and the camera position (white dot). Positions come from the camera homography, whose check-point error is still large for C000085, so read them as relative.

| C000025 sequence | Tracks | TTC conflict events |
|---|---|---|
| `145630_15s_1` | 34 | 1 |
| `145630_15s_2` | 26 | 1 |
| `150634_15s_1` | 35 | 4 |
| `150634_15s_2` | 30 | 2 |
| `152639_15s_1` | 45 | 0 |
| `152639_15s_2` | 27 | 1 |

C000025 is the evaluation camera, so only counts are shown (same run). The counts are technical signals, not safety conclusions.

<details>
<summary>Usage</summary>

```bash
python track_eval.py --config config/collision/collision_detect.yaml                 # stage1 + stage3
python document/conflict/scripts/homography/validate_homography.py                   # validate every camera matrix; writes models/homography/validation_output/
```

</details>

## Tools and web services

Web pickers for camera configuration and GT overlay visualization: [`document/tools/HOW-to-USE.md`](document/tools/HOW-to-USE.md). Four small web services support the human-in-the-loop work; all require an access token, build pages on request and keep images on the host. They speak plain HTTP, so use them only on a trusted network, through an SSH tunnel, or with `kubectl port-forward`.

<details>
<summary>Web services</summary>

| Service | Script | Default port | Purpose |
|---|---|---|---|
| Picker | `document/tools/scripts/picker/serve_picker.py` | 8765 | Serves the web pickers for camera configuration ([`document/tools/guide.md`](document/tools/guide.md#網頁選點器make_pickerpy)) |
| Review | `cvat/review/serve_review.py` | 8766 | Per-track review of the CVAT pseudo-labels, one class at a time |
| Audit | `cvat/review/serve_audit.py` | 8767 | Audit of Claude's own review judgments; `/summary` reports the disagreement rate per sample group against a 5% threshold |
| Masks | `cvat/review/serve_masks.py` | 8768 | Confirm and edit the suggested "unreliable annotation" mask polygons per camera (drag vertices, add or delete polygons); saves to `runs/detection/label_review/phase2/masks_confirmed/` and never touches CVAT |

CVAT itself runs locally on port 8080; start, stop and check commands are in [`document/detection/guide.md`](document/detection/guide.md#cvat-操作手冊偵測資料集覆核用).

</details>

## Data and hosting

`dataset/`, `models/` and `runs/` are not in git. They sit on a mounted disk and are restored from two private Hugging Face repositories, split by the dataset `role` so that training code cannot read evaluation data by mistake. The YOLO detection weights and the raw videos of the source cameras are not on Hugging Face; ask the project maintainer. Always download with a pinned tag, never from `main`. Restore steps: [`document/project/hf-restore.md`](document/project/hf-restore.md); upload workflow and its limits: [`document/project/workflow.md`](document/project/workflow.md#hugging-face-資料上傳流程hf-private-repo-upload-workflow).

![Data and model hosting](document/project/diagrams/data-hosting.drawio.svg)

<details>
<summary>Data table</summary>

| Data | Local path | How to get it |
|---|---|---|
| C000025 manual GT (6 sequences of 15 seconds) | `dataset/track/cctv_all8_v1/` (MOTChallenge compatible) | HF `Moris555/safetrajai-eval`, tag `gt-2026-09-23`; the tag holds the old layout, convert it with `document/tracking/scripts/migrate/migrate_track_dataset.py` |
| Tune / holdout split | `dataset/track/cctv_all8_v1/splits/{tune,holdout}.txt` | Created with v1 (replaces the old `subsets.yaml` and symlinked subsets) |
| C000025 full videos | `dataset/raw/videos/C000025/` | Same as above |
| Re-ID manifests (v1 / v2 / v3) | `dataset/reid/<v>/splits/` | HF `Moris555/safetrajai-source`, tag `reid-v3-2026-10-08` |
| Re-ID image packs (v2 / v3) | `~/.cache/safetrajai/reid_packs/<v>/` | Same as above |
| Exclusion / merge lists, quality reports | `dataset/reid/<v>/metadata/`, `dataset/reports/reid/` | Same as above |
| Re-ID weights | `models/reid/class_reid_weights_<run>/` | Same as above; only `dinov2s_v3` is kept, the rest is quarantined in `temp/` |
| **YOLO detection weights** | `models/detection/yolo11x_dennis.pt`, `models/detection/yolo11x.pt` | **Not on HF**; ask the project maintainer |
| Raw videos of the source cameras (9 files, about 10.8 GB) | `dataset/raw/videos/<camera>/` | **Not on HF**; fetch again from the source |
| Individual Re-ID crop JPEGs (about 288k) | `dataset/reid/crops/{class}/...` | **Not uploaded**; training uses the packs |

</details>

<details>
<summary>Data usage rules</summary>

- **Manual ground truth is never modified**; read evaluation data only with the pinned tag `gt-2026-09-23`.
- **The evaluation camera C000025 never enters any training data.** The camera at the same intersection, C000026, is excluded on purpose as well. A smoke test checks that the evaluation and source cameras in `datasets.yaml` do not overlap.
- **No mass I/O**: `dataset/`, `models/` and `runs/` may sit on a mounted disk. Do not run a full `sha256sum` / `du`, `find ... -exec cat` or `rsync --checksum` on them; compare path lists, file counts or sizes instead.
- **Quarantine, do not delete**: doubtful data or weights are moved with `mv` into a `temp/` folder next to them and recorded in `temp/DO_NOT_USE.md`; configs must not reference `temp/`.
- **Secrets** (map-service API keys, CVAT credentials) are read from environment variables or the gitignored `.env`; they are never printed, committed or pasted into documents.

</details>

## Repository layout

<details>
<summary>Directory tree</summary>

Tracked in git:

```
track_eval.py              entry point (compatibility wrapper to safetrajai.cli.run_pipeline)
utils/modules/safetrajai/  main package
  cli/                     run_pipeline entry point
  pipeline/                stage1/2/3 orchestration, per-sequence tracking, Re-ID crop collection
  detection/               YOLO inference, per-class confidence thresholds, CVAT prefill filtering
  tracking/                class-aware ByteTrack / BoTSORT (override methods frozen)
  reid/                    Re-ID inference, data-quality tools, dataset versions, training/
  evaluation/              stage2: path layout, MOT conversion, ROI ignore region, TrackEval, Excel
  collision/               stage3: TTC / PET, heatmaps, homography/, conflict/, counting/
  track_dataset/           versioned MOT tracking dataset (naming, migration, validation)
  grid_search/             shared grid-search logic for the tracking parameters
  picker/                  web pickers
  visualization/           GT overlay drawing
  paths.py, classes.py     PROJECT_ROOT and data roots; the 6-class ID contract
utils/modules/_vendor/trackeval/   modified vendored TrackEval (read-only)
document/                  HOW-to-USE.md (top-level entry) and one folder per task:
  detection/ tracking/     each holds HOW-to-USE.md (commands), guide.md (rules and background),
  reid/ conflict/ tools/   reports/ (dated records) and the task's CLIs under scripts/<group>/
  project/                 project-wide guide, config reference, workflow, HF restore
cvat/                      HOW-to-USE.md, review/ (labeling review tools), nuclio/ (auto-annotation function);
                           bin/nuctl and deploy/ (CVAT checkout + SDK venv) are gitignored
config/                    scenario configs: tracking/, grid_search/, reid/, collision/; datasets.yaml;
                           per-camera roi/, homography/, homography_checkpoints/, counting_lines/;
                           detection_masks/ (confirmed mask polygons for the detection dataset)
tests/                     unit tests grouped by task: detection/ tracking/ reid/ conflict/ tools/ cvat/,
                           project/ (smoke, documentation coverage, secrets, layout); golden/ (regression)
tools/                     shell helpers (environment setup, fine-tune monitor)
CONTEXT.md, CLAUDE.md      domain glossary; development guidelines
```

Not in git (mounted disk, see [Data and hosting](#data-and-hosting)):

```
dataset/                   detection/<version>/ (YOLO), track/cctv_all8_v1/ (MOTChallenge), reid/<v>/, raw/videos/
models/                    detection/*.pt, reid/<run>/, homography/ (matrices, satellite images, validation output)
runs/                      outputs grouped by task: detection/, tracking/, reid/, conflict/, tools/, regression/
```

</details>

<details>
<summary>Module architecture</summary>

The six packages with the most internal structure each get one diagram. Simple utility modules (`detection/`, `roi.py`, `paths.py` and similar) are covered by the directory tree.

**pipeline/: stage1-3 orchestration.** `cli/run_pipeline.py` builds a `TrackingEvalPipeline` and triggers the three stages in order. Inside stage1 a `VideoSequenceTracker` loops over the sequences and calls detection and tracking on every frame; Re-ID crops and the overlay video are only produced when `save_reid_crops` or `save` is on (the overlay video is fixed at 5 fps and ignores the fps argument).

![pipeline/ module](document/project/diagrams/module-pipeline.drawio.svg)

**tracking/: class-aware three-stage matching.** Detections are grouped by class first, then matched in three Hungarian stages (high-confidence, low-confidence, unconfirmed). Every stage looks up per-class thresholds through `get_params_for_class()`. Steps marked `NEW` are added by this project and replace the native ultralytics logic. Unmatched tracks end differently depending on whether they were confirmed (lost-survival check) or unconfirmed (removed).

![tracking/ module](document/project/diagrams/module-tracking.drawio.svg)

**evaluation/: stage2 two-chain evaluation.** After sequence discovery there are two chains that do not depend on each other. Track evaluation reads the stage1 output, applies the ignore region and calls the read-only vendored TrackEval. Detection evaluation uses only the manual ground truth and re-runs YOLO validation; it reads no tracking label. Both chains write into the same Excel report.

![evaluation/ module](document/project/diagrams/module-evaluation.drawio.svg)

**collision/ core: TTC / PET conflict events.** Only the stage1 MOT tracks are read. When a Homography matrix or manual point pairs exist, coordinates are converted first; otherwise CCTV pixel coordinates are used. Both paths end in the same TTC / PET core, and the event coordinates are projected back to CCTV pixels for output.

![collision/ core](document/project/diagrams/module-collision-core.drawio.svg)

**collision/ optional outputs: counting lines and conflict metrics.** Counting lines do not depend on Homography. Conflict-metric analysis is computed only on the cameras that have a meters-per-pixel conversion (4 cameras). The bird's-eye video and the blind-area analysis are enabled separately after the core metrics finish and share one entry function; they are not independent branches parallel to counting. The blind-area shadows are drawn onto the bird's-eye video.

![collision/ optional outputs](document/project/diagrams/module-collision-outputs.drawio.svg)

**reid/: inference and training.** Training starts from a manifest that the data-quality tools have vetted, packs a local cache, trains the backbone plus BNNeck, and writes a `model.pt` that `Custom_ReID` loads at inference. Both ends share one letterbox crop utility. The separate `ReID` path (YOLO as the encoder) is independent of training. The appearance-separability gate only measures feature quality; it does not predict that tracking ID switches will improve (all 6 classes stay off).

![reid/ module](document/project/diagrams/module-reid.drawio.svg)

</details>

## Roadmap and known gaps

**Pipeline and evaluation**
- [x] Class-aware ByteTrack / BoTSORT tracking (stage1)
- [x] TrackEval evaluation, Excel report and ROI ignore regions (stage2)
- [x] Three grid searches covering all 6 classes
- [x] Golden regression comparison and smoke CI
- [ ] Run the golden comparison in CI (today only the smoke tests run there)
- [ ] Evaluate on more than one camera (today C000025 only)

**Conflict analysis**
- [x] TTC / PET conflict events (stage3)
- [x] Per-camera Homography configuration, geocoding and scale check
- [x] Conflict metrics in meters (4 cameras)
- [x] Optional outputs: counting lines, bird's-eye video, blind-area analysis
- [x] Offline and web pickers
- [ ] Set the Homography acceptance threshold (`ACCEPTANCE_RMSE_M` is `None`, waiting for measured data)
- [ ] Calibrate the conflict indicators against field measurements (they are technical signals today)

**Re-ID**
- [x] Data pipeline: collect, flag, auto-exclude, audit, merge fragments, manifest
- [x] Local DINOv2 training and the appearance-separability gate
- [ ] Re-ID enabled for tracking (not met: 40 acceptance configurations, no class passed; revisit with new data or a new model)

**Detection data**
- [x] Pseudo-labels on a 10-video pilot set, CVAT deployment, Nuclio auto-annotation
- [x] Scripted triage and web review and audit tools
- [x] Review of person, small_truck, bus and truck
- [x] Review of car and scooter (suspicion ranking and acceptance sampling done; residual error rates recorded, not driven to the 3% target)
- [x] 1,000 human-labelled frames frozen as `hl_v1`
- [x] Automatic refinement rounds r1 and r2 (consistency check, subagent verdicts, strategy trials)
- [x] Dataset export and fine-tuning (`r2_t2` passed the refinement trial gate; see [Detection checkpoints](#detection-checkpoints))
- [ ] Holdout acceptance of the fine-tuned detector

<details>
<summary>Known gaps (measured shortfalls)</summary>

The reinforcement priorities and execution notes are in [`document/project/reports/training_eval_audit.md`](document/project/reports/training_eval_audit.md); the earlier inventory is in [`document/project/reports/training_eval_inventory.md`](document/project/reports/training_eval_inventory.md).

| Area | Gap | Measured state |
|---|---|---|
| Detection data: missed objects | Pseudo-labels miss many objects (shaded cars under overpasses, far queues, scooter groups at stop lines); phase-2 gate is 5% | Rough by-eye estimate on 32 of 100 sampled frames: about 5% (C000043) to 45% (C000033) missed per camera; no clearly shifted boxes seen. Re-detecting with tiles recovers them only at about 55% precision (confidence >= 0.5), so they are not auto-added. Masks over unreliable regions were tried in E1 (2026-11-30) and lowered fair_val by about 0.03 on both seeds; the current exports (`ft_r2_auto` to `ft_r2`) are built without masks (`masked_cameras` is empty), and masks are left for a separate experiment |
| Detection data: car and scooter labels | Residual class and group-box errors after ranked review | Acceptance sampling of 200 tracks: car 6.5%, scooter about 7-8% (target was 3%, now recorded as measured); person 5.5%, small_truck 5.0%, truck fully reviewed, bus 1.0% |
| Detection data: open items | Fixes for the loose boxes logged in `box_issues.csv` | No fix recorded. The other phase-1 items are closed: the second web audit was done on 2026-11-19 (120 appearance-stratified items, 24 corrections applied; see the audit report), the 18 uncertain identity-dedup clusters were deferred and then superseded by `hl_v1`, and group-deleted frames are now kept with the deleted group boxes painted gray (728 frames restored in `ft_r2_auto`) |
| Evaluation | One camera (C000025), 6 sequences; bus and truck scores rest on very few ground-truth objects | Scores describe this camera only |
| Regression | Golden comparison is manual (about 16 minutes) | Only smoke tests run in CI |
| Conflict analysis | Homography acceptance threshold is unset; indicators not calibrated against field data | `ACCEPTANCE_RMSE_M` is `None` |
| Re-ID | Better appearance separability did not reduce ID switches | 40 acceptance configurations, no class passed; all 6 classes off |

</details>

## License

MIT, see [`LICENSE`](LICENSE).
