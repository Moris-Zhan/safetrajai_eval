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

```mermaid
flowchart LR
    TRIG["push to main<br/>or pull request"] --> SMOKE["smoke job<br/>ubuntu, Python 3.10<br/>pip install -e .[dev]<br/>pytest tests/project/test_smoke.py<br/>full git history fetched"]
    LOCALT["local: pytest<br/>about 4 minutes"]
    MANUAL["manual: tests/golden/run_all.sh<br/>about 16 minutes, needs data and weights"] --> CMP["compare.py against the baseline<br/>tolerance 0"]
```

CI runs only `tests/project/test_smoke.py` (`.github/workflows/smoke-test.yml`): module imports, config loading, the class-ID contract, the AST freeze of the tracker override methods, the `sys.path` scan and `--help` of every script. Layers and the unit-test map are in [`document/project/guide.md`](document/project/guide.md#測試與回歸驗證); the golden baseline and tolerance are in [`tests/golden/TOLERANCE.md`](tests/golden/TOLERANCE.md).

</details>

## Why this project

| Area | Evidence |
|---|---|
| Reproducible evaluation | HOTA / CLEAR / Identity on the manually labeled C000025 ground truth, with tune and holdout kept apart ([baseline scores](document/tracking/baseline-scores.md)) |
| Refactoring without behavior change | The golden comparison runs 6 scenarios plus grid search and homography validation end to end; self-comparison tolerance is 0 ([`tests/golden/TOLERANCE.md`](tests/golden/TOLERANCE.md)) |
| Per-class tracking | Detections are grouped by class before the Hungarian matching; each class has its own thresholds and retention frames; methods overridden from ultralytics are frozen by an AST check in the smoke tests |
| Conflict-event analysis | TTC / PET with Homography; only cameras with `scale_check: passed` are converted to meters, the rest stay in pixels and never fall back to a default scale |
| Honest negative results | Re-ID appearance separability improved, tracking did not: 40 acceptance configurations, no class passed, so Re-ID stays off (see [Re-ID](#re-id)) |
| Data discipline | The evaluation camera never enters any training data (checked by a smoke test), manual ground truth is never modified, doubtful data is moved to `temp/` instead of deleted |
| Human-in-the-loop labeling | Pseudo-labels from the current detector are reviewed in CVAT with scripted triage (dedup, appearance sampling, suspicion ranking) and audited through token-protected web pages |

A **sequence** (one video) goes in. Stage1 detects objects frame by frame and tracks them per class, writing one 7-column MOT **track** file per class. Stage2 evaluates the tracks with TrackEval and writes an Excel report; stage3 finds **conflict events** where TTC or PET falls below a threshold. The six classes and their IDs are a cross-module contract (`utils/modules/safetrajai/classes.py`): `person=0`, `car=1`, `scooter=2`, `small_truck=3`, `bus=4`, `truck=5`. Stage1 tracks are **not filtered by ROI**; downstream stages apply the region of interest themselves.

```mermaid
flowchart LR
    VIDEO[/"Sequence video"/] --> ENTRY["track_eval.py<br/>entry point"]
    ENTRY --> DET["stage1: detection<br/>YOLO11x"]
    DET --> TRK["class-aware tracker<br/>ByteTrack / BoTSORT"]
    TRK --> MOT[("MOT tracks<br/>7 columns, one file per class")]
    GT[("Manual ground truth")] --> S2
    MOT --> S2["stage2: TrackEval<br/>then Excel report"]
    MOT --> S3["stage3: conflict analysis<br/>TTC / PET to events"]
    S3 -. "optional" .-> CNT["Counting lines<br/>csv"]
    S3 -. "optional" .-> BEV["Bird's-eye video<br/>bev.mp4, 5 fps"]
    S3 -. "optional" .-> BLIND["Blind-area analysis<br/>blind_area.csv"]
    S3 -. "optional" .-> CM["Conflict metrics<br/>4 cameras, meters"]
    TRAIN["Re-ID training<br/>crops, manifest, DINOv2"] -. "per-class use_reid, all 6 off" .-> TRK
```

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
| YOLO26x | COCO, 100 epochs | 640 | — | — | — | — | 58.8 | 6.48 |

<details>
<summary>Table notes</summary>

- Source: [`2026-12-24-label-refinement-and-architectures.md`](document/detection/reports/2026-12-24-label-refinement-and-architectures.md), a snapshot of the report generated by `build_eval_report.py`; it also has refine_val / tune mAP50-95, the 8.4.253 scores, the seed-1 rerun and per-class mAP50.
- Evaluation sets: `fair_val` 100 frames (C000012 and C000056, independently labeled), `refine_val` 397 frames, `tune` C000025; none of the three is in any training data.
- `r2_t2` passed the refinement trial gate but **not yet the holdout acceptance**, so the pipeline still runs `yolo11x_dennis.pt`. Its architecture is the project's custom YOLO11x (depth 1.33, width 1.25), 2.56 times the parameters of the official YOLO11x. Training: AdamW, lr0 1e-5, first 10 layers and BatchNorm frozen, export `ft_r2` (2,824 frames), seed 0; a seed-1 rerun gave the same scores within 0.002 but failed the per-class rule (refine_val person −0.0025), so the formal holdout acceptance was not run.
- The COCO-start models were trained without freezing, imgsz 640, seed 0, batch 16 (YOLOv13x: 8). Their trained weights are not kept; only their sha256 is recorded.
- "—": YOLO26x cannot be loaded by the 8.3.x validator (it has 8.4.253 scores only); `yolo11x_base` params and latency were not measured separately. FLOPs were not recorded.
- Latency includes pre- and post-processing, measured in the `det_bench` env (YOLOv13x in `det_bench_v13`); the hardware is not recorded in the report.
- Tracking on the tune sequences (overall HOTA, BoTSORT without Re-ID): `yolo11x_base` 0.8449, `r2_t2` 0.8279, YOLO11x (COCO) 0.7170. The fine-tuned detector scores higher on `fair_val` but tracks slightly worse on C000025.
- Validator 8.4.253 gives different scores for the same weights (for example `r2_t2` fair_val mAP50-95 0.5320); compare rows only within one validator version.

</details>

### Tracking accuracy: C000025

Tracking scenarios on the evaluation camera C000025, `tune` subset (4 sequences, 2,549 ground-truth detections after the ROI), overall over all classes. Only the detector weights are replaced in each scenario config (2026-12-21).

| Scenario | Tracker | Re-ID | Detector | tune<br><sup>HOTA | tune<br><sup>DetA | tune<br><sup>AssA | tune<br><sup>IDSW |
|---|---|---|---|---:|---:|---:|---:|
| [`bytetrack.yaml`](config/tracking/bytetrack.yaml) | ByteTrack | off | `yolo11x_base` | 78.70 | 76.49 | 82.29 | 17 |
| [`botsort_noreid.yaml`](config/tracking/botsort_noreid.yaml) | BoTSORT | off | `yolo11x_base` | **84.49** | 82.28 | **87.85** | **7** |
| [`botsort_reid.yaml`](config/tracking/botsort_reid.yaml) | BoTSORT | per class, YOLO encoder | `yolo11x_base` | 83.49 | **82.34** | 85.69 | 17 |

<details>
<summary>Table notes and evaluation protocol</summary>

- Source: `runs/detection/finetune/refine/track/reference/track_eval.json` (not in git), written by `refine_round.py track`; the scenario configs in `config/tracking/` are used unchanged except for the detector weights, the split and the output folder.
- The holdout subset was not run for these scenarios: it is reserved for the formal acceptance, which has not been run.
- The Re-ID acceptance baseline `botsort_reid_timm.yaml` (detector `yolo11x_dennis.pt`) is not in this table because only per-class scores were recorded for it; see the per-class table below.
- Per-frame tracking time was measured only in the 2026-10-12 Re-ID comparison on all 6 sequences: 0.0081 s with Re-ID off and 0.0767 s with `dinov2s_v3` on (`botsort_reid_timm.yaml`), 0.839 s and 1.181 s for the older `botsort_noreid` / `botsort_reid` structure ([`baseline-scores.md`](document/tracking/baseline-scores.md)).
- `yolo11x_base.pt` and `yolo11x_dennis.pt` are listed by their file names; they were not compared byte for byte.
- Per-class table: the tune subset has no bus ground truth (its only bus lies outside the ROI and is ignored); the holdout subset has no truck ground truth. The bus score comes from a single track of 21 frames and is only a single-case signal.
- Scores come from one camera and 6 short sequences, so they cannot be compared with published MOT benchmark numbers.
- **Evaluation camera**: C000025 (Zhonghua 3rd Rd. and Minsheng 2nd Rd., north-east corner), 6 sequences of 15 seconds, about 5 fps, 640×480, 6 classes. Dataset id `cctv_all8_v1`, `role: eval`, used for evaluation only.
- **Subsets**: `tune` (4 sequences) is for parameter tuning and acceptance comparisons; `holdout` (2 sequences) is for final confirmation only and must not be used for tuning (`fusion_distance_stats.py` refuses to read it).
- **ROI**: stage2 marks manual ground truth outside the ROI as ignore (UA-DETRAC style), matches predictions to all ground truth one-to-one at IoU ≥ 0.5, and then removes the ignored matches, so false positives only come from inside the ROI.
- **Detection evaluation**: uses the manual ground truth as the reference and currently applies no ROI; the report says "ROI: not applied (full frame)".
- **Grid-search score** is `HOTA.AssA_mean`, an association metric, not HOTA. The reports also give an arithmetic mean over sequences that have ground truth, and the two can disagree.
- Comparison conditions, older settings, subset sequences and per-class scores: [`document/tracking/baseline-scores.md`](document/tracking/baseline-scores.md).

</details>

<details>
<summary>Detector × scenario (tune HOTA / IDSW)</summary>

| Detector | `bytetrack` | `botsort_noreid` | `botsort_reid` |
|---|---:|---:|---:|
| `yolo11x_base` (reference) | **78.70** / 17 | **84.49** / **7** | **83.49** / **17** |
| `r1_t4` (refinement round 1) | 77.66 / 24 | 83.00 / 17 | 81.92 / 27 |
| `r2_t2` (refinement round 2) | 77.66 / 21 | 82.79 / 14 | 81.75 / 27 |
| YOLO11x (COCO, 100 epochs) | 67.66 / **15** | 71.70 / 13 | 71.14 / 23 |

Source: `runs/detection/finetune/refine/track/<detector>/track_eval.json` (2026-12-21 to 2026-12-23). The fine-tuned detectors score higher on `fair_val` (see [Detection checkpoints](#detection-checkpoints)) but track slightly worse on C000025.

</details>

<details>
<summary>Per-class acceptance baseline (<code>botsort_reid_timm</code>)</summary>

`botsort_reid_timm.yaml` with Re-ID off for all 6 classes, detector `yolo11x_dennis.pt` (2026-10-12).

| Class | tune HOTA | tune IDSW | holdout HOTA | holdout IDSW |
|---|---:|---:|---:|---:|
| person | 87.10 | 0 | 92.10 | 0 |
| car | 88.82 | 2 | 83.75 | 1 |
| scooter | 76.68 | 4 | 76.41 | 2 |
| small_truck | 88.70 | 0 | 96.72 | 0 |
| bus | n/a | 0 | 94.97 | 0 |
| truck | 93.54 | 0 | n/a | 0 |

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

```mermaid
flowchart LR
    HL[("hl_v1<br/>1,000 human-labelled frames")] --> EXP
    PREV["previous export<br/>ft_rN"] --> CHECK["check<br/>consistency_check.py<br/>stable / suspect / low"]
    CHECK --> AGENT["agent-prepare / agent-collect<br/>Claude subagent verdicts<br/>on suspect boxes"]
    AGENT --> EXP["export<br/>ft_rN+1"]
    EXP --> TRAIN["train<br/>strategy trial, up to 8 per round"]
    TRAIN --> EVAL["eval<br/>tune, refine_val, fair_val"]
    EVAL --> DEC{"decide<br/>trial gate"}
    DEC -->|rejected| TRAIN
    DEC -->|accepted| ACC["seed1 rerun,<br/>then holdout acceptance"]
```

<details>
<summary>Phase 1 labeling flow (CVAT review of the pilot set)</summary>

```mermaid
flowchart LR
    VID[/"10 pilot videos"/] --> PSEUDO["sample_and_pseudolabel.py<br/>track_pilot_videos.py"]
    PSEUDO --> CVAT[("CVAT task<br/>pseudo-labels with track IDs")]
    CVAT --> FETCH["fetch_task_annotations.py<br/>cvat_sdk venv"]
    FETCH --> TRIAGE["Triage helpers<br/>dedup_clusters, appearance_sample,<br/>reid_outlier_scan, static_clusters,<br/>rank_suspicion"]
    TRIAGE --> REVIEW["Human review<br/>serve_review.py<br/>build_review_montage.py"]
    REVIEW --> AUDIT["Audit sample<br/>build_audit_sample.py<br/>serve_audit.py"]
    REVIEW --> APPLY["apply_corrections.py<br/>cvat_sdk venv, backup first"]
    APPLY --> CVAT
```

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

```mermaid
flowchart LR
    subgraph HF["Hugging Face (private)"]
        EVAL[("safetrajai-eval<br/>C000025 ground truth<br/>tag gt-2026-09-23")]
        SRC[("safetrajai-source<br/>Re-ID manifests, packs, weights<br/>tag reid-v3-2026-10-08")]
    end
    subgraph LOCAL["Local mounted disk (gitignored)"]
        DEVAL["dataset/track/cctv_all8_v1"]
        DSRC["dataset/reid/<v>/splits, reid_packs cache,<br/>models/reid"]
        MAINT["models/detection/*.pt<br/>dataset/raw/videos/ (other cameras)"]
    end
    EVAL -->|restore, pinned tag| DEVAL
    SRC -->|restore, pinned tag| DSRC
    OWNER(["Project maintainer"]) -. "not on HF" .-> MAINT
```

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

```mermaid
flowchart TD
    CLI["cli/run_pipeline.py<br/>CLI entry"] --> CORE["TrackingEvalPipeline<br/>tracking_pipeline.py"]
    CORE --> S1["stage1: VideoSequenceTracker<br/>sequence_tracker.py"]
    CORE --> S2["stage2 entry<br/>evaluation/pipeline.py"]
    CORE --> S3["stage3 entry<br/>collision/__init__.py"]
    S1 -->|every frame| DT["Detector then create_tracker()"]
    S1 -. "save_reid_crops=True" .-> CROPS["Re-ID crop collection"]
    S1 -. "save video" .-> VIDEO["video_io.py<br/>fixed 5 fps"]
```

**tracking/: class-aware three-stage matching.** Detections are grouped by class first, then matched in three Hungarian stages (high-confidence, low-confidence, unconfirmed). Every stage looks up per-class thresholds through `get_params_for_class()`. Steps marked `NEW` are added by this project and replace the native ultralytics logic. Unmatched tracks end differently depending on whether they were confirmed (lost-survival check) or unconfirmed (removed).

```mermaid
flowchart TD
    IN["Detections and existing tracks<br/>per frame"] --> LOOK["get_params_for_class()<br/>per-class thresholds"]
    LOOK --> M1["Stage 1: high-confidence match<br/>get_dists_class_aware() [NEW]"]
    M1 --> M2["Stage 2: low-confidence match<br/>iou_distance on unmatched tracks"]
    M2 --> M3["Stage 3: unconfirmed match<br/>get_dists_class_aware() [NEW]"]
    M3 --> NEWT["New track<br/>new_track_thresh per class [NEW]"]
    M2 --> UNM{"unmatched track<br/>confirmed?"}
    UNM -->|yes| LOST["Lost-survival check<br/>track_buffer in frames, per class"]
    UNM -->|no| REM["Removed<br/>unconfirmed"]
    LOST --> MERGE["Merge states<br/>remove_duplicate_stracks()"]
    NEWT --> MERGE
```

**evaluation/: stage2 two-chain evaluation.** After sequence discovery there are two chains that do not depend on each other. Track evaluation reads the stage1 output, applies the ignore region and calls the read-only vendored TrackEval. Detection evaluation uses only the manual ground truth and re-runs YOLO validation; it reads no tracking label. Both chains write into the same Excel report.

```mermaid
flowchart LR
    subgraph TRK["Track evaluation (reads stage1 output)"]
        T1["Sequence discovery"] --> T2["GT preparation<br/>prepare_gt_shadow()"] --> T3["Ignore region<br/>apply_ignore_region()"] --> T4["TrackEval<br/>Evaluator.evaluate()"] --> T5["Excel merge<br/>export_results()"]
    end
    subgraph DETE["Detection evaluation (manual GT only)"]
        D1["DET dataset<br/>build_det_dataset()"] --> D2["YOLO validation<br/>det_model.val()"] --> D3["DET output<br/>export_metrics()"]
    end
    T1 -. "triggers" .-> D1
    D3 --> T5
```

**collision/ core: TTC / PET conflict events.** Only the stage1 MOT tracks are read. When a Homography matrix or manual point pairs exist, coordinates are converted first; otherwise CCTV pixel coordinates are used. Both paths end in the same TTC / PET core, and the event coordinates are projected back to CCTV pixels for output.

```mermaid
flowchart LR
    IN[/"MOT tracks<br/>trackers/*.txt, 7 columns"/] --> LOAD["load_sequence_tracks()"]
    LOAD --> RES["resolve_camera_homography()"]
    RES -->|has H| ADD["add_homography_fields()"]
    RES -->|no H, CCTV pixels| CORE
    ADD --> CORE["TTC / PET core<br/>detection_core.py"]
    CORE --> INV["invert_homography()<br/>back to CCTV pixels"] --> OUT["Events<br/>ttc_events, pet_events"]
    CORE -. "optional" .-> HEAT["Heatmap<br/>draw_collision_heatmap()"]
```

**collision/ optional outputs: counting lines and conflict metrics.** Counting lines do not depend on Homography. Conflict-metric analysis is computed only on the cameras that have a meters-per-pixel conversion (4 cameras). The bird's-eye video and the blind-area analysis are enabled separately after the core metrics finish and share one entry function; they are not independent branches parallel to counting. The blind-area shadows are drawn onto the bird's-eye video.

```mermaid
flowchart TD
    IN[/"stage1 MOT tracks"/] --> CNT
    subgraph COUNT["Counting (no Homography needed)"]
        CFG["counting_lines/CAMERA.yaml"] --> CNT["run_counting_for_sequence()"] --> CO["counts.csv, summary.json"]
    end
    IN --> GATE["Homography and scale gate<br/>4 cameras only, meters per pixel"]
    GATE --> CM["Core metrics<br/>pairs, ttc, pet, chains, events"]
    CM --> CMO["conflict_events, pet, heatmap"]
    CM -. "if enabled" .-> BLIND["Blind-area analysis<br/>blind_area.csv"]
    CM -. "if enabled" .-> BEV["Bird's-eye video<br/>bev.mp4, 5 fps"]
    BLIND -. "shadows" .-> BEV
    CNT -. "lines and counts" .-> BEV
```

**reid/: inference and training.** Training starts from a manifest that the data-quality tools have vetted, packs a local cache, trains the backbone plus BNNeck, and writes a `model.pt` that `Custom_ReID` loads at inference. Both ends share one letterbox crop utility. The separate `ReID` path (YOLO as the encoder) is independent of training. The appearance-separability gate only measures feature quality; it does not predict that tracking ID switches will improve (all 6 classes stay off).

```mermaid
flowchart LR
    subgraph TRAIN["Training (reid/training/)"]
        Q["Data-quality tools<br/>contamination, exclusion"] --> MAN["Manifest dataset<br/>build_manifest()"] --> PACK["Local cache pack<br/>pack_manifest.py"] --> TR["PK sampling and training<br/>cross-entropy + triplet"] --> VAL["Val evaluation"]
        BB["Backbone + BNNeck<br/>DINOv2 ViT-S/14"] --> TR
    end
    TR --> W[("model.pt<br/>safetrajai-reid-v1")]
    subgraph INFER["Inference"]
        W --> CUS["Custom_ReID<br/>state_dict or pickle"]
        YR["ReID, YOLO encoder<br/>independent path"]
    end
    LB["DINOv2 letterbox crop<br/>dinov2_features.py"] -. "shared" .-> TR
    LB -. "shared" .-> CUS
    GATE["Appearance-separability gate<br/>fusion_stats.py"] -. "measures" .-> CUS
```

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
