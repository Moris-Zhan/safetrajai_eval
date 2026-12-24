# 追蹤評估指南（Tracking guide）

本文合併主流程、各階段、grid search 與驗證／視覺化工具的說明；評測資料集與基準分數見 [`baseline-scores.md`](baseline-scores.md)，操作步驟見 [`HOW-to-USE.md`](HOW-to-USE.md)。

## 主流程：`track_eval.py`

（原 main-flow.md）

```bash
python track_eval.py --config <config>          # 等同 python document/tracking/scripts/pipeline/run_pipeline.py --config <config>
python track_eval.py --config <config> --track-config <tracker_yaml>
```

| 參數 | 說明 |
|---|---|
| `--config` | 情境設定檔；不帶時預設為 `config/tracking/bytetrack.yaml` |
| `--track-config` | 另外指定 class-aware tracker 參數 YAML；不帶時直接讀 `--config` 檔內的 `class_tracking:` |

執行順序：`load_track_config()` → `load_config()` → `TrackingEvalPipeline`，依 config 的 `stages.run_stage1/2/3` 執行各階段。

### 1. 內建情境

| config | stage | 用途 |
|---|---|---|
| `config/tracking/bytetrack.yaml` | 1 + 2 | ByteTrack 完整流程（預設） |
| `config/tracking/botsort_noreid.yaml` | 1 + 2 | BoTSORT，不開 ReID |
| `config/tracking/botsort_reid.yaml` | 1 + 2 | BoTSORT + 逐類別 ReID（small_truck／scooter 權重是暫代的 `yolo11x.pt`） |
| `config/tracking/botsort_reid_timm.yaml` | 1 + 2 | BoTSORT + 本地訓練的 Re-ID 模型；目前 6 類都是 `use_reid: false`，結果等同驗收基準 |
| `config/reid/botsort_save_reid_crops.yaml` | 1 | 追蹤並蒐集 Re-ID 裁切（`paths.dataset: cctv_all8_v1`，見下方注意事項） |
| `config/reid/botsort_save_reid_crops_video.yaml` | 1 | 同上，改對 `reid_sources` 蒐集 |
| `config/collision/collision_detect.yaml` | 1 + 3 | 追蹤後做衝突事件分析（TTC／PET） |
| `config/grid_search/grid_search_*.yaml` | — | grid search 腳本使用的基準設定 |

> **注意**：`rebuild-reid-dataset` 的 2.6 已加上裁切前檢查：開啟 `save_reid_crops` 時，**評估鏡頭一律拒絕**，而且每支鏡頭都必須有 `config/roi/<camera>.yaml`。因此：
> - `botsort_save_reid_crops.yaml`（`cctv_all8_v1`，含評估鏡頭 C000025）目前會直接報錯。
> - 正式的裁切設定是 `config/reid/reid_crops.yaml`（`reid_sources`、`frame_rate: auto`，輸出到 `dataset/reid/crops`）。
> - `botsort_save_reid_crops_video.yaml` 保留作為 `frame_rate: 30` 的對照情境，裁切輸出改到 `runs/reid/crops_video/crops`。

### 2. 情境設定檔結構

每個情境 `config/<功能>/*.yaml` 都是**完整、自包含**的設定。下列區塊名稱是穩定介面，不能改名。新實驗請另外建檔，不要覆寫既有的基準情境。

```yaml
paths:
  dataset: cctv_all8_v1            # 對照 config/datasets.yaml
  # cameras: [C000043]             # 選用：只跑登記鏡頭中的一部分
  # SOURCE_VIDEO_DIR: ...          # 選用：顯式覆寫來源目錄
  TRACKEVAL_OUT_DIR: trackeval_output
  COLLISION_OUT_DIR: collision_output   # stage3 使用
  OUTPUT_ROOT: ./runs/tracking/track_eval
models:
  det_model_path: ./models/detection/yolo11x_dennis.pt
trackeval: { benchmark_name: CCTV, split_name: val, tracker_name: YOLO11x }
stages:        { run_stage1: true, run_stage2: true, run_stage3: false }
eval_flags:    { run_det_eval: false, run_track_eval: true }   # 只控制 stage2 內的子工作
classes_to_run: { person: 0, car: 1, scooter: 2, small_truck: 3, bus: 4, truck: 5 }
tracking_params:
  tracker: bytetrack               # bytetrack | botsort
  conf: 0.15
  iou: 0.50
  imgsz: 640
  frame_rate: 30                   # 數值，或 auto（讀影片實際幀率並四捨五入）
  gmc_method: ecc                  # 只對 BoTSORT 有作用
save params:
  save: true                       # 輸出標註影片 Demo.mp4
  save_txt: true
  save_reid_crops: false
  reid_crop_dir: ./dataset/reid/crops
class_tracking:                    # 由 load_track_config() 讀取
  class_names: { 0: person, 1: car, ... }
  class_tracking_params:
    car: { match_thresh: 0.7, second_match_thresh: 0.6, unconfirmed_match_thresh: 0.9,
           new_track_thresh: 0.25, track_buffer: 3.0, use_reid: false, ... }
```

重點：

- `stages.*` 決定要跑哪幾個階段；`eval_flags.*` 只控制 stage2 內部要做 detection 評估還是 tracking 評估，兩者意義不同。
- 頂層 `det_corner` 已停用，出現就報錯；ROI 請改寫在 `config/roi/<camera>.yaml`。
- `track_buffer` 在 BoTSORT 版被當成「秒」（會乘上 frame rate），在 ByteTrack 版則是以 30fps 為基準的幀數。這是已知落差，不會修正。
- ReID 預設關閉：實驗結論是它對 person 有幫助，但會讓 scooter 變差、IDSW 增加。

### 3. 輸出目錄

```
OUTPUT_ROOT/                                   （預設 ./runs/tracking/track_eval）
├── annotations_all8/<seq>/                    stage1
│   ├── images/<seq>/*.jpg、labels/<seq>/*.txt
│   ├── trackers/mot_challenge/CCTV-val/YOLO11x__<class>/data/<seq>.txt   ← 下游的穩定輸入
│   └── Demo.mp4（save: true 時）
├── mot_annotations_all8/<seq>/                stage2 用的 tracker 副本（原始副本備份在 trackers_raw/）
├── det_eval/<seq>/                            stage2 detection 評估資料集（人工 GT 的 hardlink）
├── trackeval_output/<seq>/                    stage2 報表（det_metrics_*.xlsx、trackeval_metrics_*_MULTI_new.xlsx）
└── collision_output/<seq>/                    stage3（ttc_events.*、pet_events.*、熱區圖）
```

輸出端的目錄直接用 `<seq>/`；來源端沿用舊命名 `annotation_<seq>/`、`mot_annotation_<seq>/`。程式內的路徑一律用 `safetrajai/evaluation/dataset_layout.py` 的函式組出來，不要自己拼字串。

### 4. 軌跡格式契約（stage1 → stage2／stage3）

- 檔案：`trackers/mot_challenge/CCTV-val/YOLO11x__<class>/data/<seq>.txt`
- 每行 7 欄、沒有 header：`frame,track_id,left,top,w,h,score`（像素座標、以左上角為原點，`frame` 從 1 開始）。
- 檔案內沒有 class 欄，類別由資料夾名稱決定；6 個類別都一定會有檔案，沒有結果時是 0-byte 空檔。
- **不依 ROI 過濾**，保留全部追蹤結果。
- `track_id` 只在「單一序列 × 單一類別」內唯一；跨序列要用「序列名＋track_id」當鍵。

## 各階段說明

（原 stages.md）

### 1. Stage1：偵測 + class-aware 追蹤

- `safetrajai/detection/`：`Detector` 做單幀 YOLO11 推論，再依逐類別信心門檻（`class_conf_thresh`）過濾。
- `safetrajai/tracking/`：唯一入口是 `create_tracker()`。偵測結果**先依類別分組，再做三階段匈牙利匹配**，每個類別的參數由 `get_params_for_class()` 查表取得。
- `load_track_config()` 必須在 `create_tracker()`／`Detector` 建立之前呼叫。順序錯了不會報錯，只會悄悄用到空的或舊的參數。
- 改動 tracker 前，先讀 `utils/modules/safetrajai/tracking/HANDOFF.md` 與 `class_aware_*_flow.md`。`ClassAwareBOTSORT`／`ClassAwareBYTETracker` 的 override 方法（`__init__`、`update()`、`remove_duplicate_stracks()`、`init_track()`）**不可更動**（使用者明確指示，詳見 `CLAUDE.md` 的 Tracker 一節）。

### 2. Stage2：TrackEval 評估

只對既有的 stage1 輸出重跑評估：

```bash
python document/tracking/scripts/pipeline/run_evaluation.py --config <config>
```

處理順序：

1. 準備 GT shadow（輸出目錄中的副本）。
2. **忽略區域前處理**（`evaluation/ignore_region.py`，UA-DETRAC 式）：
   1. GT 中心點在 ROI 外的標為 ignore。
   2. 預測與全部 GT 以 IoU ≥ 0.5 做一對一匹配。
   3. 匹配到 ROI 內 GT 的預測保留。
   4. 其餘預測中，匹配到 ignore GT 或中心點在 ROI 外的移除。
   5. 移除 ignore GT。
3. 呼叫 vendored TrackEval（HOTA／CLEAR／Identity），輸出 Excel 報表。
4. `eval_flags.run_det_eval: true` 時，以人工 GT 組 `det_eval/<seq>/` 資料集，交給 `det_model.val()`（imgsz 取 `tracking_params.imgsz`）。報表會標示「ROI：未套用（全畫面）」。

所有中間產物只寫入輸出目錄，不會改動來源 GT 或 stage1 軌跡。

### 3. Stage3：衝突事件（TTC／PET）

```bash
python track_eval.py --config config/collision/collision_detect.yaml
```

- 程式碼中的 `collision` 指的是**衝突事件**（TTC／PET 低於門檻的接近事件），不是實際碰撞。
- 輸入只讀 stage1 的 7 欄軌跡，不讀 GT；讀入後逐列以 ROI 中心點過濾。
- 參數在 config 的 `collision:` 區塊：`homography_camera_dir`（預設 `config/homography`）、`max_ttc_frames`、`iou_threshold`、`lookback_sec`、`overlap_threshold`。
- 事件結果請讀 `ttc_events.{json,csv}`、`pet_events.{json,csv}`，不要依賴舊 log 的 `colision_occur_sec`（PET 的這個欄位可能記的是 frame）。
- Homography 以鏡頭為鍵，查找順序：`config/homography/<camera>.yaml` 的 `matrix_tag` 指向的 `models/homography/matrices/H_<tag>.npy` → 同一份鏡頭設定內的 `cctv_points`／`map_points` 算出的矩陣 → 都沒有時直接用 CCTV 像素座標。`matrix_tag` 指向的檔案不存在時直接報錯；舊的 `config/homography_points/<seq>.yaml` 不再讀取，存在時報錯。
- 誤差單位是像素，不是公尺；未經實測校正的事件數只能當作技術訊號，不能當成正式的安全結論。

## 追蹤參數 Grid Search

（原 grid-search.md）

```bash
python document/tracking/scripts/grid_search/grid_search_bytetrack.py   --target-class scooter
python document/tracking/scripts/grid_search/grid_search_botsort.py     --target-class scooter --tracker botsort
python document/tracking/scripts/grid_search/grid_search_botsort_reid.py --target-class person
```

| 參數 | 說明 |
|---|---|
| `--target-class` | 要調優的類別：`person`／`car`／`scooter`／`small_truck`／`bus`／`truck` |
| `--config`／`--track-config` | 基準設定（`--track-config` 不帶時讀 `--config` 的 `class_tracking:`） |
| `--tracker` | `botsort`／`bytetrack` |
| `--model` | 目前沒有作用；模型一律讀 `--config` 的 `models.det_model_path` |
| `--video-glob`／`--max-videos` | 指定影片範圍；`--max-videos` 預設 6 |
| `--params-subset` | 只搜尋指定參數，例如 `match_thresh,new_track_thresh` |
| `--dry-run` | 只計算組合數，不實際執行 |
| `--resume`／`--result-csv` | 從既有 CSV 接續（只跳過完全相同且已完成的組合） |
| `--output-root`／`--verbose` | 暫存輸出位置／印出逐幀進度 |
| （僅 botsort）`--conf`、`--iou`、`--imgsz`、`--frame_rate`、`--gmc_method` | 覆寫推論與 GMC 參數 |

- 分數是 `HOTA.AssA_mean`，屬於關聯指標，**不等於 HOTA**。
- 每個 trial 的流程固定：深拷貝參數 → patch `CLASS_TRACKING_PARAMS` → tracking → MOT 輸出 → TrackEval → 取分數 → 寫 CSV → 還原參數。無論成功、跳過或拋出例外，都會還原參數。
- 建議先用 `--dry-run` 看組合數，再用 `--max-videos 1` 做最小驗證。

## 驗證與視覺化工具

（原 validation-and-viz.md）

### 1. Homography 驗證

```bash
python document/conflict/scripts/homography/validate_homography.py
```

- 沒有任何參數（也不支援 `--help`，**直接執行就會開始驗證**）。它會掃描全部序列，對有 checkpoint 的序列輸出比對影片與誤差統計，其餘印出 `skipped (no_checkpoints)`。
- 輸出到 `models/homography/validation_output/`（`<seq>_compare.mp4`、`summary.csv`）。
- 目前只有 C000025 有 checkpoint，而且少於 4 點，所以會跳過誤差熱力圖。

### 2. 在序列影片上疊 GT／追蹤結果

```bash
python document/tools/scripts/visualization/visualize_gt_on_video.py \
  --trackeval_root <mot_annotation_<seq> 根目錄> \
  --video_path <來源影片，可自動偵測> \
  --output_video <輸出.mp4>
```

常用選項：`--show_class_filter person car`、`--color_by {class,id}`、`--no_id`、`--no_class`、`--show_conf`、`--no_legend`、`--bbox_alpha 0~1`、`--max_frames N`（除錯用）。`document/tools/scripts/visualization/visualize_gt_on_class_video.py` 的介面相同。
