# 追蹤評估（Tracking）：How to Use

這個任務對評測影片做 YOLO11 偵測 + class-aware 追蹤（stage1），再以 TrackEval 計算 HOTA／CLEAR／Identity（stage2），必要時接衝突事件分析（stage3）。
主要輸入是 `config/tracking/<scenario>.yaml` 與 `config/datasets.yaml` 登記的 `cctv_all8_v1`（`dataset/track/cctv_all8_v1/`）；輸出預設寫到 `runs/tracking/track_eval/`（7 欄軌跡、Excel 報表、`Demo.mp4`）。
另附逐類別追蹤參數的 grid search，以及追蹤資料集的遷移與驗證工具。

---

## 目錄

1. [快速開始（Quick start）](#快速開始quick-start)
2. [流程總覽](#流程總覽)
3. [步驟 1：驗證追蹤資料集](#步驟-1驗證追蹤資料集)
4. [步驟 2：執行追蹤評估流程](#步驟-2執行追蹤評估流程)
5. [步驟 3：只重跑 TrackEval 評估](#步驟-3只重跑-trackeval-評估)
6. [步驟 4：逐類別參數 Grid Search](#步驟-4逐類別參數-grid-search)
7. [步驟 5：驗證結果沒有改壞（golden 比對）](#步驟-5驗證結果沒有改壞golden-比對)
8. [遷移工具（已執行，僅供重現）](#遷移工具已執行僅供重現)
9. [設定參考（Configuration）](#設定參考configuration)
10. [疑難排解（Troubleshooting）](#疑難排解troubleshooting)

---

## 快速開始（Quick start）

> **前置條件**：在 repo 根目錄執行，使用 `/mnt/moris/miniconda3/envs/track_eval/bin/python`（下文以 `python` 代稱）；`dataset/track/cctv_all8_v1/` 已存在。

```bash
python document/tracking/scripts/track_dataset/validate_track_dataset.py   # 唯讀檢查資料集
python track_eval.py                                                       # 預設 config/tracking/bytetrack.yaml，跑 stage1 + stage2
python track_eval.py --config config/tracking/botsort_noreid.yaml          # 換成 BoTSORT（不開 ReID）情境
```

---

## 流程總覽

| 步驟 | 指令 | 輸入 | 輸出 | 下一步 |
|---|---|---|---|---|
| 1 | `validate_track_dataset.py` | `dataset/track/cctv_all8_v1/`（不存在時驗證舊版 `cctv_all8`） | 終端報告；`--report-dir` 時寫 `validation_report.md/json` | 2 |
| 2 | `track_eval.py`（等同 `run_pipeline.py`） | 情境 config、偵測權重、`cctv_all8_v1` | `OUTPUT_ROOT/annotations_all8/`、`trackeval_output/`、`Demo.mp4` | 3 或 4 |
| 3 | `run_evaluation.py` | 既有的 stage1 輸出 | `trackeval_output/<seq>/` Excel 報表 | 4 |
| 4 | `grid_search_bytetrack.py`／`grid_search_botsort.py`／`grid_search_botsort_reid.py` | 基準 config、目標類別 | 結果 CSV（分數 `HOTA.AssA_mean`） | 把最佳參數寫入新情境 config，回到 2 |
| 5 | `tests/golden/run_all.sh` + `tests/golden/compare.py` | 改動後的程式 | `runs/regression/golden/<run>/`、比對報告 | 完成 |
| — | `migrate_track_dataset.py`（已執行） | 舊版 `dataset/track/cctv_all8*` | `dataset/track/cctv_all8_v1/`（hardlink） | 1 |

---

## 步驟 1：驗證追蹤資料集

唯讀檢查 GT 格式、frame／影像對應、seqinfo、重複影像與 split 洩漏；目的地存在時驗證 `cctv_all8_v1`，否則驗證舊目錄。它等同 `migrate_track_dataset.py --validate`。

```bash
python document/tracking/scripts/track_dataset/validate_track_dataset.py \
  --report-dir <報告目錄> \          # 寫出 validation_report.md/json
  --compare-source-pairs \           # 逐位元比對 img1 與 sources 影像（會讀全部影像一次）
  --raw-video <raw 錄影>             # 名稱含 _<14 位時間戳>_，檢查 _1/_2 片段重疊；可重複指定
```

> **注意**：`--compare-source-pairs` 會讀完所有影像，一般檢查不需要加。

## 步驟 2：執行追蹤評估流程

`track_eval.py` 依序呼叫 `load_track_config()` → `load_config()` → `TrackingEvalPipeline`，再依 config 的 `stages.run_stage1/2/3` 執行各階段。`document/tracking/scripts/pipeline/run_pipeline.py` 的介面相同。

```bash
python track_eval.py --config config/tracking/bytetrack.yaml           # ByteTrack（預設情境）
python track_eval.py --config config/tracking/botsort_noreid.yaml      # BoTSORT，不開 ReID
python track_eval.py --config config/tracking/botsort_reid.yaml        # BoTSORT + 逐類別 ReID
python track_eval.py --config config/tracking/botsort_reid_timm.yaml   # BoTSORT + 本地訓練的 Re-ID 模型
python track_eval.py --config <config> --track-config <tracker_yaml>   # 另外指定 class-aware tracker 參數；不帶時讀 config 內的 class_tracking:
python document/tracking/scripts/pipeline/run_pipeline.py --config <config>   # 同上，另一個入口
```

> **注意**：新實驗請另外建 config，不要覆寫既有的基準情境；config 區塊名稱是穩定介面，不能改名。

## 步驟 3：只重跑 TrackEval 評估

對既有的 stage1 輸出重跑 stage2（GT shadow、忽略區域前處理、TrackEval），不重新追蹤，也不改動來源 GT 或 stage1 軌跡。

```bash
python document/tracking/scripts/pipeline/run_evaluation.py --config config/tracking/bytetrack.yaml   # 與產生 stage1 輸出時同一份 config
```

## 步驟 4：逐類別參數 Grid Search

每次只調一個類別，分數是 `HOTA.AssA_mean`（關聯指標，不等於 HOTA）。先用 `--dry-run` 看組合數，再用 `--max-videos 1` 做最小驗證。

```bash
python document/tracking/scripts/grid_search/grid_search_bytetrack.py --target-class scooter --dry-run   # 只印組合數
python document/tracking/scripts/grid_search/grid_search_bytetrack.py --target-class scooter --max-videos 1   # 最小驗證；預設 6 支影片
python document/tracking/scripts/grid_search/grid_search_botsort.py --target-class scooter --tracker botsort \
  --params-subset match_thresh,new_track_thresh   # 只搜尋指定參數，其餘沿用目前設定
python document/tracking/scripts/grid_search/grid_search_botsort_reid.py --target-class person \
  --resume --result-csv <既有結果.csv>             # 從既有 CSV 接續，跳過已完成的組合
```

> **注意**：`--model` 目前沒有作用，模型一律讀 `--config` 的 `models.det_model_path`；`--conf`、`--iou`、`--imgsz`、`--frame_rate`、`--gmc_method` 只有 `grid_search_botsort.py` 有。過去的 grid search 紀錄與可重跑的驗收設定在 `reports/grid_search/`。

## 步驟 5：驗證結果沒有改壞（golden 比對）

改動追蹤、評估或設定讀取邏輯後，重跑 golden 情境並與基準 `conflict2` 比對。輸出寫到 `runs/regression/golden/<run>/`，比對結果沒有差異時 exit status 為 0。

```bash
tests/golden/run_all.sh <run>                 # 跑全部 golden 情境；加 --dry-run 只列出步驟
python tests/golden/compare.py runs/regression/golden_archive/conflict2 <run>   # 與基準比對，容忍度 0
```

---

## 遷移工具（已執行，僅供重現）

`migrate_track_dataset.py` 把舊版 `dataset/track/cctv_all8*` 整理成單一版本 `dataset/track/cctv_all8_v1/`，只建 hardlink，不複製也不刪除。預設是 dry run；從 HF 下載舊版面並依 `document/project/hf-restore.md` 2.3 重建子集 symlink 後，才需要再執行 `--apply`。

```bash
python document/tracking/scripts/migrate/migrate_track_dataset.py --dry-run --preview-dir <預覽目錄>   # 只寫 plan.tsv 與草稿檔（須在目的地之外）
python document/tracking/scripts/migrate/migrate_track_dataset.py --apply                              # 執行計畫；目的地已存在時拒絕
python document/tracking/scripts/migrate/migrate_track_dataset.py --validate --report-dir <報告目錄>    # 唯讀驗證（同 validate_track_dataset.py）
```

---

## 設定參考（Configuration）

| 設定檔／參數 | 預設值 | 用途 |
|---|---|---|
| `--config` | `config/tracking/bytetrack.yaml` | 情境設定檔（完整、自包含） |
| `--track-config` | 無（讀 `--config` 的 `class_tracking:`） | 另外指定 class-aware tracker 參數 YAML |
| `paths.dataset` | `cctv_all8_v1` | 對照 `config/datasets.yaml` 的資料集 id |
| `paths.OUTPUT_ROOT` | `./runs/tracking/track_eval` | 輸出根目錄 |
| `models.det_model_path` | `./models/detection/yolo11x_dennis.pt` | 偵測權重（grid search 也讀這裡） |
| `stages.run_stage1/2/3` | `true`／`true`／未啟用（`bytetrack.yaml` 未列 stage3） | 要跑哪幾個階段 |
| `eval_flags.run_det_eval`／`run_track_eval` | `false`／`true` | 只控制 stage2 內部做 detection 或 tracking 評估 |
| `tracking_params.tracker` | `bytetrack` | `bytetrack`｜`botsort` |
| `tracking_params.frame_rate` | `30` | 數值，或 `auto`（讀影片實際幀率） |
| `tracking_params.gmc_method` | `ecc` | 只對 BoTSORT 有作用 |
| `class_tracking.class_tracking_params.<class>` | 依情境 | 逐類別匹配門檻、`track_buffer`、`use_reid` 等 |
| `--max-videos`（grid search） | `6` | grid search 使用的影片數 |

完整欄位說明見 [`guide.md`](guide.md#主流程track_evalpy) 的「情境設定檔結構」。

---

## 疑難排解（Troubleshooting）

- **追蹤參數沒有生效，結果和預設 `bytetrack.yaml` 一樣** — `load_track_config()` 必須在 `create_tracker()`／`Detector` 建立之前呼叫；順序錯了不會報錯，只會悄悄用到預設或舊的參數。
- **載入新 config 後 BoTSORT 的類別設定沒有更新** — BoTSORT 在建立時就固定類別集合；載入新 config 後要重新建立 tracker。
- **開啟 ReID 後追蹤明顯變慢** — ReID 會讓每幀的追蹤時間成倍增加；預設關閉，實驗結論是只對 person 有幫助、scooter 會變差。
- **golden 比對出現差異** — 容忍度是 0（TOLERANCE 0），任何非零差異都代表行為改變，需要找出原因；基準已在 2026-12-21 環境重裝後改為 `conflict2`，請確認比對的是 `runs/regression/golden_archive/conflict2`，換基準的紀錄見 `tests/golden/TOLERANCE.md`。

細部規則見 [`guide.md`](guide.md) 與 [`baseline-scores.md`](baseline-scores.md)，歷史紀錄見 `reports/`。
