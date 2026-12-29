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
8. [步驟 6：匯出偵測快取（偵測器 × Re-ID 比較矩陣）](#步驟-6匯出偵測快取偵測器--re-id-比較矩陣)
9. [步驟 7：產生矩陣設定檔（28 組）](#步驟-7產生矩陣設定檔28-組)
10. [步驟 8：逐組執行矩陣](#步驟-8逐組執行矩陣)
11. [步驟 9：產生矩陣報告](#步驟-9產生矩陣報告)
12. [步驟 10：策略組 S2（逐類重調參數）](#步驟-10策略組-s2逐類重調參數)
13. [遷移工具（已執行，僅供重現）](#遷移工具已執行僅供重現)
14. [設定參考（Configuration）](#設定參考configuration)
15. [疑難排解（Troubleshooting）](#疑難排解troubleshooting)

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
| 6 | `export_det_cache.py` | `config/tracking/matrix/detector_reid_matrix.yaml`、偵測權重、`cctv_all8_v1` 影片 | `runs/tracking/det_cache/<偵測器 id>/`（每序列一個 `.npz` 加 `manifest.json`） | 情境設定 `models.det_source` 指向該目錄後回到 2 |
| 6b | `run_parity_gate.py` | 步驟 6 建好的 `yolo11x_base` 快取、`botsort_reid_timm.yaml` | `runs/tracking/model_matrix/parity.json`、`parity_history.jsonl`、`parity/<嘗試>/`（兩份設定、日誌與追蹤輸出） | 通過後才能做步驟 8 |
| 7 | `generate_matrix_configs.py` | `config/tracking/matrix/detector_reid_matrix.yaml`、兩個基底 config | `runs/tracking/model_matrix/<run_id>/configs/<組合 id>.yaml`（28 份） | 8 |
| 8 | `run_matrix.py` | 步驟 7 的 `<run_id>/configs/`、通過的 `runs/tracking/model_matrix/parity.json`、各偵測器的快取 | `<run_id>/results.jsonl`（每組一行：done 加分數，或 failed 加錯誤摘要）、`<run_id>/logs/<組合 id>.log`、各組的 `track_eval/<組合 id>/` | 步驟 9 |
| 9 | `build_matrix_report.py` | 步驟 8 的 `<run_id>/results.jsonl`、`parity.json`、偵測快取 manifest、偵測 fair_val mAP50-95 | `document/tracking/reports/<日期>-detector-reid-tracking-matrix.md` 與熱力圖、散布圖兩張 SVG | — |
| 10 | `run_s2_attempt.py` | 步驟 8 的 `<run_id>/configs/` 與 `results.jsonl` | `<run_id>/s2_trials.jsonl`（每次嘗試一行）、`s2_state.json`、`s2/<組合 id>/`；被接受時 `config/tracking/matrix/accepted/<組合 id>.yaml` | 步驟 9（報告列出 S2 結果） |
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

> **注意**：矩陣的 S2 重調用步驟 7 產生的組合設定當 `--config`（例如 `runs/tracking/model_matrix/<run_id>/configs/<組合>.yaml`）：偵測來源由設定檔的 `models.det_source` 決定，設為 cache 時 grid search 不載入偵測權重、改讀偵測快取；評估的序列是該組合輸出目錄下的全部影片，`--max-videos` 預設 6 就是 C000025 的 6 段。沒有新增旗標。
>
> **注意**：`--model` 目前沒有作用，模型一律讀 `--config` 的 `models.det_model_path`；`--conf`、`--iou`、`--imgsz`、`--frame_rate`、`--gmc_method` 只有 `grid_search_botsort.py` 有。過去的 grid search 紀錄與可重跑的驗收設定在 `reports/grid_search/`。

## 步驟 5：驗證結果沒有改壞（golden 比對）

改動追蹤、評估或設定讀取邏輯後，重跑 golden 情境並與基準 `conflict2` 比對。輸出寫到 `runs/regression/golden/<run>/`，比對結果沒有差異時 exit status 為 0。

```bash
tests/golden/run_all.sh <run>                 # 跑全部 golden 情境；加 --dry-run 只列出步驟
python tests/golden/compare.py runs/regression/golden_archive/conflict2 <run>   # 與基準比對，容忍度 0
```

## 步驟 6：匯出偵測快取（偵測器 × Re-ID 比較矩陣）

比較不同偵測器時，先把每個偵測器對所有序列的逐幀偵測存成快取，追蹤流程再從快取讀取，不必每個組合都重跑推論。快取以 0.01 的信心下限推論，逐類門檻在讀取時才套用，所以 ByteTrack 與 BoTSORT 共用同一份快取。每個偵測器要在自己的 conda 環境執行，環境與權重記錄在 `config/tracking/matrix/detector_reid_matrix.yaml`。

```bash
python document/tracking/scripts/matrix/export_det_cache.py --detector yolo11x_base --dry-run   # 只印計畫（偵測器、權重、序列、輸出目錄），不載入模型
python document/tracking/scripts/matrix/export_det_cache.py --detector yolo11x_base             # 在 track_eval 環境匯出
/mnt/moris/miniconda3/envs/det_bench/bin/python document/tracking/scripts/matrix/export_det_cache.py --detector yolo26x   # yolo26x 用 det_bench 環境
python document/tracking/scripts/matrix/export_det_cache.py --detector yolo11x_base --sequences C000025_20251209145630_15s_1   # 只匯出指定序列（測試用）
```

在追蹤情境使用快取時，把 `models.det_source` 設為 `{type: cache, path: runs/tracking/det_cache/<偵測器 id>}`；沒有設定時行為與過去相同（即時推論）。

> **注意**：目標目錄或殘留的 `<id>.partial/` 已存在時一律拒絕寫入，不會覆寫；執行環境與定義檔的 `python` 不符也會拒絕。

建好 `yolo11x_base` 的快取後，要先通過一致性關卡才能跑矩陣：用 `botsort_reid_timm` 基底（Re-ID 關閉）分別以即時推論與快取各跑一次追蹤評估，合併 HOTA 與逐類 HOTA 的差距都要 ≤ 0.01（0–100 尺度）。結果寫入 `runs/tracking/model_matrix/parity.json`，每次嘗試另外追加到 `parity_history.jsonl`；未通過或執行中斷也會留下紀錄，`run_matrix.py` 看到沒通過就拒絕執行。

```bash
python document/tracking/scripts/matrix/run_parity_gate.py --dry-run     # 只印計畫（偵測器、快取、輸出資料夾），不執行
python document/tracking/scripts/matrix/run_parity_gate.py --approved    # 兩次追蹤會使用 GPU，必須先取得使用者同意
```

---

## 步驟 7：產生矩陣設定檔（28 組）

由矩陣定義檔與兩個基底 config 產生 28 份追蹤設定：7 個偵測器各 3 組 BoTSORT（Re-ID 無、原生、dinov2）加 1 組 ByteTrack（策略組 S1）。每份設定都從基底複製，只改 `models.det_source`（指向該偵測器的快取）、`models.det_model_path`、`paths.OUTPUT_ROOT`，BoTSORT 另外把 6 類的 `use_reid`／`model` 寫成同一個 Re-ID 水準。產生時會對每份設定與基底做結構化 diff，出現其他欄位的差異就失敗，且不寫出任何檔案。

```bash
python document/tracking/scripts/matrix/generate_matrix_configs.py --dry-run                   # 只列出 28 組的 id，不寫檔
python document/tracking/scripts/matrix/generate_matrix_configs.py --run-id matrix_20261229    # 寫到 runs/tracking/model_matrix/matrix_20261229/configs/
```

組合 id 的格式是 `<偵測器>__botsort_<none|native|dinov2>` 與 `<偵測器>__bytetrack`，每組的輸出目錄是 `runs/tracking/model_matrix/<run_id>/track_eval/<組合 id>`，彼此不重疊。

> **注意**：同一個 `--run-id` 已有設定時一律拒絕，不會覆寫；省略 `--run-id` 時以 `matrix_<日期>_<時間>` 命名。產生設定不需要 GPU，也不檢查快取是否已建立（快取在任務 4.1 才建立）。

---

## 步驟 8：逐組執行矩陣

依步驟 7 產生的設定，一次只跑一組（stage1 追蹤加 stage2 TrackEval），避免 GPU 競爭。每組結果寫入 `<run_id>/results.jsonl`：完成的記分數（逐類與合併的 HOTA、DetA、AssA、IDF1、IDSW，0–100 尺度）與耗時，失敗的記錯誤摘要，不以 0 分呈現。某一組失敗不影響其他組；再執行一次同一個指令會略過已完成的組、重跑失敗的組。

```bash
python document/tracking/scripts/matrix/run_matrix.py --run-id matrix_20261229 --dry-run                       # 只印計畫與一致性關卡狀態，不執行
python document/tracking/scripts/matrix/run_matrix.py --run-id matrix_20261229 --approved --only yolo11x_base__botsort_dinov2   # 煙霧測試：只跑指定的組
python document/tracking/scripts/matrix/run_matrix.py --run-id matrix_20261229 --approved                      # 全部 28 組（可中斷後重跑續跑）
```

> **注意**：沒有 `--approved` 不會執行，因為矩陣會使用 GPU，必須先取得使用者明確同意；`runs/tracking/model_matrix/parity.json` 沒有通過紀錄也一律拒絕（一致性關卡，快取與即時推論的 HOTA 差距要 ≤ 0.01）。任一組失敗時，所有組跑完後指令以非零狀態結束並列出失敗的組 id；各組的完整輸出在 `<run_id>/logs/<組合 id>.log`。

---

## 步驟 9：產生矩陣報告

只讀已記錄的結果，產生報告（markdown）、合併 HOTA 熱力圖與偵測 mAP 對追蹤 HOTA 的散布圖（SVG）。失敗與未執行的組合在表中以文字標示，不填 0；報告列出一致性關卡結果、各偵測器的 ultralytics 版本與環境、單一鏡頭與 S2 同資料調參等限制。已存在的報告不會被覆寫。

```bash
python document/tracking/scripts/matrix/build_matrix_report.py --run-id matrix_20261229   # 讀 results.jsonl，寫入 document/tracking/reports/<今天日期>-detector-reid-tracking-matrix.*
python document/tracking/scripts/matrix/build_matrix_report.py --run-id matrix_20261229 --date 2026-12-29   # 指定報告日期（檔名用）
```

> **注意**：偵測 mAP50-95 讀 `runs/detection/finetune/` 下的評估 JSON（與 README 偵測表同一來源）；缺檔的偵測器不會畫在散布圖上，CLI 會列出被略過的名稱。

---

## 步驟 10：策略組 S2（逐類重調參數）

對前 2 名組合逐類重調 tracker 參數。一次嘗試只調一個類別：以 Re-ID BoTSORT 的 grid search 搜尋 `--params-subset` 指定的參數（Re-ID 權重與其餘參數不變），把最佳參數寫成候選設定，完整評估 6 段序列，再與該組合的原始結果比較：合併 HOTA 至少 +0.5、每類 HOTA 下降不超過 0.5、IDSW 不增加才算接受。接受的參數成為下一次嘗試的起點，判定一律對照原始結果。每個組合最多 8 次。

```bash
python document/tracking/scripts/matrix/run_s2_attempt.py --run-id matrix_20261229 --combo yolo11x_base__botsort_dinov2 --dry-run   # 只印這次會調哪個類別與設定，不執行
python document/tracking/scripts/matrix/run_s2_attempt.py --run-id matrix_20261229 --combo yolo11x_base__botsort_dinov2 --approved  # 跑一次嘗試（預設調 HOTA 最低且還沒試過的類別）
python document/tracking/scripts/matrix/run_s2_attempt.py --run-id matrix_20261229 --combo yolo11x_base__botsort_dinov2 --finalize  # 把被接受的設定另存為 accepted/<組合>.yaml（不覆寫）
```

> **注意**：沒有 `--approved` 不會執行，因為 grid search 與評估會使用 GPU；目前只支援 Re-ID 的 BoTSORT 組合（`botsort_native`、`botsort_dinov2`）。grid search 的 imgsz、iou、frame_rate 一律取自組合設定（`frame_rate: auto` 讀影片實際幀率並四捨五入），否則會與偵測快取的 imgsz 不符而失敗。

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
| `models.det_source` | 未設定（即時推論） | `{type: live}` 或 `{type: cache, path: <快取目錄>}`；快取的 imgsz、iou、序列與幀數必須相符，否則失敗 |
| `--detector`（`export_det_cache.py`） | 必填 | 矩陣定義檔 `detectors` 內的偵測器 id |
| `--matrix`（`export_det_cache.py`） | `config/tracking/matrix/detector_reid_matrix.yaml` | 矩陣定義檔：快取設定、基底 config、Re-ID 水準、7 個偵測器的權重與環境 |
| `--base-config`／`--sequences`／`--output-root`／`--dry-run` | `bytetrack`／全部序列／定義檔的 `cache.root`／關閉 | 取序列清單的基底 config、只匯出指定序列、快取根目錄、只印計畫 |
| `--run-id`（`generate_matrix_configs.py`） | `matrix_<日期>_<時間>` | 執行目錄名稱；已存在的執行一律拒絕 |
| `--matrix`／`--output-root`／`--dry-run`（`generate_matrix_configs.py`） | 定義檔／`runs/tracking/model_matrix`／關閉 | 矩陣定義檔、執行目錄的上層、只列出組合 |
| `--detector`／`--cache-root`／`--approved`／`--dry-run`（`run_parity_gate.py`） | `yolo11x_base`／定義檔的 `cache.root`／關閉／關閉 | 檢查哪個偵測器的快取、快取根目錄、使用者已同意執行（沒有就不執行）、只印計畫 |
| `--min-free-gb`（`run_matrix.py`、`run_parity_gate.py`） | `20` | 每次追蹤前檢查磁碟剩餘空間，低於這個值就停止（影片輸出會佔用空間） |
| `--combo`／`--target-class`／`--params-subset`／`--accepted-dir`／`--finalize`（`run_s2_attempt.py`） | 必填／HOTA 最低且未試過的類別／`match_thresh,second_match_thresh,unconfirmed_match_thresh`／`config/tracking/matrix/accepted`／關閉 | 要重調的組合、指定類別、grid search 可改的參數、被接受設定的輸出資料夾、改為寫出被接受的設定 |
| `--imgsz`／`--iou`／`--frame_rate`（`grid_search_botsort_reid.py`） | `1280`／`0.50`／`30` | 與腳本原本寫死的值相同；用偵測快取時 imgsz 必須與快取相同（640） |
| `--run-id`（`run_matrix.py`、`build_matrix_report.py`、`run_s2_attempt.py`） | 必填 | 步驟 7 產生的執行目錄名稱 |
| `--date`／`--reports-dir`／`--cache-root`／`--finetune-root`（`build_matrix_report.py`） | 今天／`document/tracking/reports`／定義檔的 `cache.root`／`runs/detection/finetune` | 報告檔名日期、輸出資料夾、快取 manifest 位置、偵測評估 JSON 位置 |
| `--only`／`--approved`／`--dry-run`（`run_matrix.py`） | 全部組／關閉／關閉 | 只跑指定的組合 id、使用者已同意執行（沒有就不執行）、只印計畫 |
| `--matrix`／`--output-root`／`--python`（`run_matrix.py`） | 定義檔／`runs/tracking/model_matrix`／目前的 python | 矩陣定義檔、執行目錄的上層（也放 `parity.json`）、執行 `track_eval.py` 的 python |
| `cache.conf_floor`／`imgsz`／`iou`（定義檔） | `0.01`／`640`／`0.50` | 快取的推論參數；`imgsz`、`iou` 必須與基底 config 相同 |

完整欄位說明見 [`guide.md`](guide.md#主流程track_evalpy) 的「情境設定檔結構」。

---

## 疑難排解（Troubleshooting）

- **追蹤參數沒有生效，結果和預設 `bytetrack.yaml` 一樣** — `load_track_config()` 必須在 `create_tracker()`／`Detector` 建立之前呼叫；順序錯了不會報錯，只會悄悄用到預設或舊的參數。
- **載入新 config 後 BoTSORT 的類別設定沒有更新** — BoTSORT 在建立時就固定類別集合；載入新 config 後要重新建立 tracker。
- **開啟 ReID 後追蹤明顯變慢** — ReID 會讓每幀的追蹤時間成倍增加；預設關閉，實驗結論是只對 person 有幫助、scooter 會變差。
- **golden 比對出現差異** — 容忍度是 0（TOLERANCE 0），任何非零差異都代表行為改變，需要找出原因；基準已在 2026-12-21 環境重裝後改為 `conflict2`，請確認比對的是 `runs/regression/golden_archive/conflict2`，換基準的紀錄見 `tests/golden/TOLERANCE.md`。

細部規則見 [`guide.md`](guide.md) 與 [`baseline-scores.md`](baseline-scores.md)，歷史紀錄見 `reports/`。
