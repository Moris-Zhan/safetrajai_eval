# 指令索引

所有指令都在 repo 根目錄、conda env `track_eval` 中執行（另有說明的除外）。完整參數見 [`CLAUDE.md`](../CLAUDE.md) 與各腳本的 `--help`。

`tests/test_readme_coverage.py` 要求 `document/*/scripts/` 的每支腳本與 `config/` 的每份設定都出現在 `README.md` 或本檔。新增腳本或設定時，請同步補在這裡。

## 主流程

| 指令 | 用途 |
|---|---|
| `python track_eval.py --config config/tracking/bytetrack.yaml` | stage1 追蹤＋stage2 TrackEval；`stages.run_stage1/2/3` 控制階段。同樣用法：`botsort_noreid.yaml`、`botsort_reid.yaml`、`botsort_reid_timm.yaml`（Re-ID 驗收基準，6 類關閉） |
| `python document/tracking/scripts/pipeline/run_pipeline.py --config <config>` | 與 `track_eval.py` 等價的入口 |
| `python document/tracking/scripts/pipeline/run_evaluation.py --config <config>` | 只對既有 stage1 輸出重跑 stage2 |
| `python track_eval.py --config config/collision/collision_detect.yaml` | stage1＋stage3（TTC／PET） |
| `python track_eval.py --config config/collision/conflict_analysis.yaml` | 另外計算公尺單位的衝突指標；只在 `scale_check: passed` 的鏡頭計算，其餘只寫 `summary.json` 並記錄略過原因 |

輸出在 `runs/tracking/track_eval/`。要縮小範圍，在 config 的 `paths:` 加 `SOURCE_VIDEO_DIR` 指定單一序列。資料集對照表是 `config/datasets.yaml`。

## 調參（grid search）

針對**單一類別**掃描追蹤參數；全量掃描會跑完整 stage1＋stage2，執行前先確認範圍，並先用 `--dry-run` 看組合數。

| 腳本 | 預設設定檔 |
|---|---|
| `document/tracking/scripts/grid_search/grid_search_bytetrack.py` | `config/grid_search/grid_search_bytetrack.yaml` |
| `document/tracking/scripts/grid_search/grid_search_botsort.py` | `config/grid_search/grid_search_botsort.yaml` |
| `document/tracking/scripts/grid_search/grid_search_botsort_reid.py` | `config/tracking/botsort_reid.yaml`，另需 Re-ID 權重 |

```bash
python document/tracking/scripts/grid_search/grid_search_bytetrack.py --target-class scooter --dry-run
python document/tracking/scripts/grid_search/grid_search_botsort.py --target-class scooter --tracker botsort --max-videos 1
```

## 衝突事件與 Homography（stage3）

程式碼中的 `collision` 指**衝突事件**（TTC／PET 低於門檻的接近事件），不是實際碰撞。選用輸出都在情境 config 開啟，預設關閉：

| 選項 | 輸出 | 說明 |
|---|---|---|
| `counting: {enabled: true}` | `collision_output/<seq>/counting/` | 計數線流量；先用選點器畫線存成 `config/counting_lines/<camera>.yaml`。[`counting-guide.md`](conflict/counting-guide.md) |
| `conflict_analysis.bev_video` | `conflict/bev.mp4` | 衛星圖上的軌跡、事件連線與計數線。[`bev-video-guide.md`](conflict/bev-video-guide.md) |
| `conflict_analysis.blind_area` | `conflict/blind_area.csv` | 大型車輛造成的 ROI 盲區比例，需要 `camera_view_point`，視為 2D、會高估。[`blind-area-guide.md`](conflict/blind-area-guide.md) |

Homography 鏡頭設定（`config/homography/<camera>.yaml`）依下列順序操作，後三者會連網：

| 步驟 | 腳本 | 用途 |
|---|---|---|
| 驗證 | `document/conflict/scripts/homography/validate_homography.py` | 批次驗證既有矩陣，**會覆寫** `models/homography/validation_output/`；沒有參數 |
| 驗收 | `document/conflict/scripts/homography/acceptance_check.py` | 讀驗證輸出的 `summary.csv`，套用誤差門檻判定每支鏡頭是否通過；門檻 `ACCEPTANCE_RMSE_M` 目前刻意留 `None`（待補實測數據），此時回報 `threshold_tbd`，不會誤報通過或失敗 |
| 1 遷移 | `document/conflict/scripts/migrate/migrate_homography_config.py` | 舊的 tag 鍵資料 → 鏡頭鍵設定，先用 `--dry-run` |
| 2 經緯度 | `document/conflict/scripts/homography/geocode_cameras.py` | OSM Overpass 查詢，Google 備援；先出候選表再 `--apply` |
| 3 比例尺 | `document/conflict/scripts/homography/check_homography_scale.py` | 以已知長度地物核對比例尺，寫入 `scale_check` |
| 底圖 | `document/conflict/scripts/homography/download_satellite.py` | 下載衛星圖，`--purpose verify\|basemap` |

金鑰從環境變數或 repo 根目錄的 `.env`（git 忽略）讀取（`GOOGLE_MAPS_API_KEY`、`GOOGLE_MAPS_DEMO_API_KEY`；Demo Key 只能用於 `verify`），程式不會印出金鑰值，文件與紀錄也不要貼金鑰。這些腳本都是手動執行，不在 pipeline 中。沒有 `scale_check: passed` 的鏡頭單位維持像素。

## 選點器與視覺化

| 腳本 | 用途 |
|---|---|
| `document/tools/scripts/picker/make_roi_picker.py --camera <camera>` | 產生 ROI 離線點選頁，輸出到 `runs/tools/roi_picker/`。[`roi-guide.md`](conflict/roi-guide.md) |
| `document/tools/scripts/picker/make_picker.py --camera <camera> --mode <mode>` | 離線點選頁，`--mode` 為 `homography`、`checkpoints`、`counting-lines`、`camera-position`；頁面產生 YAML，工具不修改任何 config |
| `document/tools/scripts/picker/serve_picker.py [--host] [--port 8765]` | 把選點器部署成網頁服務，需要存取權杖，**純 HTTP，只在信任網路、SSH 通道或 `kubectl port-forward` 使用**。[`picker-guide.md`](tools/picker-guide.md) |
| `document/tools/scripts/visualization/visualize_gt_on_video.py` | 把人工 GT 疊在序列影片上 |
| `document/tools/scripts/visualization/visualize_gt_on_class_video.py` | 把追蹤結果疊在序列影片上，檢查 ID switch 與跨類別誤配 |

## Re-ID 資料與訓練

資料流程是 **蒐集 → 標記 → 自動排除 → 抽查 → 人工排除 → 碎片合併 → manifest → 訓練 → 驗收**。各腳本的前提與用法見 [`reid/reid-data-tools.md`](reid/reid-data-tools.md) 與 [`document/reid/reid-data-README.md`](../document/reid/reid-data-README.md)；寫入類腳本不帶 `--apply` 時只列印計畫。

| 階段 | 腳本／設定 |
|---|---|
| 蒐集 | `config/reid/reid_crops.yaml`（只跑 stage1）、`config/reid/botsort_save_reid_crops.yaml`、`config/reid/botsort_save_reid_crops_video.yaml` |
| 標記與排除 | `document/reid/scripts/data/detect_contamination.py`、`apply_auto_exclusions.py`、`generate_identity_review.py`、`summarize_audit.py`、`apply_review_exclusions.py` |
| 碎片合併 | `document/reid/scripts/data/extract_fragment_features.py`、`build_fragment_merges.py`、`config/reid/fragment_merge.yaml` |
| manifest | `document/reid/scripts/data/build_reid_split.py`、`config/reid/reid_split.yaml`；舊版面遷移成 `dataset/reid/<version>/`：`document/reid/scripts/migrate/migrate_to_versions.py`（預設 dry-run，`--apply`／`--verify`／`--cleanup`） |
| 訓練與驗收 | `document/reid/scripts/train/pack_manifest.py`、`train_reid.py`、`eval_reid.py`、`fusion_distance_stats.py`、`acceptance_grid.py` |

新模型要上線，須在調參序列上與驗收基準比較：結果不變差，而且 IDSW 減少或 IDP 上升；只有 val mAP 上升不算通過。**從 HF 還原後不要執行 `pack_manifest.py`**：打包檔已還原，個別裁切 JPEG 不在 HF。

## 偵測資料與 CVAT 覆核

這條線用目前在用的偵測權重（`models/detection/yolo11x_dennis.pt`）產生偽標籤，匯入自架的 CVAT，再以腳本輔助人工覆核，用來精煉偵測資料集。背景與決議見 [`training_eval_audit.md`](project/reports/training_eval_audit.md)，CVAT 的啟停與覆核流程見 [`detection/cvat-operations.md`](detection/cvat-operations.md)，標註規則見 [`detection/labeling-guide.md`](detection/labeling-guide.md)。

### 取樣與偽標籤

| 腳本 | 用途 |
|---|---|
| `document/detection/scripts/data/sample_and_pseudolabel.py` | Pilot 階段：對 `detection_source` 挑出的 10 個檔案依固定秒數間隔取樣，用 `yolo11x_dennis.pt` 產生偽標籤。只做取樣與偽標籤，不做人工覆核與資料集切分 |
| `document/detection/scripts/data/track_pilot_videos.py` | 對同一份 10 支影片跑完整逐幀 class-aware 追蹤（沿用 `botsort_reid_timm.yaml`），輸出到 `runs/detection/label_review/pilot_v1_tracking/`，供把 track ID 一起匯入 CVAT |
| `cvat/nuclio/yolo11_detector/` | CVAT 自動標註用的 Nuclio 函式（`cvat/nuclio/deploy.sh` 部署，nuctl 在 `cvat/bin/nuctl`；`function-gpu.yaml`）。`main.py` 與 `model_handler.py` 是函式本體，不是人會執行的 CLI |

### 調教評估與 fair_val（`track_eval` 環境，見 [`detection/finetune-plan.md`](detection/reports/finetune-plan.md)）

| 腳本 | 用途 |
|---|---|
| `document/detection/scripts/train/eval_finetune.py` | 在 export 的 val split 上比較多組權重，逐鏡頭與合併報告（評估規則見 `dataset-build-rules.md` 第 8 節）；加 `--sets tune refine_val fair_val [--imgsz 640 960] --out <json>` 則一次評估三個評估集（整體與逐序列／逐鏡頭、逐類別 mAP50-95 與 mAP50），供精煉輪次判定 |
| `document/detection/scripts/refine/refine_round.py` | 精煉輪次控制（change `iterative-label-refinement`）：`labels --name hl_v1` 凍結人工標籤集並切出精煉驗證幀與 30 秒間隔；`refine-val` 建立精煉驗證幀的評估資料集 |
| `document/detection/scripts/refine/consistency_check.py` | 自動標籤的一致性檢查：標籤產生模型在原圖、水平翻轉、512、800 與前後 ±2 幀上推論，每個框判為 `stable`／`suspect`（`tta_partial`、`tta_class`、`temporal_class`、`temporal_isolated`、`temporal_unchecked`）／`low`，寫成 `check.jsonl`；會讀原始影片，執行前先用 `refine_round.py check` 預覽幀數 |
| `document/detection/scripts/refine/agent_verdicts.py` | 可疑框的 Claude 子代理判斷：12 格拼圖（框外擴 50%、短邊至少 96 px、紅框標目標）與 `batch_<k>.json`、`verdict_<k>.json` 的驗證、快取 `agent_cache.jsonl`；由 `refine_round.py agent-prepare`（預設只預覽，`--run` 才解碼影格）與 `agent-collect` 呼叫；提示詞在 `document/detection/scripts/refine/agent_verdict_prompt.md` |
| `document/detection/scripts/train/bench_detectors.py` | 多架構偵測器比較（change `iterative-label-refinement`）：`run --model <名稱> --export ft_r2 --train-list <清單>` 用各模型自己環境（`det_bench`；YOLOv13 用 `det_bench_v13`）的 Python 執行共用的 `train_finetune.py` 與 `eval_finetune.py`，並記錄套件版本、權重 sha256、參數量與含 NMS 的單張延遲到 `runs/detection/finetune/bench/<名稱>/bench_record.json`；`track_eval` 不會被使用 |
| `document/detection/scripts/train/build_eval_report.py` | 評測報告（change `iterative-label-refinement`）：只讀精煉與多架構比較各步驟輸出的 JSON，產生 `models/detection/評測報告_標籤精煉與多架構比較.md` 與 `runs/detection/finetune/refine/report/index.html`；不評估、不含影像。`--root`、`--out-md`、`--out-html` 可改位置 |
| `document/detection/scripts/data/export_human_override.py` | 複製一份 export，把人工覆核的幀換成原始影格加人工框（ignore 塗灰 114）；`--labels hl_v1 --split train` 改用凍結的人工標籤集，只換訓練幀，並移除精煉驗證幀與其 30 秒內的影格 |
| `document/detection/scripts/data/count_detection_errors.py` | 在 val split 上以固定信心門檻逐鏡頭、逐類別計算誤報與漏框；`--dump-fp` 輸出誤報清單給 `serve_fp_review.py` |
| `document/detection/scripts/refine/compare_label_style.py` | `style`：訓練標籤與 cctv_all8 GT 的風格距離關卡；`thresholds`：偽標籤門檻檢查 |
| `document/detection/scripts/migrate/migrate_detection_layout.py` | 把 `dataset/detection/` 從舊的功能式結構（`exports/`、`human/`、`refine/`、`pseudo/`）搬成版本式結構（`<version>/`、`eval/`、`sources/`、`temp/`）；預設只 dry-run 印出計畫與檔案數，`--apply` 才用同磁碟 `mv` 改名並寫 `sources/migration_moves.json`；已搬過時什麼都不做 |
| `document/detection/scripts/data/build_fair_val.py` | 從 C000012、C000056 驗證序列平均抽幀，產生基準模型底稿 `dataset/detection/eval/fair_val/prefill.json`，建一次 |
| `document/detection/scripts/data/build_train_pilot.py` | 訓練標籤人工修正試點：從 7 支訓練鏡頭挑主動 75＋隨機 75 幀，產生基準模型底稿（`low_conf`／`overlap`／`check_class` 旗標）到 `dataset/detection/sources/review/train_pilot/`，建一次；`--random 0 --out <dir> --exclude-manifest <manifest> --take-all <cam...> --per-camera-floor N` 是只用主動分數的後續輪次（第二輪：`dataset/detection/sources/review/train_r2`） |
| `document/detection/scripts/data/prelabel_round.py` | 覆核輪次的暫時底稿模型（不是微調候選）：`export` 用試點與這一輪已完成幀的人工標籤匯出（ignore 塗灰，每段序列保留約 20% 已完成幀當比較用）→ 用 `train_finetune.py` 訓練 → `compare` 在保留幀上比較基準模型與暫時模型的底稿各需幾次修改 → `prefill` 對還沒開啟的幀產生新底稿 `dataset/detection/sources/review/<round>/prefill_<name>.json` |

### 與 CVAT 往來（需要 `cvat_sdk`）

`cvat_sdk` 裝在獨立 venv `cvat/deploy/cvat_client_venv`，不在 `track_eval`；這個 venv 沒有 cv2。連線資訊從環境變數或 `.env` 讀取（`CVAT_URL`、`CVAT_USERNAME`、`CVAT_PASSWORD`），不要把值寫進文件或回覆。

| 腳本 | 用途 |
|---|---|
| `cvat/review/fetch_task_annotations.py` | 把 CVAT task 的全部追蹤標註抓成 JSON（`runs/detection/label_review/pilot_v1_annotations.json`），供覆核網頁使用 |
| `cvat/review/apply_corrections.py` | 把 `corrections.csv`（欄位 `track_id,action,new_label,reason`；`delete` 或 `relabel`）套用回 CVAT。套用前一定先備份目前標註，套用後重新抓一次驗證 |
| `cvat/review/create_fair_val_task.py` | 建立 fair_val task、上傳影像並匯入底稿（矩形 shape，每類別有 `low_conf` 屬性），task id 寫入 `fair_val/cvat_task.json` |
| `cvat/review/export_fair_val.py` | 把 fair_val task 目前的框匯出成 YOLO 標籤、`annotations_<UTC>.json` 快照與 `data.yaml`；可重複執行 |
| `cvat/review/create_train_pilot_task.py` | 建立訓練標籤修正試點 task：job 1 是主動部分、job 2 是隨機部分，底稿帶 `low_conf`／`overlap`／`check_class` 屬性，task id 與 job 對照寫入 `train_pilot/cvat_task.json` |
| `cvat/review/backup_cvat_task.py` | 把 CVAT task 的備份（標註＋影像，CVAT 自己的備份格式）下載到 `dataset/detection/sources/cvat_backups/task<id>_<建立時間>_<備份時間>.zip`；不帶參數立刻備份一次，`--watch` 每 10 分鐘只備份有變動的任務（保留最近 10 份＋每天最後一份，紀錄在 `backup.log`）；環境重啟後用 CVAT 的「Create from backup」還原 |
| `cvat/review/fetch_train_pilot.py` | 抓訓練試點 task 目前的標註，存成覆核頁用的快照 `runs/detection/label_review/train_pilot/snapshot_<UTC>.json`（旗標與信心值從 `prefill.json` 對應） |
| `cvat/review/train_pilot_artifact.html` | 訓練試點覆核頁（claude.ai 私人 artifact 的頁面原始碼）：每框 6 類／ignore／刪除、改框、補漏標，低信心框預設 ignore，記錄每幀工時，答案存在 artifact 資料庫；另有重疊確認與統計分頁、「這批完成，請同步」按鈕 |
| `cvat/review/sync_train_pilot_review.py` | artifact 覆核的本機端：`plan --answers <db 匯出檔>` 產生 `final_<UTC>.json`（完成且沒有待確認重疊的幀＋修正率＋工時）；`build-data` 產生 artifact 的 `data.json` 與影像 |
| `cvat/review/sync_train_pilot.sh` | 一次跑完同步：plan → 寫回 CVAT → 新快照 → `data.json`（Claude 先把 artifact 資料庫匯出成 JSON，之後重新發布 `data.json`） |
| `cvat/review/review_server.py --round <round>` | 本機版的訓練標籤覆核頁（第二輪起取代 artifact）：答案存在 `runs/detection/label_review/<round>/db/`，按「這批完成，請同步」就在本機跑 `sync_train_pilot.sh`；預設只綁定 127.0.0.1:8772，用 localhost 轉送開啟 |
| `cvat/review/propagate_labels.py backtest` | 從同一段序列已完成的幀推出建議（補框、改類別、刪除、調整框，框內畫面相似才套用）；`backtest` 在試點與這一輪已完成的幀上做留一法回測，輸出 `runs/detection/label_review/<round>/propagate_backtest.json`。`review_server.py` 用它提供自動補框、P 鍵套用相似幀與一致性提示 |
| `cvat/review/apply_prelabel.py --name <name>` | 把 `prefill_<name>.json` 寫進 CVAT（`REVIEW_ROUND=<round>`，CVAT client venv）：先備份，只換還沒有答案、CVAT 也沒被改過的幀，寫完驗證；`prefill.json` 中這些幀改為 `part: active_prelabel`（原檔留在 `prefill_base.json`），修正率與基準模型底稿分開統計。之後要跑 `fetch_train_pilot.py` 與 `sync_train_pilot_review.py build-data` |
| `cvat/review/apply_train_pilot_review.py` | 把 `final_<UTC>.json` 寫回 CVAT：先備份，只寫回標註仍與快照相同的幀（其餘列為衝突），寫完重新抓標註驗證；`--dry-run` 只報告 |
| `cvat/review/train_pilot_review.py` | 覆核頁與寫回腳本共用的純邏輯（預設判定、最終框、重疊檢查、修正分類），不依賴 cv2／cvat_sdk |
| `cvat/review/ensure_backup_watch.sh` | 背景啟動 `backup_cvat_task.py --watch`（已在跑就不動作，pidfile），上次失敗時印出警告；由專案 SessionStart hook 自動呼叫 |

### 覆核輔助（`track_eval` 環境）

這些腳本只讀 CVAT 匯出的標註，不修改 CVAT。

| 腳本 | 用途 |
|---|---|
| `cvat/review/dedup_clusters.py` | 把同一個實體物件被拆成多條破碎 track 的狀況合併成一群（同鏡頭、位置、尺寸、幾乎靜止、DINOv2 外觀高度相似），一群只需看一條代表 |
| `cvat/review/appearance_sample.py` | 無法去重合併的獨立 track，以 DINOv2 外觀分成 K 群各抽一條代表。群內其餘 track 不是同一物件，代表的判決**不能**安全套用到整群 |
| `cvat/review/reid_outlier_scan.py` | 以 DINOv2 外觀掃描某類別，找出與已確認正確的參考 track 差異很大的候選，只供排序優先序，不自動改標籤 |
| `cvat/review/static_clusters.py` | 找出同一鏡頭同一位置反覆出現的 track（目前只支援 scooter，強烈暗示靜態誤判，例如樹葉、路標）。**不適用 car**：停放的車是真實存在的 |
| `cvat/review/rank_suspicion.py` | 對 car／scooter 的大量未覆核 track 依可疑程度排序（群組框、過大框兩條規則），只決定覆核先後，不判定對錯 |
| `cvat/review/build_review_montage.py` | 為某類別尚未覆核的 track 產生覆核拼貼圖，`index.json` 對應拼貼格與 track_id |
| `cvat/review/build_audit_sample.py` | 抽出供使用者驗收的固定種子樣本（Claude 自行判決並已套用的修正，加上維持不變的外觀代表），寫成 `runs/detection/label_review/audit_sample.json` |

### 覆核網頁服務

都需要存取權杖，頁面在請求時才產生，影像不離開這台主機，部署模式沿用 `serve_picker.py`。

| 腳本 | 預設埠 | 用途 |
|---|---|---|
| `cvat/review/serve_review.py` | 8766 | 逐 track 覆核指定類別（預設 small_truck、bus）的完整追蹤標註 |
| `cvat/review/serve_audit.py` | 8767 | 驗收 Claude 自己的判決；回答寫入 `runs/detection/label_review/audit_responses.jsonl`，`/summary` 報告各樣本群的不一致率與 5% 門檻 |
| `cvat/review/serve_fp_review.py` | 8771 | 抽查 `count_detection_errors.py --dump-fp` 的誤報：真的錯，還是 GT 漏標 |
| `cvat/review/review_server.py` | 8772 | 訓練標籤覆核（本機版的 artifact 覆核頁），`REVIEW_ROUND` 或 `--round` 指定輪次；預設只綁定 127.0.0.1 |

## 追蹤評估資料集結構（`track_eval` 環境）

| 腳本 | 用途 |
|---|---|
| `document/tracking/scripts/migrate/migrate_track_dataset.py [--dry-run｜--apply｜--validate] [--source] [--destination] [--preview-dir]` | 把 `dataset/track/cctv_all8*` 整理成單一版本 `cctv_all8_v1/`（hardlink、不複製、不刪除）；預設 dry run 只印計畫，`--apply` 目的地已存在時拒絕執行 |
| `document/tracking/scripts/track_dataset/validate_track_dataset.py [--report-dir] [--compare-source-pairs] [--raw-video <raw 影片>]` | 唯讀驗證 GT 格式、frame／影像對應、seqinfo、重複影像與 split 洩漏；目的地存在時驗證新資料集，否則驗證舊目錄；`--compare-source-pairs` 逐位元比對 `img1` 與 `sources` 影像（會讀全部影像一次），`--raw-video` 以 raw 錄影檢查同時間戳記的 `_1`／`_2` 是否重疊 |

## 測試

| 層級 | 指令 | 耗時 |
|---|---|---|
| smoke 與單元 | `pytest` | 約 1 分鐘，不需要資料或權重 |
| golden 比對 | `tests/golden/run_all.sh <run>`，再 `python tests/golden/compare.py <基準> <run>` | 約 16 分鐘，需要完整資料與權重 |

測試分層與單元測試對照見 [`testing/testing.md`](project/testing.md)。
