# Re-ID：How to Use

這個任務從來源鏡頭蒐集 Re-ID 裁切，經自動排除、抽查、碎片合併產生凍結的資料集版本（`dataset/reid/<version>/`），再以 manifest 訓練 6 類共用的 Re-ID 模型（`models/reid/class_reid_weights_<run>/model.pt`），最後以外觀分離度關卡與 C000025 調參子集上的追蹤驗收決定模型能否上線。
標記與審查頁輸出在 `dataset/reports/reid/`，訓練影像只從本機快取 `~/.cache/safetrajai/reid_packs/<version>/` 讀取，驗收結果在 `runs/reid/domain/accept/`。
所有指令都在 repo 根目錄執行；寫入類腳本不帶 `--apply` 時只列印計畫（dry-run）。

---

## 目錄

1. [快速開始](#快速開始quick-start)
2. [流程總覽](#流程總覽)
3. [1. 蒐集裁切](#1-蒐集裁切)
4. [2. 污染標記](#2-污染標記)
5. [3. 自動排除](#3-自動排除)
6. [4. 抽查與不合格率](#4-抽查與不合格率)
7. [5. 套用人工排除](#5-套用人工排除)
8. [6. 碎片合併](#6-碎片合併)
9. [7. 產生資料集版本](#7-產生資料集版本)
10. [8. 打包本機快取](#8-打包本機快取)
11. [9. 訓練](#9-訓練)
12. [10. val 評估（僅供參考）](#10-val-評估僅供參考)
13. [11. 外觀分離度關卡](#11-外觀分離度關卡)
14. [12. 追蹤驗收](#12-追蹤驗收)
15. [遷移工具（已執行，僅供重現）](#遷移工具已執行僅供重現)
16. [設定參考](#設定參考configuration)
17. [疑難排解](#疑難排解troubleshooting)

---

## 快速開始（Quick start）

> **前置條件**：已有資料集版本 `v3`（`dataset/reid/v3/splits/manifest.csv`），已具備 [`hf-restore.md`](../project/hf-restore.md) 第 2 節的 tune 子集與第 3 節的 Re-ID 資料，以及 YOLO 權重。以 `/mnt/moris/miniconda3/envs/track_eval/bin/python` 執行。

以既有版本訓練新模型並完成驗收：

```bash
python document/reid/scripts/train/pack_manifest.py --dataset-version v3 --reuse-version v2   # 只在本機快取不存在時執行；HF 還原後不要執行
python document/reid/scripts/train/train_reid.py --dataset-version v3 --output models/reid/class_reid_weights_<new_run>   # 30 epoch 約 25～45 分鐘
python document/reid/scripts/train/eval_reid.py --weights models/reid/class_reid_weights_<new_run>/model.pt --dataset-version v3   # val mAP，只作參考
python document/reid/scripts/train/fusion_distance_stats.py --weights models/reid/class_reid_weights_<new_run>/model.pt --out runs/reid_stats/<new_run>.json   # 調參序列上的外觀分離度
python document/reid/scripts/train/acceptance_grid.py configs --name <new_run> --subsets tune --set car.use_reid=true --set car.model=models/reid/class_reid_weights_<new_run>/model.pt   # 產生驗收設定
python track_eval.py --config runs/reid/domain/accept/configs/<new_run>_tune.yaml > runs/reid/domain/accept/<new_run>/tune/run.log 2>&1   # 執行追蹤驗收
python document/reid/scripts/train/acceptance_grid.py summarize --baseline baseline --runs <new_run> --subset tune --out runs/reid/domain/accept/summary_tune   # 與基準逐類別比較
```

---

## 流程總覽

| 步驟 | 指令 | 輸入 | 輸出 | 下一步 |
|---|---|---|---|---|
| 1 | `track_eval.py --config config/reid/reid_crops.yaml` | `reid_sources` 來源影片、`config/roi/<camera>.yaml`、YOLO 權重 | `dataset/reid/crops/<class>/...`、`crops/_index/<序列>.csv` | 2 |
| 2 | `detect_contamination.py` | 裁切與索引 | `dataset/reports/reid/` 的 `class_consistency.csv`、`appearance_outliers.csv`、`motion_flags.csv`、`contamination_crops.csv` | 3 |
| 3 | `apply_auto_exclusions.py` | 標記檔、索引 | `auto_exclusions.csv` | 4 |
| 4 | `generate_identity_review.py --audit-only` | 索引、兩份排除清單 | 抽查頁 HTML、`audit_sample.csv` | `summarize_audit.py` |
| 4 | `summarize_audit.py` | `audit_sample.csv`、匯出的確認清單 | 各鏡頭不合格率（只列印） | 5 |
| 5 | `apply_review_exclusions.py` | 匯出的確認清單 | `exclusions.csv` | 6 |
| 6 | `extract_fragment_features.py` | 索引、兩份排除清單、`config/reid/fragment_merge.yaml` | `dataset/reports/reid/fragment_features.npz` | `build_fragment_merges.py` |
| 6 | `build_fragment_merges.py` | 端點特徵、索引、兩份排除清單 | 確認頁、`fragment_merges.csv` | 7 |
| 7 | `build_reid_split.py` | 索引、兩份排除清單、合併清單、`config/reid/reid_split.yaml` | `dataset/reid/<version>/`（`splits/manifest.csv` 等） | 8 |
| 8 | `pack_manifest.py` | `<version>/splits/manifest.csv`、裁切 | `~/.cache/safetrajai/reid_packs/<version>/` | 9 |
| 9 | `train_reid.py` | manifest、本機快取 | `model.pt`、`train_record.json` | 10 |
| 10 | `eval_reid.py` | `model.pt`、manifest、本機快取 | val mAP／Rank-1（選用 JSON） | 11 |
| 11 | `fusion_distance_stats.py` | `model.pt`、`dataset/track/cctv_all8_v1/` 的 tune split | 外觀距離分布與關卡判定 JSON | 12 |
| 12 | `acceptance_grid.py configs` → `track_eval.py` → `acceptance_grid.py summarize` | `config/tracking/botsort_reid_timm.yaml`、tune 子集 | `runs/reid/domain/accept/` 的設定、`run.log`、`<out>.csv`／`<out>.md` | 上線判定 |

---

## 1. 蒐集裁切

只跑 stage1，從 `config/datasets.yaml` 中 `role: source` 的 `reid_sources` 蒐集裁切到 `dataset/reid/crops/`；框中心點在 ROI 內、最短邊 ≥ 32px、每條軌跡每 0.5 秒最多 1 張。耗時長。

```bash
python track_eval.py --config config/reid/reid_crops.yaml   # 只跑部分鏡頭時另建設定並加 paths.cameras: [<camera>, ...]
```

> **注意**：評估鏡頭（C000025）一律拒絕，每支鏡頭都必須有 `config/roi/<camera>.yaml`，任一不通過就不會產生任何輸出。索引已存在時報錯，重跑前要先移走舊輸出。

## 2. 污染標記

以 DINOv2 特徵（每張裁切只讀一次）標記類別不一致、外觀離群、靜止身分與運動跳動，只寫標記檔。DINOv2 權重第一次使用時從 HF Hub 下載。

```bash
python document/reid/scripts/data/detect_contamination.py   # 預設輸出到 dataset/reports/reid/
python document/reid/scripts/data/detect_contamination.py --percentile 98 --min-agreement 0.6   # 調整外觀離群百分位與類別一致率
```

## 3. 自動排除

由標記整份重算 `auto_exclusions.csv`（規則 `static`、`motion_jump`、`class_group`、`appearance_outlier`），不寫入人工排除清單。

```bash
python document/reid/scripts/data/apply_auto_exclusions.py           # dry-run，列印各規則的身分數與裁切數
python document/reid/scripts/data/apply_auto_exclusions.py --apply   # 覆寫 dataset/reid/_workspace/working/auto_exclusions.csv；--dataset-version <v> 改寫入該版本 metadata/
```

## 4. 抽查與不合格率

從自動排除後剩下的身分產生抽查頁；頁面中勾選代表排除，「產生確認清單」匯出 `class,identity,image,action` 的 CSV。再以 `summarize_audit.py` 計算每支鏡頭的不合格率（超過 10% 要處理）。

```bash
python document/reid/scripts/data/generate_identity_review.py --audit-only --seed 0   # 抽查頁與 audit_sample.csv；--audit-major／--audit-minor／--audit-bus 調整抽樣數
python document/reid/scripts/data/summarize_audit.py --confirm-csv review_camera.csv review_bus.csv   # 只讀、只列印；--threshold 預設 0.1
```

> **注意**：主要鏡頭不合格率超過門檻時調整規則並以新種子重新抽查；其他鏡頭在步驟 7 以 `--exclude-cameras` 整支排除。不帶 `--audit-only` 的依標記原因分頁模式只供 pilot 與除錯。

## 5. 套用人工排除

把抽查頁匯出的確認清單合併進 `exclusions.csv`，去除重複並依鍵排序，不動任何裁切。

```bash
python document/reid/scripts/data/apply_review_exclusions.py --confirm-csv audit_C000054.csv           # dry-run
python document/reid/scripts/data/apply_review_exclusions.py --confirm-csv audit_C000054.csv --apply   # 寫入；--dataset-version／--exclusions 指定位置
```

## 6. 碎片合併

先抽碎片候選端點的 DINOv2 特徵，再以時間、外插位置與外觀一對一配對；門檻以人工確認校準（門檻以上準確率 ≥ 95%），未校準時 `--apply` 報錯。

```bash
python document/reid/scripts/data/extract_fragment_features.py                    # 寫 dataset/reports/reid/fragment_features.npz
python document/reid/scripts/data/build_fragment_merges.py                        # dry-run：各鏡頭的候選數與合併數
python document/reid/scripts/data/build_fragment_merges.py --sample 80 --seed 0   # 分層抽 80 組，產生確認頁（需要個別裁切 JPEG）
python document/reid/scripts/data/build_fragment_merges.py --calibrate dataset/reports/reid/fragment_review/fragment_confirm.csv   # 計算門檻
python document/reid/scripts/data/build_fragment_merges.py --apply                # 寫 fragment_merges.csv（預設 _workspace/working/）
```

## 7. 產生資料集版本

依序套用兩份排除清單、合併清單、最少 4 張／最多 30 張與鏡頭＋日期切分，寫出 `dataset/reid/<version>/`；不複製影像，版本目錄已存在時報錯。

```bash
python document/reid/scripts/data/build_reid_split.py --dataset-version <v> --merges dataset/reid/_workspace/working/fragment_merges.csv   # 新版本請換新名稱（v1／v2／v3 已存在）
python document/reid/scripts/data/build_reid_split.py --dataset-version <v> --exclude-cameras C000056   # 整支排除抽查不合格的鏡頭
```

## 8. 打包本機快取

依 manifest 從掛載磁碟各讀一次裁切，打包成 `crops.bin`＋`index.csv`＋`pack.json`；之後訓練、評估都只讀這份快取。

```bash
python document/reid/scripts/train/pack_manifest.py --dataset-version v2                        # v2 約 15 萬張、1.1 GB，先確認範圍
python document/reid/scripts/train/pack_manifest.py --dataset-version v3 --reuse-version v2     # 沿用 v2 快取，只補讀缺少的裁切
```

> **注意**：HF 還原後不要執行：打包檔已還原，而且個別裁切 JPEG 不在 HF，重新打包會失敗（見 [`hf-restore.md`](../project/hf-restore.md) 的 3.4）。

## 9. 訓練

以 manifest 與本機快取訓練 6 類共用模型；`--output` 必須含 `class_reid_weights`，`model.pt` 已存在時報錯。建議背景執行。

```bash
python document/reid/scripts/train/train_reid.py --dataset-version v3 --output models/reid/class_reid_weights_<new_run>   # --select-by 預設 reduced_val
python document/reid/scripts/train/train_reid.py --dataset-version v3 --output models/reid/class_reid_weights_dinov2s_v3_both \
  --downscale-prob 0.5 --distractor-fraction 0.5   # 解析度增強＋干擾物取樣（讀 --crop-root/_index/ 與 config/roi/）
python document/reid/scripts/train/train_reid.py --dataset-version v2 --output models/reid/class_reid_weights_smoke_v2 \
  --epochs 1 --max-identities 2000   # 冒煙測試
```

## 10. val 評估（僅供參考）

每個身分以固定種子取 1 張作 query、其餘作 gallery，計算整體與各類別 mAP、Rank-1。val 身分都在同一序列內，分數偏樂觀。

```bash
python document/reid/scripts/train/eval_reid.py --weights models/reid/class_reid_weights_dinov2s_v3/model.pt --dataset-version v3   # --out <json> 存結果
```

## 11. 外觀分離度關卡

在 C000025 調參序列（tune split 的 145630、150634 時段）量測正樣本與干擾物的外觀距離分布，給出 `appearance_thresh`／`appearance_veto_sim` 候選；同時給 `--reference` 與 `--noise-reference` 時輸出關卡判定（gate）。

```bash
python document/reid/scripts/train/fusion_distance_stats.py --legacy-crop --out runs/reid/domain/reference.json   # dinov2s_v3 參考值（修改前的裁切）
python document/reid/scripts/train/fusion_distance_stats.py --weights models/reid/class_reid_weights_dinov2s_v3_both/model.pt \
  --reference runs/reid/domain/reference.json \
  --noise-reference runs/reid/domain/dinov2s_v3_seed1.json runs/reid/domain/dinov2s_v3_tight.json \
  --out runs/reid/domain/dinov2s_v3_both.json   # 含關卡判定
```

## 12. 追蹤驗收

`configs` 以 `config/tracking/botsort_reid_timm.yaml` 為底套用 `--set CLASS.KEY=VALUE`，為每個子集寫一份設定；以 `track_eval.py` 執行（stage1＋stage2，耗時）後，`summarize` 逐類別與基準比較並依 spec 判定。

```bash
python document/reid/scripts/train/acceptance_grid.py configs --name baseline   # 基準組，預設子集 tune 與 holdout
python document/reid/scripts/train/acceptance_grid.py configs --name a_car_1w --subsets tune \
  --set car.use_reid=true --set car.model=models/reid/class_reid_weights_dinov2s_v3_both/model.pt \
  --set car.appearance_thresh=0.75 --set car.reid_center_gate_px=80
python track_eval.py --config runs/reid/domain/accept/configs/a_car_1w_tune.yaml > runs/reid/domain/accept/a_car_1w/tune/run.log 2>&1
python document/reid/scripts/train/acceptance_grid.py summarize --baseline baseline --runs a_car_1w --subset tune --out runs/reid/domain/accept/summary_tune   # 寫 .csv 與 .md
```

> **注意**：通過條件是在調參序列上與驗收基準比較：結果不變差，而且 IDSW 減少或 IDP 上升。holdout 子集只作最終確認，不可拿來調參。目前 `config/tracking/botsort_reid_timm.yaml` 的 6 類 ReID 都關閉。

---

## 遷移工具（已執行，僅供重現）

`migrate_to_versions.py` 把 `dataset/reid` 從依用途分類的舊版面遷移成以資料集版本為核心的版面，不複製、不搬移影像；遷移紀錄見 `dataset/reid/_workspace/migration_report.md`。

```bash
python document/reid/scripts/migrate/migrate_to_versions.py            # dry-run，列出計畫與每個 CSV 的歸屬證據
python document/reid/scripts/migrate/migrate_to_versions.py --apply    # 複製小型文字檔、產生清單檔與 dataset.yaml／README.md
python document/reid/scripts/migrate/migrate_to_versions.py --verify --report dataset/reid/_workspace/verify_report.json   # 比對遷移前後
python document/reid/scripts/migrate/migrate_to_versions.py --cleanup  # 驗證通過後以 mv 收進 _workspace/（不刪除）
```

---

## 設定參考（Configuration）

| 設定檔／參數 | 預設值 | 用途 |
|---|---|---|
| `config/reid/reid_crops.yaml` | — | 蒐集裁切的情境設定（只跑 stage1）；逐類別 `track_buffer` 也是碎片合併的保留期限幀數 |
| `config/datasets.yaml` 的 `reid_sources` | `role: source` | 可蒐集裁切的來源鏡頭 |
| `config/roi/<camera>.yaml` | — | 每支來源鏡頭必備的 ROI 檔 |
| `config/reid/reid_split.yaml` | val＝C000054 的 20250629；每身分最少 4、最多 30 張 | `build_reid_split.py` 的切分規則（`--rules`），`min_crops_per_identity` 也供標記與排除使用 |
| `config/reid/fragment_merge.yaml` | `margin_frames` 10 | 碎片合併的候選條件與外觀門檻 `threshold` |
| `config/tracking/botsort_reid_timm.yaml` | 6 類 ReID 都關閉 | `acceptance_grid.py --base` 與 `fusion_distance_stats.py --config` 的底稿 |
| `config/reid/botsort_save_reid_crops.yaml` | — | 來源是評估資料集 `cctv_all8`，裁切不得用於訓練 |
| `config/reid/botsort_save_reid_crops_video.yaml` | — | 只保留作為對照，正式訓練資料請用 `reid_crops.yaml` |
| `--dataset-root` | `dataset/reid` | Re-ID 資料集根目錄 |
| `--dataset-version`（排除／合併類腳本） | 未指定時用 `dataset/reid/_workspace/working/` | 清單檔改放 `dataset/reid/<version>/metadata/` |
| `--pack-dir` | `~/.cache/safetrajai/reid_packs/<version>/` | 本機快取位置 |
| `train_reid.py --select-by` | `reduced_val` | 以縮小版 val 或原始 val（`val`）的 mAP 選 epoch |
| `summarize_audit.py --threshold` | `0.1` | 不合格率門檻 |
| `fusion_distance_stats.py --dataset-version` | `v3` | val 分布只作對照 |
| `acceptance_grid.py --subsets` | `tune holdout` | 產生設定的子集 |
| `acceptance_grid.py --out-root` | `runs/reid/domain/accept` | 驗收設定與輸出位置 |

---

## 疑難排解（Troubleshooting）

- **訓練很慢或每個 epoch 都在讀掛載磁碟** — 訓練與評估必須讀 `<version>/splits/manifest.csv` 與本機快取 `~/.cache/safetrajai/reid_packs/<version>/`，不要每個 epoch 掃描 `crops/`；先執行 `pack_manifest.py`。
- **蒐集裁切時直接報錯、沒有任何輸出** — 評估鏡頭（C000025）會被拒絕，每支來源鏡頭都必須有 `config/roi/<camera>.yaml`；序列名稱也必須能解析出日期。
- **重跑蒐集時報索引已存在** — 索引不會覆寫，先移走舊輸出再重跑。
- **val mAP 上升但模型不能上線** — val mAP 只作參考，不能通過關卡；須通過外觀分離度關卡與調參子集上的追蹤驗收。
- **重新訓練無法重現 `dinov2s_v3`** — `--select-by` 預設是縮小版 val（`reduced_val`），重現 `dinov2s_v3` 時加 `--select-by val`。
- **`pack_manifest.py` 在 HF 還原後失敗** — 打包檔已還原，個別裁切 JPEG 不在 HF，不要重新打包。
- **對既有版本加 `--apply` 被拒絕、或 `build_reid_split.py` 報版本已存在** — 已有 `splits/manifest.csv` 的版本視為凍結，請建立新版本名稱。
- **`build_reid_split.py` 在排除清單缺少時停止** — 兩份排除清單都不存在時會停止，確定不套用排除才加 `--no-exclusions`。
- **`fusion_distance_stats.py` 以錯誤停止** — 只接受 C000025 的 145630、150634 時段，出現保留序列（例如 152639）時會停止。
- **`detect_contamination.py` 發生 segmentation fault** — 以 `python -X faulthandler -u document/reid/scripts/data/detect_contamination.py --batch-size 256` 重跑並保留呼叫堆疊。
- **伺服器沒有圖形介面，無法開啟審查頁** — 在輸出目錄執行 `python -m http.server 8765 --bind 127.0.0.1`，再以 VS Code 或 `ssh -L` 轉發連接埠；CCTV 畫面不要上傳到外部服務。

細部規則、目錄結構與資料量見 [guide.md](guide.md)。
