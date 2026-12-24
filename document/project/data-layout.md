# 資料與目錄慣例

## 1. `dataset/` 分層

```
dataset/
├── raw/videos/<camera>/<seq>.mp4      原始影片（依鏡頭歸位）→ datasets.yaml: reid_sources（role: source）
├── track/cctv_all8_v1/                評估資料集（人工 GT，唯讀；MOTChallenge 相容）→ datasets.yaml: cctv_all8_v1（role: eval）
│   ├── sequences/<seq>/{img1,gt/gt.txt,seqinfo.ini}   唯一正式的 MOT 序列來源（序列名 {camera}_{timestamp}_{duration}_{segment}）
│   ├── sources/{videos,annotations,original_seqinfo}  序列影片、YOLO 標註（含影像）、舊 seqinfo.ini（來源紀錄）
│   ├── splits/{all,tune,holdout}.txt、seqmaps/CCTV-<split>.txt   split 的唯一紀錄與 TrackEval seqmap
│   ├── metadata/、reports/                            sequence_mapping.csv（含舊名稱）、遷移與驗證報告
│   └── 舊版面 cctv_all8、cctv_all8_subsets 已隔離到 temp/（見 temp/DO_NOT_USE.md）
├── detection/                         偵測微調資料（路徑常數在 safetrajai.detection_layout；說明見 document/detection/dataset-build-rules.md）
│   ├── <version>/                     ft_e2、ft_r1、ft_r2、ft_r2_auto：每個版本自成一份 YOLO 資料集（images/ labels/ data.yaml export_record.json）
│   ├── eval/{fair_val,refine_val}/    固定評估集（人工 GT，內容不可改）
│   ├── sources/                       標註來源：cvat_backups、review、pseudo、human_labels
│   └── temp/                          隔離區（原因與還原指令見 temp/DO_NOT_USE.md）
├── reid/                              共用裁切 crops/、資料集版本 v1／v2／v3（各含 splits、metadata、清單檔）、_workspace/（舊版面與已隔離內容）
└── reports/                           稽核報表（例如 reports/reid/）
```

## 2. `config/datasets.yaml`

情境 config 用 `paths.dataset: <id>` 引用，loader 會自動補上 `root`、`run_det_eval_dir`、`run_track_eval_dir`：

| id | role | layout | cameras |
|---|---|---|---|
| `cctv_all8_v1` | `eval`（只用來評估） | `mot_v1`（`<root>/sources/videos/<seq>.mp4`、`<root>/sequences/<seq>/gt`、`<root>/splits/<split>.txt`；`paths.SPLIT` 選 `all`／`tune`／`holdout`，預設 `all`） | `C000025` |
| `reid_sources` | `source`（用來產生訓練資料） | `raw`（`<root>/<camera>/<seq>.mp4`） | `C000011`、`C000012`、`C000033`、`C000043`、`C000048`、`C000054`、`C000056`、`C000085`、`C000256`（`C000026` 與評估鏡頭同路口，影片歸位但不列入） |

- eval 與 source 的鏡頭不能重疊（smoke 測試會檢查）；**評估鏡頭 C000025 不能進任何訓練資料**。
- 情境 config 可以另外加 `paths.cameras: [...]`，只跑資料集登記鏡頭中的一部分；列出未登記的鏡頭會直接報錯。
- 想縮小範圍時，`mot_v1` 資料集用 `paths.SPLIT: tune｜holdout`；其他版面可在 `paths:` 直接寫 `SOURCE_VIDEO_DIR` 指向單一序列所在目錄。

## 3. 隔離慣例（`temp/`）

- 有疑慮、不可使用的權重或資料，用 `mv` 移到**所在目錄**下的 `temp/`，不刪除。
- **先寫紀錄再搬移**：在 `temp/DO_NOT_USE.md` 記錄原路徑、日期、原因與還原指令。
- `config/` 與 `tests/golden/configs/` 不能引用 `temp/` 內的路徑（smoke 測試會攔截）。
- 目前已隔離：`dataset/reid/_workspace/temp/`（原 `dataset/reid/` 的舊內容）、`models/reid/temp/yolo-reid/*`、`models/reid/temp/{person,scooter}`、`dataset/detection/temp/`（過時的偵測訓練版本）、`all8` 的限縮版與重複版標註。

## 4. 禁止大量 I/O

`dataset/`、`models/`、`runs/` 在掛載磁碟上，檔案數以百萬計。**不要**做全量 `sha256sum`／`md5sum`、全量 `du`、`find … -exec cat`、`rsync --checksum`。需要核對時，只比對路徑清單與檔案數（`find -type f | wc -l`）。
