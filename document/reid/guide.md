# Re-ID 資料與訓練指南

本文件合併原本的兩份 Re-ID 文件：[Re-ID 資料集工具](#documentreidscriptsdata--re-id-資料集工具資料位於-datasetreid)（現行流程、目錄與資料量）與 [Re-ID 資料工具](#re-id-資料工具rebuild-reid-dataset-新流程)（最初流程的各步驟細節、指令表與執行前提）。操作步驟見 [HOW-to-USE.md](HOW-to-USE.md)。

## document/reid/scripts/data/ — Re-ID 資料集工具（資料位於 dataset/reid/）

（原 reid-data-README.md，即舊 scripts/reid_data/README.md）

Re-ID 訓練資料由 change `rebuild-reid-dataset`（2026-09-24）從 `dataset/raw/videos/` 重建，品質把關由 change `auto-reid-exclusions` 改為自動排除加抽查，遮擋碎片由 change `merge-occlusion-fragments` 離線合併。流程是：

**蒐集 → 標記 → 自動排除 → 抽查 → 排除 → 碎片合併 → manifest**

裁切只寫一次，之後的標記、排除、抽查、切分都只產生紀錄，不搬移、改名或刪除任何裁切。術語（裁切、身分、碎片、碎片合併、污染身分、誤偵測身分、殘缺裁切、標記、排除、自動排除、抽查、不合格率、資料集版本、隔離）見 `CONTEXT.md`；排除只寫紀錄、不動檔案，隔離才是 `mv` 到 `temp/`；品質把關以自動排除為主、人工只抽查。

> 舊的 `crop_dataset/`、`reid_category_dataset/`、`reid_dataset/` 是舊追蹤器產生的無效資料，已隔離到 `dataset/reid/_workspace/temp/`（見該目錄的 `DO_NOT_USE.md`），不可引用或拿來訓練。

### 目錄

```
dataset/reid/
├── crops/                                   裁切（stage1 的 save_reid_crops 寫入）
│   ├── <class>/<序列>_track<id>/<frame>.jpg
│   └── _index/<序列>.csv                    每張裁切一列的 metadata 索引
│       _index/<序列>.skipped.json           略過統計（ROI 外、最短邊 < 32px）
├── v1/ v2/ v3/                              資料集版本（Market-1501 風格、清單檔，不複製影像）
│   ├── bounding_box_train/images.csv        Train（manifest 的 split=train）
│   ├── bounding_box_test/images.csv         Gallery（val 扣除 Query）
│   ├── query/images.csv                     Query（沿用 val 評估規則，每身分 1 張，種子 0）
│   ├── crops/LOCATION.yaml                  共用裁切樹的位置說明（實體在 dataset/reid/crops/）
│   ├── metadata/                            該版本實際用到的 auto_exclusions.csv、exclusions.csv、fragment_merges.csv（僅 v3）、provenance.yaml
│   ├── splits/                              manifest.csv（crop_path,identity,class,camera,date,split）、summary.json、split_rules.yaml
│   ├── dataset.yaml、README.md              版本描述與說明
└── _workspace/                              暫存與舊版面（不屬於任何版本）
    ├── working/                             尚未凍結進版本的排除／合併清單（無 --dataset-version 時腳本的預設位置）
    ├── legacy/                              遷移前的 splits/ 與根目錄 CSV（mv 保留）
    ├── temp/                                已隔離的舊資料，不可使用（DO_NOT_USE.md）
    └── migration_report.md                  遷移報告（前後目錄比較、驗證結果）

dataset/reports/reid/                        標記（detect_contamination.py）與審查頁、audit_sample.csv（generate_identity_review.py）
├── fragment_features.npz                    碎片端點特徵（extract_fragment_features.py）
└── fragment_review/                         碎片合併候選確認頁與 merge_sample.csv（build_fragment_merges.py --sample）
```

**訓練時請讀 `<version>/splits/manifest.csv`**，再以 `crop_path`（相對於共用的 `dataset/reid/crops/`）讀取影像，不要直接掃描 `crops/`：排除清單、碎片合併、最少張數、每身分最多張數與 train／val 切分，都只在 manifest 中套用。

`document/reid/scripts/train/` 的訓練流程不直接讀 `crops/`：先以 `pack_manifest.py --dataset-version <v>` 依 manifest 從掛載磁碟**各讀一次**裁切，打包成本機快取 `~/.cache/safetrajai/reid_packs/<v>/`（`crops.bin`＋`index.csv`＋`pack.json`，張數必須與 manifest 列數一致），之後每個 epoch 只讀快取。另一個版本的 crop_path 大多相同時，以 `--reuse-version <v0>` 沿用既有快取，只補讀缺少的裁切（`v3` 沿用 `v2` 時只讀 1,243 張）。訓練與評估見 `train_reid.py`、`eval_reid.py` 的 `--help`。

### 1. 蒐集裁切

```bash
python track_eval.py --config config/reid/reid_crops.yaml
```

- 只從 `config/datasets.yaml` 中 `role: source` 的 `reid_sources` 蒐集；評估鏡頭（C000025）一律拒絕，每支鏡頭都必須有 `config/roi/<camera>.yaml`，否則在追蹤前就報錯，不會寫出任何東西。
- 規則：框中心點在 ROI 內、最短邊 ≥ 32px、每條軌跡依影片時間每 0.5 秒最多 1 張。
- 每支序列在結束時一次寫出索引；索引已存在時報錯，重跑前要先移走舊輸出。
- 工具模型與追蹤參數（dennis@640、`frame_rate: auto`、`gmc_method: sparseOptFlow`、四輪車加重 `center_dist_weight`）。
- 只跑部分鏡頭時，在另建的設定中加上 `paths.cameras: [<camera>, ...]`（只能取 `reid_sources` 登記鏡頭的子集）。

### 2. 污染標記

```bash
python document/reid/scripts/data/detect_contamination.py
```

- 每張裁切只讀一次，以 DINOv2（timm `vit_small_patch14_dinov2`，第一次使用時從 HF Hub 下載）抽特徵。
- 只標記裁切數 ≥ `config/reid/reid_split.yaml` 的 `min_crops_per_identity` 的身分（不足的身分不會進 manifest）。
- 四種標記：
  - **類別一致性**：只在人／二輪／四輪粗分組之間不一致時標記（`class_consistency.csv`）。
  - **外觀離群**：裁切到身分平均特徵的 cosine 距離超過同類別第 99 百分位（`appearance_outliers.csv`）。
  - **靜止身分**：首末兩張的中心點位移 < 0.5 倍框尺寸且持續 ≥ 5 秒，目標是號誌等誤判（`motion_flags.csv`）。
  - **運動跳動**：相鄰取樣的速度突變，目標是 ID 閃跳（`motion_flags.csv`）。
- 裁切層級的判定類別與離群結果在 `contamination_crops.csv`。
- 全量約 29 萬張時曾發生一次 segmentation fault；若再發生，以 `python -X faulthandler -u ... --batch-size 256` 重跑並保留呼叫堆疊。

### 3. 自動排除

```bash
python document/reid/scripts/data/apply_auto_exclusions.py          # dry-run，列印各規則的身分數與裁切數
python document/reid/scripts/data/apply_auto_exclusions.py --apply  # 整份覆寫 auto_exclusions.csv（預設 dataset/reid/_workspace/working/，--dataset-version <v> 寫入該版本 metadata/）
```

- 規則（只處理 ≥ `min_crops_per_identity` 張的身分；以 pilot 的人工審查校準，涵蓋 95% 的人工排除）：
  - `static`、`motion_jump`：整個身分排除（誤偵測身分、污染身分）。
  - `class_group`：身分中過半裁切被判為四輪、而身分不是四輪（或反之）時整個身分排除；人與二輪之間（例如機車騎士被判為行人）不排除。
  - `appearance_outlier`：只排除被標為離群的單張裁切（多為殘缺裁切）。
- 欄位 `class,identity,image,action,rule`；多條規則以 `+` 串接成一列。每次都從標記完整重算，不寫入人工排除清單；相同輸入產生逐位元組相同的檔案。

### 4. 抽查頁與不合格率

```bash
python document/reid/scripts/data/generate_identity_review.py --audit-only --seed 0
python document/reid/scripts/data/summarize_audit.py --confirm-csv <抽查頁匯出的確認清單...>
```

- 母體是自動排除後剩下的 ≥ 4 張身分（被整段排除的身分不進母體，縮圖不含已排除的單張）：
  - 身分數佔全部 ≥ 5% 的主要鏡頭（目前是 C000054）抽 60 個，依類別比例分層、每類至少 2 個；其他鏡頭各抽 15 個，不足則全數。
  - bus 另抽 20 個，person 全數審查；這兩者只寫入排除清單，不計算不合格率。
- 依用途與鏡頭分頁（`identity_camera_audit_<camera>_page*.html`、`identity_bus_audit_page*.html`、`identity_person_review_page*.html`），並輸出 `audit_sample.csv`。
- 頁面中的勾選代表**排除**：勾身分＝整段排除（計入不合格率），勾縮圖＝只排除那一張（不計入）。「產生確認清單」匯出 `class,identity,image,action` 的 CSV，檔名請改成頁名。
- `summarize_audit.py` 計算每支鏡頭（主要鏡頭另外計算 car、scooter）的不合格率：超過 10% 時，主要鏡頭調整規則並以新種子重新抽查（仍超過則該範圍的被標記身分全數人工審查），其他鏡頭以 `--exclude-cameras` 整支排除。
- 依標記原因分頁的舊模式（不帶 `--audit-only`）仍保留，供 pilot 與除錯使用。
- 伺服器沒有圖形介面時，在輸出目錄執行 `python -m http.server 8765 --bind 127.0.0.1`，再以 VS Code 或 `ssh -L` 轉發連接埠開啟；CCTV 畫面不要上傳到外部服務。

### 5. 套用人工排除

```bash
python document/reid/scripts/data/apply_review_exclusions.py --confirm-csv audit_C000054.csv          # dry-run
python document/reid/scripts/data/apply_review_exclusions.py --confirm-csv audit_C000054.csv --apply  # 寫入
```

- 合併進 `exclusions.csv`（預設 `dataset/reid/_workspace/working/`，可用 `--dataset-version`／`--exclusions` 指定），去除重複並依鍵排序；不動任何裁切。

### 6. 碎片合併

```bash
python document/reid/scripts/data/extract_fragment_features.py                  # 只讀候選端點裁切，寫 fragment_features.npz
python document/reid/scripts/data/build_fragment_merges.py                      # dry-run：各鏡頭的候選數與合併數
python document/reid/scripts/data/build_fragment_merges.py --sample 80 --seed 0 # 門檻校準的人工確認頁
python document/reid/scripts/data/build_fragment_merges.py --calibrate <fragment_confirm.csv>
python document/reid/scripts/data/build_fragment_merges.py --apply              # 寫 fragment_merges.csv（預設 _workspace/working/，--dataset-version <v> 寫入該版本 metadata/）
```

- 參數在 `config/reid/fragment_merge.yaml`。同一序列、同一類別內，兩段軌跡 A、B 同時符合下列條件才合併：
  - B 的第一張與 A 的最後一張的幀差 > 0，且 ≤ 保留期限幀數＋`margin_frames`（10）。
    - 保留期限幀數直接取 `config/reid/reid_crops.yaml` 的逐類別 `track_buffer`，不依追蹤器或序列幀率換算。car 為 30，加上餘裕 10，候選窗為 40 幀。
    - 設定以多數來源 10fps 換算成 30／20 幀。C000011、C000056（14fps）、C000012（15fps）、C000043（9fps）與原規則有差異，只在之後重新蒐集裁切或重建候選時套用；既有裁切、合併清單與 v3 不重建。
  - B 的起點在 A 末段每幀速度（最後兩張的幀差）外插位置的 2 倍框尺寸以內。
  - A 最後 3 張與 B 最前 3 張的 DINOv2 特徵平均 cosine ≥ `threshold`。
- 只靠時間與位置不可靠（C000054 車流密集，同車道下一台車也會落在外插位置附近），是否合併由外觀門檻決定。
- 一對一配對：相似度由高到低貪婪接受，每段最多一個前段、一個後段；串起來的軌跡沿用首張時間最早那段的身分。
- 兩份排除清單先套用：整段排除的身分不參與，單張排除的裁切不當端點。
- 門檻以人工確認校準：依相似度分三層抽 80 組（非 C000054 至少 10 組），確認頁只勾「不是同一實體」；取讓門檻以上準確率 ≥ 95% 的最低相似度。達不到時不產生資料集版本。頁面不顯示相似度與分層。
- `fragment_merges.csv` 欄位 `class,identity,merged_identity,sequence,score`，只列出被改名的原始身分；相同輸入產生逐位元組相同的檔案。不動任何裁切、索引與排除清單。

### 7. 產生資料集版本（manifest）

```bash
python document/reid/scripts/data/build_reid_split.py --dataset-version v2
python document/reid/scripts/data/build_reid_split.py --dataset-version v3 --merges dataset/reid/_workspace/working/fragment_merges.csv
python document/reid/scripts/data/build_reid_split.py --dataset-version <v> --exclude-cameras C000056  # 整支排除抽查不合格的鏡頭
```

- 依序套用：自動與人工兩份排除清單（`--auto-exclusions`、`--exclusions`，任一份列出即移除）→ 合併清單（`--merges`，預設不套用）→ 捨棄少於 4 張的身分 → 每個身分依時間均勻抽樣到最多 30 張 → 依鏡頭與日期切分（`config/reid/reid_split.yaml`：C000054 的 20250629 為 val，其他全部為 train）。
- 同一個身分只會出現在一個 split；評估鏡頭永遠不會出現；相同輸入產生逐位元組相同的 manifest；不複製影像。
- 版本目錄已存在時報錯，不覆寫。

### 目前資料量（2026-09-28）

來源：9 支鏡頭、39 支影片（C000054 31 支，C000011／012／033／048／056／256 各 1 支約 10 分鐘，C000043／085 各 1 支 60 秒剪輯）。

| 類別 | 裁切數 | 身分數 | `v1` 身分數（train／val） | `v2` 身分數（train／val） | `v3` 身分數（train／val） |
|---|---:|---:|---|---|---|
| car | 127,094 | 21,153 | 12,716（11,232／1,484） | 12,174（10,718／1,456） | 12,199（10,749／1,450） |
| scooter | 138,228 | 31,257 | 9,820（8,300／1,520） | 8,617（7,188／1,429） | 8,616（7,187／1,429） |
| truck | 11,642 | 3,339 | 859（720／139） | 797（665／132） | 795（665／130） |
| small_truck | 9,290 | 4,874 | 443（377／66） | 364（309／55） | 400（336／64） |
| bus | 1,921 | 409 | 189（143／46） | 184（140／44） | 185（141／44） |
| person | 372 | 130 | 29（23／6） | 28（23／5） | 28（23／5） |
| **合計** | **288,547** | **61,162** | **24,056（20,795／3,261）** | **22,164（19,043／3,121）** | **22,223（19,101／3,122）** |

- `v2`（156,141 張裁切）：套用自動排除 4,374 列（整段 1,847 個身分、單張 2,527 張）與人工排除 80 列；抽查 223 個身分，各鏡頭的不合格率都不超過 10%（C000054 為 1.7%），沒有鏡頭被排除。
- `v3`（156,186 張）＝ `v2` 的規則＋碎片合併（`fragment_merges.csv`：734 個原始身分併成 560 條鏈，門檻 0.911305）。有 282 個身分由合併而來，其中 187 個是 `v2` 沒有的。
  - 這份合併清單是用修改前的秒數時間條件產生的。改成幀數規則（change `retention-window-frames`）後會少 2 筆，都在非 10fps 序列；決定不重建，下次重建時才套用新規則。
  - 門檻以上的人工確認為 31/32 正確，錯誤合併率的 95% 上限約 16%；錯誤都是 car，集中在 C000033。
- change `train-reid-timm` 以 `v2`、`v3` 各訓練一個 DINOv2 ViT-S/14 模型（val mAP 0.785／0.783），兩者在 C000025 的追蹤結果相同，依平手規則採用 `v3`（`models/reid/class_reid_weights_dinov2s_v3/`）。
- `v1` 是審查前的基準版本（174,344 張裁切），仍含號誌誤判、串錯與殘缺框，只供比較。
- person 與 small_truck 的身分明顯不足，是來源影片本身的限制。
- 遮擋造成的碎片（同一實體被切成多個身分）無法只靠追蹤參數接回，改以離線碎片合併處理（見第 6 節）。

## Re-ID 資料工具（`rebuild-reid-dataset` 新流程）

（原 reid-data-tools.md）

> Re-ID 資料已由 change `rebuild-reid-dataset` 重建完成，現行流程多了自動排除與碎片合併，步驟與資料量見 [Re-ID 資料集工具](#documentreidscriptsdata--re-id-資料集工具資料位於-datasetreid)，指令索引見 README。舊的 `dataset/reid/` 內容與舊權重都已隔離，不要引用或拿來訓練。下面的前半部是最初的流程說明，保留作為各步驟的細節。

最初的流程：**蒐集 → 標記 → 審查 → 排除 → manifest**（現行流程另有自動排除與碎片合併）

```
stage1（save_reid_crops: true，只限 source 鏡頭且需要 ROI 檔）
   │  裁切 + <crop-root>/_index/*.csv（每張裁切一列）
   ▼
detect_contamination.py        DINOv2 特徵 → 類別一致性／軌跡內外觀離群值標記
   ▼
generate_identity_review.py    產生本機 HTML 審查頁 → 匯出確認清單 CSV
   ▼
apply_review_exclusions.py     合併進 exclusions.csv（_workspace/working/ 或 <version>/metadata/）（預設 dry-run）
   ▼
build_reid_split.py            產生 dataset/reid/<version>/（splits/manifest.csv、metadata/、Train／Gallery／Query 清單、dataset.yaml、README.md）
```

### 1. 裁切蒐集（stage1 的 `save_reid_crops`）

- 以 ROI 中心點過濾，最短邊 < 32px 的框略過，每條軌跡每 0.5 秒取一張。
- 索引一次寫出；索引已存在時報錯（不會覆寫）。
- 追蹤前會先檢查：評估鏡頭一律拒絕，每支鏡頭都必須有 ROI 檔，任一不通過就不會產生任何輸出。
- 序列名稱必須能解析出日期，否則報錯。

### 2. 污染偵測

```bash
python document/reid/scripts/data/detect_contamination.py
python document/reid/scripts/data/detect_contamination.py --percentile 98 --min-agreement 0.6
```

- 每張裁切只讀一次，以 DINOv2 特徵同時做類別中心點比對與軌跡內外觀離群值偵測。
- 輸出到 `--out-dir`（預設 `dataset/reports/reid/`）：`class_consistency.csv`、`appearance_outliers.csv`、`contamination_crops.csv`。
- 只寫標記檔，不搬移、改名或刪除裁切；DINOv2 權重第一次使用時會從 HF Hub 下載。
- 其他參數：`--crop-root`、`--batch-size`、`--min-outliers`、`--min-fraction`。

### 3. 人工審查頁

```bash
python document/reid/scripts/data/generate_identity_review.py
python document/reid/scripts/data/generate_identity_review.py --out-dir dataset/reports/reid/review --page-size 100
```

- 審查範圍是「任一檢查標記的身分＋bus 的全部身分」，依類別分頁；每個身分最多 12 張依時間均勻抽樣的縮圖。
- 頁面上的「產生確認清單」按鈕會匯出 CSV（`class,identity,image,action`；`image` 空白代表整個身分）。

### 4. 套用排除清單

```bash
python document/reid/scripts/data/apply_review_exclusions.py --confirm-csv review_exclusions.csv          # dry-run
python document/reid/scripts/data/apply_review_exclusions.py --confirm-csv review_exclusions.csv --apply  # 實際寫入
```

- 合併進 `exclusions.csv`（預設 `dataset/reid/_workspace/working/`，`--dataset-version <v>` 寫入該版本 `metadata/`，也可用 `--exclusions` 指定），去除重複並依鍵排序。
- 只寫排除清單，不動任何裁切；排除是在產生資料集版本時由 `build_reid_split.py` 套用。

### 5. 產生資料集版本（manifest）

```bash
python document/reid/scripts/data/build_reid_split.py --dataset-version <新版本>
python document/reid/scripts/data/build_reid_split.py --dataset-version <新版本> --exclusions dataset/reid/_workspace/working/exclusions.csv --merges dataset/reid/_workspace/working/fragment_merges.csv
```

v1／v2／v3 已存在，不可重建（版本已存在時報錯）；新版本請換新名稱。

- 輸入：`<crop-root>/_index/*.csv`、排除清單（可以不存在）、`config/reid/reid_split.yaml`（可用 `--rules` 指定）。
- 輸出到 `dataset/reid/<version>/splits/`（舊版面可用 `--splits-root` 指定），版本已存在時報錯；同時複製實際使用的排除／合併清單到 `<version>/metadata/`，並產生 `bounding_box_train/`、`bounding_box_test/`、`query/` 清單與 `dataset.yaml`、`README.md`：
  - 目錄結構與遷移紀錄見 `dataset/reid/_workspace/migration_report.md`；既有版面由 `document/reid/scripts/migrate/migrate_to_versions.py` 遷移
  - `manifest.csv`：`crop_path,identity,class,camera,date,split`
  - `summary.json`：各類別／split／鏡頭的身分數與張數
  - `split_rules.yaml`：本次使用的規則複本
- 不複製任何影像。
- 切分規則（`config/reid/reid_split.yaml`）：列在 `val` 的「鏡頭＋日期」組合為 val（目前是 C000054 的 20250629），其他來源鏡頭全部是 train；每個身分最少 4 張、最多 30 張（均勻抽樣）；評估鏡頭永遠不會出現在任何版本。

> `build_reid_split.py` 的 CLI 是 `--dataset-version`（`--version` 為舊名稱）；早期的 `--mode category|flat` 已不存在。
> 已有 `splits/manifest.csv` 的版本視為凍結：`apply_auto_exclusions.py`、`apply_review_exclusions.py`、`build_fragment_merges.py` 對它加 `--apply` 會直接拒絕，要調整請建立新版本。`build_reid_split.py` 在兩份排除清單都不存在時會停止，確定不要套用排除才加 `--no-exclusions`。

### 6. Re-ID 推論端

- `safetrajai/reid/encoders.py`：`ReID`（YOLO 當 encoder）與 `Custom_ReID`（路徑含 `class_reid_weights`，位於 `models/reid/`）兩條推論路徑，透過 BoTSORT 的逐類別 `use_reid` 啟用。
- `utils/model.py` 是 pickle 相容 shim，**不可刪除或改名**（舊格式權重靠它反序列化）。
- 不要再引入已經移除的 SOTA_ReID、FastReID、TransReID。

---

以下兩節自 README 搬入（指令表與執行前提）。

### 指令與前提：Re-ID 資料

資料流程依序是 **蒐集 → 標記 → 自動排除 → 抽查 → 人工排除 → 碎片合併 → manifest**。各步驟的細節、輸出目錄與資料量見 [Re-ID 資料集工具](#documentreidscriptsdata--re-id-資料集工具資料位於-datasetreid)。腳本都在 repo 根目錄執行；寫入類的腳本不帶 `--apply` 時只列印計畫（dry-run）。

| 步驟 | 腳本／設定 | 用途 | 前提 |
|---|---|---|---|
| 1 蒐集 | `config/reid/reid_crops.yaml`（`python track_eval.py --config config/reid/reid_crops.yaml`） | 只跑 stage1，從來源鏡頭蒐集裁切到 `dataset/reid/crops/` | 來源影片（不在 HF，見 README 的「資料與模型」）、YOLO 權重、長時間 |
| 2 標記 | `document/reid/scripts/data/detect_contamination.py` | 以 DINOv2 標記污染身分，輸出到 `dataset/reports/reid/` | 個別裁切 JPEG；第一次使用從 HF Hub 下載 DINOv2（連網）；HF 還原的資料不足以執行 |
| 3 自動排除 | `document/reid/scripts/data/apply_auto_exclusions.py [--apply]` | 由標記整份重算 `auto_exclusions.csv` | 只讀報表與 CSV |
| 4 抽查 | `document/reid/scripts/data/generate_identity_review.py --audit-only` | 產生抽查頁與 `audit_sample.csv`（勾選＝排除） | 個別裁切 JPEG；HF 還原的資料不足以執行 |
| 4 抽查 | `document/reid/scripts/data/summarize_audit.py --confirm-csv <csv...>` | 每支鏡頭的不合格率（> 10% 要處理） | 只讀 CSV |
| 5 人工排除 | `document/reid/scripts/data/apply_review_exclusions.py --confirm-csv <csv> [--apply]` | 合併進 `exclusions.csv` | 只讀 CSV |
| 6 碎片合併 | `document/reid/scripts/data/extract_fragment_features.py` | 只讀碎片候選端點裁切的 DINOv2 特徵 | 個別裁切 JPEG；HF 還原的資料不足以執行 |
| 6 碎片合併 | `document/reid/scripts/data/build_fragment_merges.py [--sample N --seed S \| --calibrate <csv> \| --apply]` | 產生碎片合併清單 `fragment_merges.csv`；`--sample` 會複製裁切到確認頁，所以需要個別裁切 JPEG | `--calibrate`／`--apply` 只讀特徵與 CSV |
| 7 manifest | `document/reid/scripts/data/build_reid_split.py --dataset-version <v> [--merges <fragment_merges.csv>]` | 兩份排除清單都套用，依 `config/reid/reid_split.yaml` 切分 train／val | 產生新版本需要 `crops/`，HF 還原的資料不足以執行（見 [`hf-restore.md`](../project/hf-restore.md) 的 3.4）；直接使用下載的 manifest 即可 |

蒐集用的其他情境設定：

| 設定檔 | 說明 |
|---|---|
| `config/reid/botsort_save_reid_crops.yaml` | BoTSORT＋`save_reid_crops`，只跑 stage1。資料來源是**評估資料集** `cctv_all8`，裁切不得用於訓練 |
| `config/reid/botsort_save_reid_crops_video.yaml` | 同上，來源改為 `reid_sources`、`frame_rate: 30`、輸出放在 `runs/`；只保留作為對照，正式訓練資料請用 `config/reid/reid_crops.yaml` |
| `config/reid/reid_split.yaml` | 資料集版本的切分規則（哪些鏡頭＋日期為 val、每身分最少／最多張數），由 `build_reid_split.py` 讀取 |

### 指令與前提：Re-ID 訓練與驗證（需要 [`hf-restore.md`](../project/hf-restore.md) 第 3 節的資料）

```bash
# val 評估既有模型（mAP／Rank-1，只作參考）
python document/reid/scripts/train/eval_reid.py \
  --weights models/reid/class_reid_weights_dinov2s_v3/model.pt --dataset-version v3

# 重新訓練（30 epoch 約 25～45 分鐘，建議背景執行）
python document/reid/scripts/train/train_reid.py --dataset-version v3 \
  --output models/reid/class_reid_weights_<new_run>

# 調參序列 GT 上的外觀距離分布（需要 `hf-restore.md` 第 2 節的 tune 子集；保留序列會被拒絕）
python document/reid/scripts/train/fusion_distance_stats.py --out runs/reid_stats/<name>.json
```

新模型要上線，須依 spec `reid-model` 的條件在調參序列上與驗收基準比較：結果不變差，而且 IDSW 減少或 IDP 上升。只有 val mAP 上升不算通過。

其餘兩支腳本：

| 腳本 | 用途 | 前提 |
|---|---|---|
| `document/reid/scripts/train/pack_manifest.py --dataset-version <v> [--reuse-version <v0>]` | 依 manifest 把裁切打包成本機快取 `~/.cache/safetrajai/reid_packs/<v>/`（只從掛載磁碟各讀一次） | **HF 還原後不要執行**：打包檔已還原，而且個別裁切 JPEG 不在 HF，重新打包會失敗（見 [`hf-restore.md`](../project/hf-restore.md) 的 3.4） |
| `document/reid/scripts/train/acceptance_grid.py {configs,summarize}` | 追蹤驗收：`configs` 以 `config/tracking/botsort_reid_timm.yaml` 為底，產生每個子集的驗收設定；`summarize` 彙總逐類別結果並依 spec 判定（輸出 CSV＋Markdown） | `hf-restore.md` 第 2 節的 tune／holdout 子集、YOLO 權重；執行驗收設定要跑 stage1＋stage2，耗時 |

```bash
# 產生驗收設定 → 以 track_eval.py 執行 → 彙總
python document/reid/scripts/train/acceptance_grid.py configs --name <run> --set CLASS.KEY=VALUE
python track_eval.py --config runs/reid/domain/accept/configs/<run>_tune.yaml > runs/reid/domain/accept/<run>/tune/run.log 2>&1
python document/reid/scripts/train/acceptance_grid.py summarize --baseline baseline --runs <run> --out <prefix>
```

holdout 子集只作最終確認，不可拿來調參。目前 `config/tracking/botsort_reid_timm.yaml` 的 6 類 ReID 都關閉。
