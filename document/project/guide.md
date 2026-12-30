# 專案指南：安裝、資料、測試與 CI

## 安裝

（原 install.md）

只能用 conda env `track_eval`，**不要用 uv 或另外建 venv**；安裝時一律加 `--no-deps`，避免 pip 把 CUDA 版 torch 換成 PyPI 版。

```bash
conda activate track_eval
pip install -e . --no-deps
pip install pytest          # dev 依賴
```

- 依賴以 `pyproject.toml` 為準；`requirement.txt` 是舊的 pip 腳本，不是權威來源。
- 還沒安裝就執行 `python track_eval.py` 時，程式會印出上面的安裝指令並以 exit 1 結束。
- 所有指令都**從 repo 根目錄執行**（`models/`、`dataset/`、`config/` 都是相對路徑）。
- 執行時可能會出現 `Error importing BURST due to missing underlying dependency: No module named 'tabulate'`，這是 vendored TrackEval 的選用資料集模組，本專案不會用到，可以忽略。

## 資料與目錄慣例

（原 data-layout.md）

### 1. `dataset/` 分層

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
│   ├── datasets/<version>/            v1.0.0、v1.1.0、v2.1.0、v2.0.0：每個版本自成一份 YOLO 資料集（images/ labels/ data.yaml manifest.json）
│   ├── benchmarks/{fair_val,refine_val}/  固定評估集（人工 GT，內容不可改）
│   ├── sources/                       annotated/{review,human_labels}（人工標註來源；CVAT 備份在 cvat/data/backups/）、pseudo_labeled/（模型偽標籤）
│   ├── staging/                       暫存區（需要時才建立）
│   └── temp/                          隔離區（原因與還原指令見 temp/DO_NOT_USE.md）
├── reid/                              共用裁切 crops/、資料集版本 v1／v2／v3（各含 splits、metadata、清單檔）、_workspace/（舊版面與已隔離內容）
└── reports/                           稽核報表（例如 reports/reid/）
```

### 2. `config/datasets.yaml`

情境 config 用 `paths.dataset: <id>` 引用，loader 會自動補上 `root`、`run_det_eval_dir`、`run_track_eval_dir`：

| id | role | layout | cameras |
|---|---|---|---|
| `cctv_all8_v1` | `eval`（只用來評估） | `mot_v1`（`<root>/sources/videos/<seq>.mp4`、`<root>/sequences/<seq>/gt`、`<root>/splits/<split>.txt`；`paths.SPLIT` 選 `all`／`tune`／`holdout`，預設 `all`） | `C000025` |
| `reid_sources` | `source`（用來產生訓練資料） | `raw`（`<root>/<camera>/<seq>.mp4`） | `C000011`、`C000012`、`C000033`、`C000043`、`C000048`、`C000054`、`C000056`、`C000085`、`C000256`（`C000026` 與評估鏡頭同路口，影片歸位但不列入） |

- eval 與 source 的鏡頭不能重疊（smoke 測試會檢查）；**評估鏡頭 C000025 不能進任何訓練資料**。
- 情境 config 可以另外加 `paths.cameras: [...]`，只跑資料集登記鏡頭中的一部分；列出未登記的鏡頭會直接報錯。
- 想縮小範圍時，`mot_v1` 資料集用 `paths.SPLIT: tune｜holdout`；其他版面可在 `paths:` 直接寫 `SOURCE_VIDEO_DIR` 指向單一序列所在目錄。

### 3. 隔離慣例（`temp/`）

- 有疑慮、不可使用的權重或資料，用 `mv` 移到**所在目錄**下的 `temp/`，不刪除。
- **先寫紀錄再搬移**：在 `temp/DO_NOT_USE.md` 記錄原路徑、日期、原因與還原指令。
- `config/` 與 `tests/golden/configs/` 不能引用 `temp/` 內的路徑（smoke 測試會攔截）。
- 目前已隔離：`dataset/reid/_workspace/temp/`（原 `dataset/reid/` 的舊內容）、`models/reid/temp/yolo-reid/*`、`models/reid/temp/{person,scooter}`、`dataset/detection/temp/`（過時的偵測訓練版本）、`all8` 的限縮版與重複版標註。

### 4. 禁止大量 I/O

`dataset/`、`models/`、`runs/` 在掛載磁碟上，檔案數以百萬計。**不要**做全量 `sha256sum`／`md5sum`、全量 `du`、`find … -exec cat`、`rsync --checksum`。需要核對時，只比對路徑清單與檔案數（`find -type f | wc -l`）。

## 測試與回歸驗證

（原 testing.md）

| 工具 | 指令 | 用途 |
|---|---|---|
| smoke／單元測試 | `pytest` | 模組 import、全部 config 載入、類別 ID 契約、tracker AST 不變性、`sys.path` 掃描、`document/**/*.py --help`、ROI／忽略區域、Re-ID 資料流程。幾秒內跑完，任何結構調整後都要跑 |
| golden 執行 | `tests/golden/run_all.sh <run>` | 6 個情境＋grid search＋homography 驗證，平行執行約 16 分鐘，輸出到 `runs/regression/golden/<run>/` |
| golden 比對 | `python tests/golden/compare.py runs/regression/golden_archive/conflict2 <run>` | 與基準 `conflict2`（放在 `runs/regression/golden_archive/`）比對，容忍度 0，任何非零差異都代表行為改變 |

- 現行基準是 `conflict2`（2026-12-21 由 `conflict1` 改為，原因是環境重裝後的數值漂移；`conflict1` 是 2026-10-14 由 `georef1` 改為，新增 `conflict_analysis` 情境）；歷次更換基準的原因與預期差異見 `tests/golden/TOLERANCE.md`。
- 改動演算法時，要實際跑受影響的 stage 再比對輸出；比較追蹤效果時，看同一基準下的 HOTA、AssA、IDSW，再用疊圖影片檢查 ID switch 和跨類別誤配。
- 全量序列、grid search 和重跑 stage1 都很耗時，也可能覆寫既有輸出，執行前要先確認範圍。

### 測試分層與單元測試對照

測試分三層。前兩層都在 `track_eval` 環境、repo 根目錄執行 `pytest`（也可以只跑一個資料夾，例如 `pytest tests/reid`），不需要資料集、權重或 GPU；第三層才需要完整資料。

| 層級 | 指令 | 耗時 | 前提 | 何時跑 |
|---|---|---|---|---|
| smoke | `pytest tests/project/test_smoke.py` | 秒級 | 安裝即可 | 任何結構調整後 |
| 單元 | `pytest`（含 smoke 與下列單元測試） | 秒級～分鐘 | 不需要資料／權重 | 提交前 |
| golden 比對 | `tests/golden/run_all.sh <run>`，再 `python tests/golden/compare.py <基準> <run>` | 約 16 分鐘 | 完整資料（`hf-restore.md` 第 2 節）、YOLO 權重 | 改動演算法或 stage 行為後 |

**smoke**（`tests/project/test_smoke.py`）：全部模組可 import、全部 config 可載入、類別 ID 契約、tracker override 方法的 AST 不變性、`sys.path` 掃描、有 argparse 的腳本 `--help` 可執行。其中「被隔離的 Re-ID 權重仍可載入」在權重檔不存在時會被略過（`skipif`），不是失敗。另有少數參數組合不適用（例如不迭代類別的腳本、不是追蹤情境的設定）而被略過，`pytest` 結尾出現 `skipped` 屬正常。

**單元測試**依任務分資料夾，對應 `document/<task>/`：

| 資料夾 | 涵蓋範圍 |
|---|---|
| `tests/detection/` | 偵測資料匯出、train pilot 建置、評估報告、精煉輪次（`refine_round`、一致性檢查、agent 判定）、fine-tune 評估與多架構比較、CVAT 預填重疊過濾、偵測資料目錄配置 |
| `tests/tracking/` | 追蹤設定載入與驗證（`test_track_config.py`）、grid search 核心與 CLI 快照（`test_grid_search_core.py`、`test_grid_search_cli.py`）、tracker 保留期限、ROI／資料集路徑／忽略區域、MOT v1 目錄、Excel 匯出、追蹤資料集遷移與驗證、影片探測 |
| `tests/reid/` | `test_reid_*.py`：manifest、切分、污染標記、自動排除、抽查、碎片合併、編碼、融合、外觀距離統計、訓練、驗收、資料集版本 |
| `tests/conflict/` | 衝突指標（`test_conflict_metrics.py`）、stage3 序列、Homography／georef（`test_homography_*.py`、`test_geocode_cameras.py`、`test_satellite_download.py`、`test_scale_match.py`）、計數線、鳥瞰與盲區、熱區圖 |
| `tests/tools/` | 網頁選點器（`test_picker_*.py`）與 GT 疊圖 |
| `tests/cvat/` | `cvat/scripts/review/` 的覆核工具：review server、person review、train pilot review、驗收抽樣、標註傳播、CVAT 備份 |
| `tests/project/` | smoke、文件涵蓋（`test_readme_coverage.py`：`document/*/scripts/` 的每支腳本與 `config/` 的每份設定都必須出現在 `README.md` 或任一份 `HOW-to-USE.md`；新增入口卻沒寫文件時會失敗，確實不適合列入的才寫進該檔的 `EXEMPT`，要附理由）、金鑰讀取、`models/` 目錄配置、golden 序列名稱對照 |

測試檔名在整個 `tests/` 內不能重複（資料夾沒有 `__init__.py`，pytest 以檔名當模組名稱）；快照 fixture 放在使用它的任務資料夾的 `fixtures/` 底下。

**golden 比對**確認重構或調整後的輸出與基準逐位元一致：`run_all.sh` 以 6 個情境＋grid search＋homography 驗證跑一次完整流程，輸出在 `runs/regression/golden/<run>/`（先用 `--dry-run` 看會執行哪些步驟）。基準自比的容忍度為 0，任何非零差異都代表行為改變；基準名稱、更換基準的原因與預期差異見 [`tests/golden/TOLERANCE.md`](../../tests/golden/TOLERANCE.md)。全量執行耗時，也會寫入 `runs/`，執行前先確認範圍。

## 建立基本 CI 自動化（`training_eval_audit.md` 補強優先順序 #3）

（原 smoke_test_ci_setup.md）

日期：2026-11-11。

### 背景

`document/project/reports/training_eval_audit.md` 盤點發現整個 repo 沒有任何 CI 自動化，驗證全靠人工記得要跑 `pytest`／golden 比對。補強優先順序把這項排第 3——`validate_homography.py` 那類手動腳本（#4）與偵測訓練資料（#5）成本更高，而 CI 只差「新建 workflow」，不需要新資料。

本項的執行方式沿用這次補強計畫一路使用的慣例（Markdown 報告＋直接改動），不透過 openspec：repo 在 commit `68523d8`（"chore: remove openspec, legacy docs and ADRs moved to ignore/"）已刻意移除 `openspec/` 整個目錄與流程，這次經與使用者確認，維持移除後的狀態，不重新引入。

### 範圍：只自動化 smoke 測試，不含 golden 比對

CLAUDE.md 已記錄 golden 比對（`tests/golden/run_all.sh` + `compare.py`）依賴掛載磁碟上的 `dataset/`／`models/`（gitignored，一般 CI runner 不會有這些檔案），而且單次約 16 分鐘，不適合放進一般 GitHub Actions runner。這次只把 `pytest tests/project/test_smoke.py`（幾秒內跑完，涵蓋全部模組 import、全部 config 載入、類別 ID 契約、tracker override 方法的 AST 不變性等）接上 CI；golden 比對仍是 CLAUDE.md 既有規範的手動步驟，不變。

### 做法

新增 `.github/workflows/smoke-test.yml`：

- 觸發條件：push 到 `main`、所有 pull request。
- `actions/checkout@v4` 搭配 `fetch-depth: 0`——`tests/project/test_smoke.py` 的 `test_tracker_override_bodies_unchanged`／`test_frozen_methods_reject_unlisted_changes` 兩個測試用 `git show <BASE_COMMIT>:<path>` 讀取凍結基準版本的 tracker 原始碼，淺層 checkout 會讀不到該 commit。
- `actions/setup-python@v5`，Python 3.10（符合 `pyproject.toml` 的 `requires-python = ">=3.10"`），開啟 pip cache。
- `pip install -e ".[dev]"`：一般 CI runner 沒有既有的 CUDA 版 torch 需要保護，所以不像本機 conda env `track_eval` 那樣加 `--no-deps`；直接讓 pip 依 `pyproject.toml` 的 `dependencies` 正常解析（含 `torch`／`ultralytics`／`opencv-python` 等），同時裝上 `dev` extra 的 `pytest`。
- `pytest tests/project/test_smoke.py -v`。

### 驗證

- 推送前已在本機 conda env `track_eval` 重新跑過 `pytest tests/project/test_smoke.py`，確認目前程式碼本身是綠的（265 passed, 8 skipped），排除「CI 一接上就先壞在既有 bug」的可能性。
- 無法在本機模擬一個乾淨的 pip 安裝環境驗證 workflow YAML 本身（CLAUDE.md 規定本機只能用 conda env `track_eval`、不建其他 venv），所以 workflow 的實際正確性要看它第一次在 GitHub Actions 上真正跑過的結果；若失敗，依錯誤訊息調整（常見風險：`pip install -e ".[dev]"` 解析到的 torch/ultralytics 版本組合在 CPU-only runner 上 import 失敗）。

### 後續

若之後要把 golden 比對也自動化，需要先解決「資料不在 git、不易搬進一般 runner」的問題（例如改用有掛載對應磁碟的自架 runner），這個範圍比目前這次大，留給未來視需求再評估。
