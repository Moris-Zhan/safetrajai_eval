# safetrajai_eval：How to Use

離線 CCTV 交通監控評估流程：YOLO11 偵測 → class-aware BoTSORT／ByteTrack 追蹤 → TrackEval（HOTA／CLEAR／Identity）→ Excel 報表，另有 stage3 的衝突事件分析（TTC／PET＋Homography）。
本資料夾依任務分類，每個任務資料夾同時放該任務的指令（`scripts/`）、使用說明（`HOW-to-USE.md`）、規則與背景（`guide.md`）和有日期的紀錄（`reports/`）。
所有指令都從 repo 根目錄執行；術語見 [`CONTEXT.md`](../CONTEXT.md)。

---

## 目錄

1. [快速開始（Quick start）](#快速開始quick-start)
2. [任務地圖](#任務地圖)
3. [常見情境速查](#常見情境速查)
4. [情境設定檔一覽](#情境設定檔一覽)
5. [專案文件](#專案文件)
6. [已知限制](#已知限制)

---

## 快速開始（Quick start）

> **前置條件**：只能使用 conda env `track_eval`；安裝一律加 `--no-deps`。資料與模型的還原方式見 [`project/hf-restore.md`](project/hf-restore.md)。

```bash
conda activate track_eval
pip install -e . --no-deps                                   # editable install of safetrajai
pip install pytest                                           # dev dependency
pytest                                                       # smoke tests (seconds)
python track_eval.py --config config/tracking/bytetrack.yaml # baseline: stage1 tracking -> stage2 TrackEval
```

## 任務地圖

| 任務 | 做什麼 | 使用說明 | 規則與背景 | 紀錄 |
|---|---|---|---|---|
| `detection/` | 偵測資料取樣、覆核、訓練匯出、微調、標籤精煉、多架構比較 | [HOW-to-USE](detection/HOW-to-USE.md) | [guide](detection/guide.md)、[dataset-build-rules](detection/dataset-build-rules.md) | [reports/](detection/reports/) |
| `tracking/` | 主流程 `track_eval.py`、stage2 評估、追蹤參數 grid search、追蹤評估資料集 | [HOW-to-USE](tracking/HOW-to-USE.md) | [guide](tracking/guide.md)、[baseline-scores](tracking/baseline-scores.md) | [reports/](tracking/reports/) |
| `reid/` | Re-ID 裁切蒐集、資料品質把關、manifest、訓練與驗收 | [HOW-to-USE](reid/HOW-to-USE.md) | [guide](reid/guide.md) | — |
| `conflict/` | stage3 衝突事件、Homography 鏡頭設定、計數線、鳥瞰影片、盲區、ROI | [HOW-to-USE](conflict/HOW-to-USE.md) | [guide](conflict/guide.md) | [reports/](conflict/reports/) |
| `tools/` | 網頁選點器、GT／追蹤疊圖影片 | [HOW-to-USE](tools/HOW-to-USE.md) | [guide](tools/guide.md) | — |
| `project/` | 安裝、資料目錄慣例、測試與 CI、config 參考、上傳與推送流程 | — | [guide](project/guide.md)、[config-reference](project/config-reference.md)、[workflow](project/workflow.md) | [reports/](project/reports/) |

CVAT 標註工具（`cvat/scripts/review/`、`cvat/serverless/`）不在本資料夾，使用說明見 [`cvat/HOW-to-USE.md`](../cvat/HOW-to-USE.md)。

## 常見情境速查

| 我想要… | 做法 |
|---|---|
| 跑基準評估 | `python track_eval.py --config config/tracking/bytetrack.yaml` |
| 只重算 stage2 | `python document/tracking/scripts/pipeline/run_evaluation.py --config <config>` |
| 只跑某支鏡頭 | 另建 config，加上 `paths.cameras: [<camera>]`（必須是資料集登記鏡頭的子集） |
| 開 detection 評估 | `eval_flags.run_det_eval: true`（使用人工 GT，全畫面、不套 ROI） |
| 跑衝突事件 | `python track_eval.py --config config/collision/collision_detect.yaml` |
| 新鏡頭畫 ROI | `python document/tools/scripts/picker/make_roi_picker.py --camera <id>` → 本機瀏覽器點選 → 存成 `config/roi/<id>.yaml`（完整步驟見 [conflict/guide.md](conflict/guide.md)） |
| 調某類別的追蹤參數 | `grid_search_*.py --target-class <cls> --dry-run` → `--max-videos 1` → 正式跑（見 [tracking/HOW-to-USE.md](tracking/HOW-to-USE.md)） |
| 隔離一份有問題的權重 | 先寫 `temp/DO_NOT_USE.md`，再 `mv` 到同目錄的 `temp/` |
| 確認沒有改壞 | `pytest`；行為可能有變時再跑 golden 並與 `conflict2` 比對 |

## 情境設定檔一覽

| 設定檔 | 用途 | 說明 |
|---|---|---|
| `config/datasets.yaml` | dataset id 對照表（`root`、`role`、`layout`、`cameras`） | [config-reference](project/config-reference.md) |
| `config/tracking/bytetrack.yaml` | 預設情境：ByteTrack | [tracking](tracking/HOW-to-USE.md) |
| `config/tracking/botsort_noreid.yaml` | BoTSORT，ReID 關閉 | [tracking](tracking/HOW-to-USE.md) |
| `config/tracking/botsort_reid.yaml` | BoTSORT，ReID 開啟 | [tracking](tracking/HOW-to-USE.md) |
| `config/tracking/botsort_reid_timm.yaml` | 本地 Re-ID 模型的驗收情境（目前 6 類 ReID 關閉） | [reid](reid/HOW-to-USE.md) |
| `config/grid_search/grid_search_bytetrack.yaml` | ByteTrack grid search 的起始設定 | [tracking](tracking/HOW-to-USE.md) |
| `config/grid_search/grid_search_botsort.yaml` | BoTSORT grid search 的起始設定 | [tracking](tracking/HOW-to-USE.md) |
| `config/reid/reid_crops.yaml` | 只跑 stage1，從來源鏡頭蒐集 Re-ID 裁切 | [reid](reid/HOW-to-USE.md) |
| `config/reid/botsort_save_reid_crops.yaml`、`config/reid/botsort_save_reid_crops_video.yaml` | 舊的裁切蒐集情境 | [config-reference](project/config-reference.md) |
| `config/reid/reid_split.yaml` | manifest 依鏡頭與日期切分的規則 | [reid](reid/HOW-to-USE.md) |
| `config/reid/fragment_merge.yaml` | 遮擋碎片合併的外觀門檻 | [reid](reid/HOW-to-USE.md) |
| `config/collision/collision_detect.yaml` | stage1＋stage3（TTC／PET） | [conflict](conflict/HOW-to-USE.md) |
| `config/collision/conflict_analysis.yaml` | stage1＋stage3＋衝突指標（只限有 m/px 的鏡頭） | [conflict](conflict/HOW-to-USE.md) |

## 專案文件

- [專案指南](project/guide.md)：安裝、資料與目錄慣例、測試與回歸驗證、CI。
- [Config 參考](project/config-reference.md)：config 總覽、追蹤情境與 `class_tracking`、Re-ID 設定、stage3 設定、以鏡頭為鍵的設定。
- [從 Hugging Face 還原資料與模型](project/hf-restore.md)。
- [推送與上傳流程](project/workflow.md)：GitHub 推送、Hugging Face 上傳、Roboflow。
- [訓練／評估流程盤點與補強計畫](project/reports/)。

## 已知限制

- `botsort_reid.yaml` 的 small_truck／scooter Re-ID 權重是暫代方案，要等 `rebuild-reid-dataset` 產出新模型後替換（此條尚未重新查證）。
- detection 評估目前不套用 ROI（全畫面）。
- `track_buffer` 在 BoTSORT 與 ByteTrack 都是正整數保留期限幀數，不依幀率換算；舊的秒數／30fps 換算已取代。
- Homography 以鏡頭為鍵（`config/homography/<camera>.yaml`）；舊的 `config/homography_points/<seq>.yaml` 不再讀取，存在時報錯。

細部規則見各任務的 `guide.md`，歷史紀錄見各任務的 `reports/`。
