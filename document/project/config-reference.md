# 設定參考（Configuration Reference）

## Config 總覽

（原 overview.md）

> 對象：要跑情境、改參數或新增實驗檔的人。各資料夾的細節見本檔其他章節；輸出目錄與各階段的行為見 [主流程](../tracking/guide.md#主流程track_evalpy) 與 [各階段說明](../tracking/guide.md#各階段說明)。

### 1. 目錄對照

| 位置 | 內容 | 教學 |
|---|---|---|
| `config/tracking/` | 追蹤＋評估情境：`bytetrack.yaml`、`botsort_noreid.yaml`、`botsort_reid.yaml`、`botsort_reid_timm.yaml` | [tracking-scenarios.md](#追蹤情境與-class_tracking) |
| `config/grid_search/` | grid search 的起始設定：`grid_search_bytetrack.yaml`、`grid_search_botsort.yaml` | [tracking-scenarios.md](#追蹤情境與-class_tracking)、[Grid Search](../tracking/guide.md#追蹤參數-grid-search) |
| `config/reid/` | Re-ID 資料蒐集情境（`reid_crops.yaml`、`botsort_save_reid_crops.yaml`、`botsort_save_reid_crops_video.yaml`）與工具設定（`reid_split.yaml`、`fragment_merge.yaml`） | [reid-configs.md](#re-id-設定configreid) |
| `config/collision/` | stage3 情境：`collision_detect.yaml`、`conflict_analysis.yaml` | [collision-configs.md](#stage3-設定configcollision) |
| `config/datasets.yaml` | dataset id 登記表 | [per-camera-configs.md](#以鏡頭為鍵的設定) |
| `config/roi/`、`config/homography/`、`config/homography_checkpoints/` | 以鏡頭為鍵的設定，檔名是鏡頭編號 | [per-camera-configs.md](#以鏡頭為鍵的設定) |

### 2. 三種 config

- **情境檔**（`tracking/`、`collision/`，以及 `reid/` 裡的 `reid_crops.yaml` 與 `botsort_save_reid_crops*.yaml`）：交給 `track_eval.py --config <檔>`，每個檔都完整、自包含，同一套區塊（見第 3 節）。
- **工具設定**（`reid/reid_split.yaml`、`reid/fragment_merge.yaml`）：不是情境檔，由 `document/reid/scripts/data/` 的腳本以 `--rules`、`--config` 讀取。
- **以鏡頭為鍵的設定**（`roi/`、`homography/`、`homography_checkpoints/`）：檔名就是鏡頭編號，也就是序列名稱第一個空白前的字串（例如 `C000054`）。

### 3. 情境檔的區塊

下表的區塊名稱是穩定介面，不能改名；其中 `save params` 的名稱含一個空白，照原樣書寫。沒有寫的鍵會使用載入器的預設值。

| 區塊 | 鍵 | 說明 |
|---|---|---|
| `paths` | `dataset`、`SOURCE_VIDEO_DIR`、`cameras`、`OUTPUT_ROOT`、`TRACKEVAL_OUT_DIR`、`COLLISION_OUT_DIR`、`run_det_eval_dir`、`run_track_eval_dir` | 見第 4 節 |
| `models` | `det_model_path`、`reid_model_path` | 偵測模型路徑；`reid_model_path` 預設 `./Yolo/yolo11x-reid.pt`，現行情境檔多數不寫 |
| `trackeval` | `benchmark_name`、`split_name`、`tracker_name` | TrackEval 的資料集命名，預設 `CCTV`、`val`、`YOLO11x` |
| `stages` | `run_stage1`、`run_stage2`、`run_stage3` | 要跑哪幾個階段；預設 stage1、stage2 開，**stage3 關** |
| `eval_flags` | `run_det_eval`、`run_track_eval` | 只控制 stage2 內的子工作（detection 評估、追蹤評估），與 `stages` 的語意不同，不要混用；預設 `false`、`true` |
| `classes_to_run` | `person: 0` … `truck: 5` | 類別名稱對 YOLO class id（0-based） |
| `logging` | `verbose`、`debug` | `verbose: false` 關掉 GT 處理過程的詳細 log；`debug: true` 開啟 TrackEval tracker 檔案逐項檢查 log |
| `tracking_params` | `tracker`、`conf`、`iou`、`imgsz`、`frame_rate`、`gmc_method` | `tracker` 是 `bytetrack` 或 `botsort`；`frame_rate` 可寫數字，或寫 `auto` 讀影片實際幀率（四捨五入）；`gmc_method` 只在 BoTSORT 有作用 |
| `save params` | `show`、`save`、`save_txt`、`show_unmatched`、`show_removed`、`save_reid_crops`、`reid_crop_dir` | 影片與標籤的儲存控制；`save_reid_crops: true` 才會蒐集 Re-ID 裁切 |
| `class_tracking` | `class_names`、`class_tracking_params`、`default_tracking_params`、`class_conf_thresh`、`default_conf_thresh` | 逐類別追蹤參數，見 [tracking-scenarios.md](#追蹤情境與-class_tracking) |
| `collision` | `homography_camera_dir`、`max_ttc_frames`、… | stage3 的 TTC／PET 參數，見 [collision-configs.md](#stage3-設定configcollision) |
| `conflict_analysis` | `enabled`、… | stage3 的衝突指標分析，沒有這個區塊視為關閉，見 [collision-configs.md](#stage3-設定configcollision) |

### 4. `paths` 怎麼解析

- `dataset: <id>` 會去 `config/datasets.yaml` 查表，取得 `root`（資料集根目錄）、`run_det_eval_dir`、`run_track_eval_dir` 當起始值；`paths` 裡明確寫的 `SOURCE_VIDEO_DIR`、`run_det_eval_dir`、`run_track_eval_dir` 會逐欄位覆寫。id 不在登記表時報錯，並列出可用的 id。
- `cameras: [<camera>, ...]` 只能是該資料集登記鏡頭的**子集**，寫了登記以外的鏡頭會報錯；用它可以只跑某幾支鏡頭。
- 輸出位置由 `OUTPUT_ROOT` 決定：TrackEval 的輸出在 `OUTPUT_ROOT/<TRACKEVAL_OUT_DIR>/`，stage3 的輸出在 `OUTPUT_ROOT/<COLLISION_OUT_DIR>/`（預設 `trackeval_output`、`collision_output`）。

### 5. 載入順序

`class_tracking:` 由 `load_track_config()` 讀進模組層級的參數表，**必須在建立 tracker 與 Detector 之前呼叫**。順序錯了不會報錯，只會悄悄使用預設載入的 `config/tracking/bytetrack.yaml`（或先前載入的設定），而不是你指定的情境。

- 用 `track_eval.py` 或 `document/tracking/scripts/pipeline/run_pipeline.py` 時，順序由程式處理，不需要操心。
- `--track-config` 不指定時，會直接讀 `--config` 檔本身的 `class_tracking:`。
- BoTSORT 在建立時就固定類別集合，之後再載入設定不會更新已建立的 tracker；要換設定必須重新建立。只有在你自己寫程式呼叫這些函式時才會遇到。

### 6. 會報錯的寫法

這些寫法已不再支援，載入時直接報錯，不會悄悄忽略：

| 寫法 | 改用 |
|---|---|
| 情境檔頂層的 `det_corner` | `config/roi/<camera>.yaml`（見 [per-camera-configs.md](#以鏡頭為鍵的設定)） |
| `collision.homography_points_dir` | `collision.homography_camera_dir` |
| `config/homography_points/<seq>.yaml`（舊的以序列為鍵的對應點） | `config/homography/<camera>.yaml` |
| `reid_center_gate_px_per_s` | `reid_center_gate_px_per_frame` |
| `track_buffer` 為浮點數、布林值或小於 1 | 正整數幀數 |

### 7. 常見任務

| 我想要… | 做法 |
|---|---|
| 跑基準評估 | `python track_eval.py --config config/tracking/bytetrack.yaml` |
| 做新實驗 | 複製一份基準檔到同資料夾並改名，只改要試的鍵；**不要覆寫基準情境**。新增的 yaml 還要在 `README.md` 或 `document/HOW-to-USE.md` 提到檔名，否則 `tests/project/test_readme_coverage.py` 會失敗 |
| 只重算 stage2 | `python document/tracking/scripts/pipeline/run_evaluation.py --config <config>`，或在 config 設 `stages.run_stage1: false` |
| 只跑某幾支鏡頭 | `paths.cameras: [<camera>, ...]` |
| 縮小評估範圍 | 調整 `eval_flags.run_det_eval`、`eval_flags.run_track_eval`；或讓 `paths.SOURCE_VIDEO_DIR` 指向只放該序列的資料夾 |
| 確認一份 config 能載入 | `python -c "from safetrajai.evaluation.config_loader import load_config; load_config('<config>')"` |
| 確認 `class_tracking` 合法 | `python -c "from safetrajai.tracking.config import load_track_config; print(load_track_config('<config>'))"` |

## 追蹤情境與 `class_tracking`

（原 tracking-scenarios.md）

> 涵蓋 `config/tracking/` 與 `config/grid_search/`。區塊的共通說明見 [overview.md](#config-總覽)。

### 1. 我該用哪一個檔

| 我想要… | 用這個檔 | tracker | Re-ID |
|---|---|---|---|
| 基準：ByteTrack 完整流程（stage1＋stage2） | `config/tracking/bytetrack.yaml` | ByteTrack | 無 |
| BoTSORT，Re-ID 關閉 | `config/tracking/botsort_noreid.yaml` | BoTSORT | 6 類都關 |
| BoTSORT，Re-ID 全開 | `config/tracking/botsort_reid.yaml` | BoTSORT | 6 類都開 |
| BoTSORT＋本地訓練的 Re-ID 模型 | `config/tracking/botsort_reid_timm.yaml` | BoTSORT | 目前 6 類都關，等同驗收基準 |
| 跑 ByteTrack 的 grid search | `config/grid_search/grid_search_bytetrack.yaml` | ByteTrack | 無 |
| 跑 BoTSORT 的 grid search | `config/grid_search/grid_search_botsort.yaml` | BoTSORT | 6 類都關 |

執行方式都是 `python track_eval.py --config <檔>`；grid search 檔由 `document/tracking/scripts/grid_search/` 的腳本以 `--config` 讀取（預設值：`grid_search_bytetrack.py` 與 `grid_search_botsort.py` 各自讀對應的 `grid_search_*.yaml`，`grid_search_botsort_reid.py` 讀 `config/tracking/botsort_reid.yaml`）。

### 2. 與 `bytetrack.yaml` 的差異

下列情境檔和 `bytetrack.yaml` 大部分內容相同，所以只列出差異；表中沒有提到的鍵，值都與 `bytetrack.yaml` 相同（以 `yaml.safe_load` 的結果比對）。BoTSORT 的檔案另外多出 BoTSORT 專屬的鍵：每個類別的 `model`、`appearance_thresh`、`proximity_thresh`、`use_reid`，以及 `default_tracking_params` 裡的 `model`；`botsort_reid.yaml` 的 `default_tracking_params.use_reid` 也是 `true`。

| 檔案 | `tracking_params` | 其他區塊 | `class_tracking` |
|---|---|---|---|
| `botsort_noreid.yaml` | `tracker: botsort` | — | 新增 BoTSORT 專屬鍵（見第 3 節）；`use_reid` 全為 `false`；`track_buffer` 60／90／60／90／90／90 |
| `botsort_reid.yaml` | `tracker: botsort` | — | 同上，但 `use_reid` 全為 `true`；`track_buffer` 全為 120。它對應 `grid_search_botsort_reid.py` 的 `PARAM_GRIDS` 固定值 |
| `botsort_reid_timm.yaml` | `tracker: botsort`、`frame_rate: auto`、`gmc_method: sparseOptFlow` | `save params.save: false` | `use_reid` 全為 `false`；`track_buffer` 10／15／10／15／15／15；四輪車的 `center_dist_weight` 加重（car 0.6，small_truck、bus、truck 0.4） |
| `grid_search_bytetrack.yaml` | 同基準 | `save params.save: false` | 與基準相同 |
| `grid_search_botsort.yaml` | `tracker: botsort` | `save params.save: false` | 與 `botsort_noreid.yaml` 相同 |

`track_buffer` 的順序是 `person`、`car`、`scooter`、`small_truck`、`bus`、`truck`；基準的 6 類都是 120。

### 3. `class_tracking:` 的結構

```yaml
class_tracking:
  class_names:            # 類別 id → 名稱（契約：person=0 … truck=5）
  class_tracking_params:  # 逐類別參數表
    car: { track_buffer: 120, match_thresh: 0.7, ... }
  default_tracking_params:  # 沒有該類別設定時的預設參數
  class_conf_thresh:      # 逐類別偵測信心門檻
  default_conf_thresh: 0.15   # 沒寫時為 0.15
```

載入時會檢查：`class_names`、`class_tracking_params`、`class_conf_thresh` 不可為空，`default_tracking_params` 必須是 mapping，每個類別的 `class_tracking_params` 必須是 mapping。偵測後會**依類別分組**才做三階段匈牙利匹配，所以不同類別不會共用同一個匹配矩陣。

#### 逐類別參數

| 鍵 | 適用 | 說明 |
|---|---|---|
| `track_buffer` | 兩種 tracker | 保留期限，**正整數幀數**，不依幀率換算。每個類別都必須有有效值（沒有類別設定時取預設參數），浮點數與布林值會報錯 |
| `match_thresh`、`second_match_thresh`、`unconfirmed_match_thresh`、`new_track_thresh` | 兩種 tracker | 三階段匹配與新軌跡的門檻，每個類別各自一組 |
| `center_dist_weight`、`norm_factor` | 兩種 tracker | 中心點距離融合：`center_dist_weight > 0` 才啟用，正規化後的中心點歐式距離會與 IoU 距離線性加權 |
| `fuse_score` | 兩種 tracker | `true` 時把偵測信心分數融合進距離矩陣 |
| `use_reid` | BoTSORT | 該類別是否使用 Re-ID，預設關閉 |
| `model`、`appearance_thresh`、`proximity_thresh` | BoTSORT | Re-ID 模型路徑與外觀、IoU 接近度門檻。`appearance_thresh` 是**相似度方向**：容許的外觀距離上限為 `1 − 值`，值越大越嚴 |

`tracking_params.gmc_method` 只在 BoTSORT 有作用；ByteTrack 的檔案雖然也寫了這個鍵，但沒有效果。

#### 選用的 Re-ID 融合參數

未設定時距離矩陣逐位元不變。設定了會檢查型別與範圍，不合法就報錯：

| 鍵 | 範圍 | 說明 |
|---|---|---|
| `reid_center_gate_px` | `> 0` | 只對遺失中的軌跡，以中心距離閘門擴大外觀的作用範圍 |
| `reid_center_gate_px_per_frame` | `>= 0` | 閘門放寬量：每幀像素 × 遺失幀數 |
| `appearance_veto_sim` | 0 到 1 | 外觀否決，同樣是相似度方向 |

實測上，閘門讓 car、scooter 的 IDSW 明顯增加，否決沒有效果，所以目前沒有任何情境啟用它們；這些鍵只在做 Re-ID 實驗時才用。

#### 什麼時候可以啟用 Re-ID

啟用條件：在調參序列上與驗收基準比較，**不變差，而且 IDSW 減少或 IDP 上升**；只有 AssA 或 TP 上升、沒有 GT 的類別不啟用；沒有類別符合時全部關閉。目前 `botsort_reid_timm.yaml` 的 6 類都關閉。啟用 Re-ID 會讓每幀追蹤時間增加數倍。

### 4. Grid search 的起始設定

`grid_search_*.yaml` 的 `class_tracking` 只是「起始值」：每次試驗都會用腳本裡的 `PARAM_GRIDS` 動態覆寫對應欄位，內容與 `bytetrack.yaml`、`botsort_noreid.yaml` 相同，差別只在把 `save` 關掉。腳本的參數與使用流程見 [Grid Search](../tracking/guide.md#追蹤參數-grid-search)。

### 5. 做自己的實驗

1. 複製最接近的基準檔到同資料夾並改名，例如 `config/tracking/my_experiment.yaml`。
2. 只改要試的鍵；改 `class_tracking_params` 時，每個類別都要有合法的 `track_buffer`。
3. 在 `README.md` 或 `document/HOW-to-USE.md` 提到新檔名（`tests/project/test_readme_coverage.py` 會檢查）。
4. 驗證載入：

   ```bash
   python -c "from safetrajai.tracking.config import load_track_config; print(load_track_config('config/tracking/my_experiment.yaml'))"
   ```

5. 先用單一序列試跑，確認 `HOTA`、`AssA`、`IDSW` 與基準的差異，再決定要不要擴大範圍。

## Re-ID 設定（`config/reid/`）

（原 reid-configs.md）

> 這個資料夾有兩種檔案：**情境檔**（交給 `track_eval.py` 蒐集裁切）與**工具設定**（由 `document/reid/scripts/data/` 的腳本讀取）。整個資料流程（蒐集 → 標記 → 排除 → 抽查 → 碎片合併 → manifest）見 [Re-ID 資料工具](../reid/guide.md#re-id-資料工具rebuild-reid-dataset-新流程)。

### 1. 檔案與用途

| 檔案 | 類型 | 用途 | 誰讀它 |
|---|---|---|---|
| `reid_crops.yaml` | 情境檔 | **正式**的 Re-ID 訓練資料蒐集：在來源資料集 `reid_sources` 上追蹤，只跑 stage1 | `track_eval.py --config` |
| `botsort_save_reid_crops_video.yaml` | 情境檔 | 同樣用 `reid_sources`，但 `frame_rate: 30`，裁切輸出放 `runs/reid/crops_video/crops`，不寫進 `dataset/reid/`；保留作對照 | `track_eval.py --config` |
| `botsort_save_reid_crops.yaml` | 情境檔 | 情境 3 的原始版本，資料集是評估用的 `cctv_all8` | `track_eval.py --config` |
| `reid_split.yaml` | 工具設定 | Re-ID 資料集版本的切分規則 | `build_reid_split.py`、`apply_auto_exclusions.py`、`detect_contamination.py`、`generate_identity_review.py`、`summarize_audit.py`（參數 `--rules`） |
| `fragment_merge.yaml` | 工具設定 | 遮擋碎片合併的候選條件與外觀門檻 | `extract_fragment_features.py`、`build_fragment_merges.py`（參數 `--config`） |

> ⚠️ `botsort_save_reid_crops.yaml` 的資料集是 `cctv_all8`，其鏡頭 `C000025` 是評估鏡頭。開啟 `save_reid_crops` 時，蒐集前的檢查會直接拒絕（`評估鏡頭不得用來蒐集 Re-ID 裁切`）。要蒐集裁切請用 `reid_crops.yaml`，或把 `paths.dataset` 改成 `reid_sources`。

### 2. 蒐集裁切：`reid_crops.yaml`

```bash
python track_eval.py --config config/reid/reid_crops.yaml
```

與 `bytetrack.yaml` 相比的主要差異：

| 鍵 | 值 | 原因 |
|---|---|---|
| `paths.dataset` | `reid_sources` | 只從 `role: source` 的鏡頭蒐集 |
| `stages.run_stage2` | `false` | 只跑 stage1 |
| `save params.save_reid_crops` | `true` | 開啟裁切蒐集；`save`、`save_txt` 關閉以減少磁碟用量 |
| `tracking_params` | `tracker: botsort`、`frame_rate: auto`、`gmc_method: sparseOptFlow` | `auto` 依影片實際幀率；`sparseOptFlow` 比 `ecc` 快（`ecc` 是 CPU 瓶頸） |
| 四輪車的 `center_dist_weight` | car 0.6，small_truck、truck、bus 0.4 | 四輪車加重中心距離 |

蒐集規則固定在程式裡，不能從 config 調整：框中心點要在 ROI 內、最短邊至少 32 px、每條軌跡每 0.5 秒最多取一張。輸出在 `dataset/reid/crops/{class}/{seq}_track{id}/{frame:06d}.jpg`，另有每支序列一份索引 `dataset/reid/crops/_index/<seq>.csv`。**索引已存在時會報錯**，重跑前要先把舊輸出移走。

蒐集前會檢查：

- 評估鏡頭一律拒絕，不能進任何訓練資料。
- 每支要處理的鏡頭都必須有 `config/roi/<camera>.yaml`，缺少時在追蹤前就報錯，不會退回整張影像（見 [per-camera-configs.md](#以鏡頭為鍵的設定)）。

想縮小範圍時，在 `paths` 加 `cameras: [<camera>, ...]`，只能取 `reid_sources` 登記鏡頭的子集。

### 3. 切分規則：`reid_split.yaml`

```yaml
val:
  - camera: C000054
    dates: ["20250629"]
min_crops_per_identity: 4
max_crops_per_identity: 30
```

- 列在 `val` 的「鏡頭＋日期」組合會進 val，其餘來源鏡頭全部進 train；評估鏡頭永遠不會出現在任何資料集版本。
- `min_crops_per_identity`：裁切數少於此值的身分不會進 manifest，也不會被標記。
- `max_crops_per_identity`：每個身分依時間均勻抽樣到最多這個張數。
- 訓練一律讀 `dataset/reid/<version>/splits/manifest.csv`，不要直接掃 `crops/`。產生版本：

  ```bash
  python document/reid/scripts/data/build_reid_split.py --dataset-version <v>
  ```

### 4. 碎片合併：`fragment_merge.yaml`

| 鍵 | 說明 |
|---|---|
| `track_config` | 取得逐類別 `track_buffer` 的 config 路徑，**相對於專案根目錄**，目前是 `config/reid/reid_crops.yaml`。搬動或改名這個檔時要同步修改 |
| `margin_frames` | 候選窗的餘裕幀數。候選窗 = `track_buffer + margin_frames`（幀，不依幀率換算） |
| `position_factor` | B 的起點距 A 末段外插位置的上限，單位是框尺寸（面積平方根，取兩者較大）的倍數 |
| `endpoint_crops` | 比外觀時，A 最後與 B 最前各取幾張裁切的特徵平均 |
| `threshold` | DINOv2 特徵平均的 cosine 相似度門檻，已用人工確認的樣本校準 |
| `sample` | 校準門檻時的人工確認抽樣設定（分層分位數、各層數量、主要鏡頭、目標準確率） |

同一序列、同一類別內，時間、位置與外觀三個條件同時符合才會合併；只靠時間與位置不可靠（車流密集的鏡頭會誤配）。流程：

```bash
python document/reid/scripts/data/extract_fragment_features.py
python document/reid/scripts/data/build_fragment_merges.py --sample 80 --seed 0   # 抽樣給人工確認
python document/reid/scripts/data/build_fragment_merges.py --calibrate <csv>      # 以確認結果校準門檻
python document/reid/scripts/data/build_fragment_merges.py --apply                # 寫出合併清單
```

合併清單只寫 `fragment_merges.csv`（`build_fragment_merges.py --dataset-version <v>` 寫到該版本的 `metadata/`，未指定時在 `dataset/reid/_workspace/working/`），不動裁切；產生資料集版本時用 `build_reid_split.py --merges <fragment_merges.csv>` 套用，並複製到新版本的 `metadata/`。

### 5. 常見任務

| 我想要… | 做法 |
|---|---|
| 蒐集 Re-ID 裁切 | `python track_eval.py --config config/reid/reid_crops.yaml`；先確認每支鏡頭都有 ROI，且 `dataset/reid/crops/_index/` 沒有舊索引 |
| 只蒐集某幾支鏡頭 | `paths.cameras: [<camera>, ...]` |
| 改 val 的鏡頭或日期 | 改 `reid_split.yaml` 的 `val`，重新跑 `build_reid_split.py --dataset-version <新版本>`（不要覆寫舊版本） |
| 改合併門檻 | 改 `fragment_merge.yaml` 的 `threshold`，並重新用人工確認的樣本校準 |
| 確認設定檔可讀 | `python document/reid/scripts/data/build_reid_split.py --help`、`python document/reid/scripts/data/build_fragment_merges.py --help` |

## Stage3 設定（`config/collision/`）

（原 collision-configs.md）

> 程式與設定中的 `collision` 指的是**衝突事件**（TTC／PET 低於門檻的接近事件），不是實際碰撞。區塊共通說明見 [overview.md](#config-總覽)，階段行為見 [各階段說明](../tracking/guide.md#各階段說明)。

### 1. 兩個檔案

| 檔案 | 內容 |
|---|---|
| `collision_detect.yaml` | BoTSORT 追蹤（Re-ID 關閉）＋ stage3 的 TTC／PET 事件；`run_stage2` 關閉 |
| `conflict_analysis.yaml` | 與 `collision_detect.yaml` 完全相同，**只多一個 `conflict_analysis:` 區塊**，額外計算公尺單位的衝突指標 |

```bash
python track_eval.py --config config/collision/collision_detect.yaml
python track_eval.py --config config/collision/conflict_analysis.yaml
```

stage3 只讀 stage1 產生的 7 欄 MOT 軌跡，不讀人工 GT。與基準 `bytetrack.yaml` 相比，這兩個檔的差異是：`tracker: botsort`、`class_tracking` 沿用 `botsort_noreid.yaml` 的 BoTSORT 參數（Re-ID 關閉，見 [tracking-scenarios.md](#追蹤情境與-class_tracking)）、`save params.save: false`、`stages.run_stage2: false`、`stages.run_stage3: true`、`paths.COLLISION_OUT_DIR: collision_output`，以及新增 `collision:` 區塊。

### 2. `stages` 與輸出

| 鍵 | 值 | 說明 |
|---|---|---|
| `stages.run_stage1` | `true` | 追蹤，產生軌跡 |
| `stages.run_stage2` | `false` | 不做 TrackEval 評估 |
| `stages.run_stage3` | `true` | 預設是關閉的，要在 config 明確開啟 |
| `paths.COLLISION_OUT_DIR` | `collision_output` | 輸出在 `OUTPUT_ROOT/<COLLISION_OUT_DIR>/<seq>/` |

`collision_output/<seq>/` 內是：`ttc_events.{json,csv}`、`pet_events.{json,csv}`、`collision_ttc_log.csv`、`collision_pet_log.csv`、`ttc_collision_heatmap.png`、`pet_collision_heatmap.png`；鏡頭有既有衛星矩陣與衛星底圖時另有 `ttc_collision_heatmap_satellite.png`、`pet_collision_heatmap_satellite.png`。要看事件請讀 `ttc_events`、`pet_events`；熱區圖疊在 stage1 存下的 `first_frame_with_box.jpg` 上，找不到這張圖時會略過熱區圖，沒有事件點時也不會產生圖檔。衛星圖版是把 Homography 投影後的事件點畫在 `models/homography/satellite_images/` 的底圖上，落在底圖外的點不畫，找不到底圖或沒有點時不產生。

### 3. `collision:` 區塊（TTC／PET）

| 鍵 | 預設 | 說明 |
|---|---|---|
| `homography_camera_dir` | `config/homography` | 以鏡頭為鍵的 Homography 設定資料夾。鏡頭沒有設定檔時，該鏡頭的序列退回原始 CCTV 像素座標 |
| `homography_matrices_dir` | `models/homography/matrices` | `matrix_tag` 指向的既有矩陣所在位置 |
| `homography_satellite_dir` | `models/homography/satellite_images` | 衛星底圖所在位置 |
| `max_ttc_frames` | `30` | TTC 模擬時間上限（幀數） |
| `iou_threshold` | `0.8` | 外推後邊界框 IoU 達此值才判定為碰撞 |
| `lookback_sec` | `3.0` | PET 允許比對的最大時間差（秒） |
| `overlap_threshold` | `30.0` | PET 的距離門檻。這個值是**像素尺度**，沒有套 Homography 的鏡頭才合理；套用轉換後的座標時量級不同，需要依實測結果調整，目前沒有用實際資料驗證過 |

`collision.homography_points_dir` 已不再支援，寫了會報錯，請用 `homography_camera_dir`。舊的 `config/homography_points/<seq>.yaml` 存在時同樣報錯。

### 4. `conflict_analysis:` 區塊（公尺單位的衝突指標）

沒有這個區塊視為關閉；寫了區塊但沒寫 `enabled`，也視為關閉。區塊內不認得的鍵會報錯。

**只有在能換算公尺的鏡頭才會計算**：鏡頭設定要有 `matrix_tag`（既有衛星矩陣）、經緯度，而且 `scale_check: passed`（見 [per-camera-configs.md](#以鏡頭為鍵的設定)）。其他序列只寫 `conflict/summary.json` 並記錄略過原因（`no_homography` 或 `no_meters_per_pixel`），不會退回像素。位置取框的底邊中點，軌跡以 `(類別, track_id)` 區分。

| 分組 | 鍵 | 說明（單位） |
|---|---|---|
| 開關 | `enabled` | `true` 才執行 |
| 運動學 | `smooth_window_s` | 置中移動平均視窗（秒，須 > 0） |
| | `max_gap_frames` | 幀差大於此值時切段，不跨空檔差分（須 ≥ 0） |
| | `min_speed_mps` | 速率低於此值時航向未定義（公尺／秒，須 ≥ 0） |
| | `min_fps_for_acceleration` | 序列 fps 低於此值時不計算加速度類指標（MTTC、DR、MaxD、DRAC 超限、CI）。C000025 約 5 fps，所以只有速度類指標 |
| 配對 | `pair_radius_m` | 同幀中心距離超過此值的配對不計算（公尺，須 > 0） |
| | `class_pairs` | 要計算的類別配對；預設是 6 類兩兩組合（含同類），排除 person–person。要自訂時列出 `[類別, 類別]`，類別名稱必須是 6 類之一 |
| | `angle_types` | 速度夾角的類型：由小到大、連續，最後一段必須到 180 度，例如 `[30, Rear-end]`、`[85, Lane-change]`、`[180, Crossing]` |
| TTC／MTTC | `ttc_distance_m` | 中心距離小於此值視為命中（公尺，須 > 0） |
| | `ttc_distance_mode` | `fixed` 或 `class_length`（改用兩類別長度一半的和） |
| | `ttc_horizon_s`、`ttc_step_s` | 外推上限與步進（秒，須 > 0） |
| 追撞鏈 | `chain_angle_deg`、`chain_dist_m`、`chain_dist_weight`、`chain_eps` | Floyd-Warshall 連通的成本參數（須 ≥ 0）；最短路徑總成本不超過 `chain_eps` 視為同一追撞鏈 |
| PET | `pet_zone_m` | 衝突區半徑（公尺，須 > 0）；兩條軌跡最近點的距離超過此值時，該配對不產生 PET（見下方說明） |
| | `pet_max_gap_s` | `0` 表示只算同時出現過的配對；大於 0 時允許的時間間隔（秒） |
| 衝突事件 | `event_threshold_s` | TTC 或 MTTC 低於此值的幀才構成事件（秒，須 > 0） |
| | `event_gap_frames` | 幀差不超過此值時合併為同一事件（須 ≥ 0） |
| | `stat_thresholds_s` | 摘要中以事件數統計的門檻（秒） |
| 類別資料 | `object_length_m`、`object_mass_kg` | 6 類都必須給值且為正數；長度只用於 `ttc_distance_mode: class_length`，質量用於 CI_m |

輸出在 `collision_output/<seq>/conflict/`：`pair_frames.csv`、`conflict_events.{csv,json}`、`pet.csv`、`chains.csv`、`summary.json`、`conflict_heatmap.png`，以及有衛星底圖時的 `conflict_heatmap_satellite.png`（用 `_map_px` 座標畫在衛星圖上）；點座標有 `_m`、`_map_px`、`_cctv_px` 三組欄位。`summary.json` 的 `limitations` 記錄這次分析的限制。

**PET 的距離篩選（與舊版 `ignore/Sub_Module/trajectoryanalyst2` 不同）**：兩條軌跡最近點的距離大於 `pet_zone_m` 時，該配對直接略過，不產生 `pet.csv` 的列。舊版把同樣的篩選註解掉了，所以最近點距離在 `pet_zone_m` 到 2 倍 `pet_zone_m`（預設 2～4 m）之間的配對也會算出 PET：衝突點取兩個最近點的中點，各軌跡離它約一半距離，仍落在進出判定的範圍內。這樣的兩條路徑在 TTC 的標準下不算碰撞（中心距離 > 2 m），卻會被算成 PET 事件。

- 影響：用同一批軌跡比較，現行版本的 PET 事件數會少於用舊工具算出的數量。合成資料中被略過的配對有八成以上，在舊版會被算成 PET < 2.5 秒；真實場景的比例沒有量測過。
- 邊界：進出衝突區用 `<=`（舊版是 `<`），只影響距離恰好等於 `pet_zone_m` 的點。
- 測試：`tests/conflict/test_conflict_metrics.py::test_no_pet_when_paths_stay_apart`。
- `summary.json` 的 `limitations` 目前沒有列出這一項；加進去會改變 `conflict` 類別的輸出，需要重建黃金比對基準。

> ⚠️ 未經實測校正的事件數與指標只能當技術訊號，不能當成正式的安全結論。C000025 上的事件多在畫面遠端，那裡投影誤差最大。

### 5. 常見任務

| 我想要… | 做法 |
|---|---|
| 只重跑 stage3，沿用之前的 stage1 輸出 | 複製 `collision_detect.yaml`，設 `stages.run_stage1: false`、`stages.run_stage3: true` |
| 在既有情境上加衝突指標 | 加上 `conflict_analysis:` 區塊並設 `enabled: true`（或直接用 `conflict_analysis.yaml`） |
| 調 TTC 命中距離 | 改 `conflict_analysis.ttc_distance_m`；要依物體大小改用 `ttc_distance_mode: class_length` |
| 調事件的嚴格程度 | 改 `event_threshold_s`；摘要要統計的門檻改 `stat_thresholds_s` |
| 確認區塊合法 | `python -c "from safetrajai.evaluation.config_loader import load_config; print(load_config('config/collision/conflict_analysis.yaml').conflict_analysis)"` |

## 以鏡頭為鍵的設定

（原 per-camera-configs.md）

> 涵蓋 `config/datasets.yaml`、`config/roi/`、`config/homography/`、`config/homography_checkpoints/`。這些設定屬於**鏡頭**，不屬於某個情境檔，所以多個情境共用同一份。

**鏡頭編號**是序列名稱第一個空白前的字串（例如序列 `C000054 民族一路 天祥二路_20250627071742` 的鏡頭是 `C000054`）；序列名稱裡沒有空白時會報錯。`roi/`、`homography/`、`homography_checkpoints/` 的檔名都是 `<鏡頭編號>.yaml`。

### 1. 新增一支鏡頭要補哪些檔

| 步驟 | 要做的事 | 沒做會怎樣 |
|---|---|---|
| 1 | 在 `datasets.yaml` 對應資料集的 `cameras` 列出鏡頭，並把影片放到該資料集的版面位置 | 序列不會被探索到 |
| 2 | 建立 `config/roi/<camera>.yaml` | 評估與 stage3 以整張影像為 ROI（會印出提示）；**蒐集 Re-ID 裁切時直接報錯** |
| 3 | 需要 stage3 的 Homography 時，建立 `config/homography/<camera>.yaml` | 該鏡頭的序列退回原始 CCTV 像素座標 |
| 4 | 要驗證 Homography，建立 `config/homography_checkpoints/<camera>.yaml` | 驗證報表標示為 `no_checkpoints` |

### 2. `datasets.yaml`：dataset id 登記表

情境檔的 `paths.dataset: <id>` 會查這張表。

```yaml
datasets:
  cctv_all8_v1:
    root: "./dataset/track/cctv_all8_v1/"
    role: eval
    layout: mot_v1
    cameras: [C000025]
    run_det_eval_dir: annotations_all8
    run_track_eval_dir: mot_annotations_all8
    splits: [all, tune, holdout]
```

| 鍵 | 說明 |
|---|---|
| `root` | 資料集根目錄 |
| `role` | `eval`：附人工 GT，只用於評估；`source`：沒有人工 GT，用來產生訓練資料。**`eval` 與 `source` 的鏡頭不得重疊**（`tests/project/test_smoke.py` 檢查），評估鏡頭也不能進任何訓練資料 |
| `layout` | `annotated`：`<root>/<run_det_eval_dir>/annotation_<seq>/<seq>.mp4`；`raw`：`<root>/<camera>/<seq>.mp4`，只探索 `cameras` 清單內的鏡頭；`mot_v1`：`<root>/sources/videos/<seq>.mp4`、GT 在 `<root>/sequences/<seq>/gt`，情境檔用 `paths.SPLIT`（`splits` 清單內的名稱，預設 `all`）選 `splits/<split>.txt` |
| `cameras` | 這個資料集登記的鏡頭；情境檔的 `paths.cameras` 只能取它的子集 |
| `run_det_eval_dir`、`run_track_eval_dir` | `annotated` 版面的來源子目錄名稱，也是 `OUTPUT_ROOT` 下輸出子目錄的名稱（`mot_v1` 只當輸出子目錄名稱） |
| `splits` | `mot_v1` 的可用 split；`paths.SPLIT` 不在清單內或用在其他版面會報錯 |

目前有兩個資料集：`cctv_all8_v1`（評估，鏡頭 `C000025`）與 `reid_sources`（來源，9 支鏡頭）。`C000026` 與評估鏡頭位於同一路口，影片雖放在 `dataset/raw/videos/C000026/`，但刻意不列入 `reid_sources`，避免 Re-ID 在 `C000025` 的驗收偏樂觀。

### 3. ROI：`config/roi/<camera>.yaml`

```yaml
camera: C000054
image_size: [1280, 720]
polygon:
  - [595, 145]
  - [1209, 193]
  - [1208, 580]
  - [168, 336]
```

- `image_size` 是 `[寬, 高]`，必須與影片的實際尺寸相同，**不符就報錯，不會自動縮放**。
- `polygon` 是依序列出的頂點（像素座標）。
- stage1 的軌跡**不依 ROI 過濾**；限縮範圍由下游自行套用：stage3 與 Re-ID 裁切以框中心點判斷，stage2 以忽略區域處理。
- 情境檔頂層的 `det_corner` 已不再支援，寫了會報錯。
- 產生 ROI：用離線點選頁，在瀏覽器點出頂點後把 YAML 放回這個資料夾：

  ```bash
  python document/tools/scripts/picker/make_roi_picker.py --camera C000054
  ```

  完整步驟見 [ROI 教學](../conflict/guide.md#roi關注區域)。

### 4. Homography：`config/homography/<camera>.yaml`

```yaml
camera: C000054
name: C000054 民族一路 天祥二路
matrix_tag: C000054 民族一路 天祥二路-2-20-1280-1280
satellite: {provider: google_static, scale: 2, size: [640, 640], zoom: 20}
scale_check: passed
latlon: [22.6682777, 120.3168995]
latlon_source: osm_overpass
latlon_date: '2026-10-13'
scale_check_date: '2026-10-13'
```

| 鍵 | 說明 |
|---|---|
| `camera` | 必須等於檔名（不含副檔名） |
| `name` | 選填，鏡頭的名稱 |
| `matrix_tag` | 指向 `models/homography/matrices/H_<matrix_tag>.npy` 的既有矩陣；檔案不存在時報錯 |
| `satellite` | 衛星底圖的請求參數：`provider`（目前只有 `google_static`）、`zoom`（0 到 22）、`scale`（1、2 或 4）、`size`（兩個正整數）。輸出尺寸是 `size × scale` |
| `latlon`、`latlon_source`、`latlon_date` | 路口中心經緯度，來源是 `osm_overpass`、`google_geocoding` 或 `manual` |
| `osm_roads` | 選填，覆寫經緯度查詢用的兩條路名 |
| `scale_check`、`scale_check_date` | 比例尺檢查結果：`passed`、`failed` 或 `unchecked` |
| `needs_recalibration` | 選填。替換衛星底圖後，舊的 `matrix_tag` 會移到這裡，表示矩陣要重新校正 |
| `cctv_points`、`map_points` | 選填的人工對應點（CCTV 與地圖座標的 `[[x, y], ...]`）。必須同時提供、數量相等、至少 4 組 |

規則：

- 每個頂層值都寫在**同一行**，工具才能逐欄更新並保留檔案裡的註解。
- 有不認得的鍵會報錯。
- **矩陣的查找順序**：`matrix_tag` 指向的矩陣 → 設定內的 `cctv_points`／`map_points` → 都沒有時，直接用原始 CCTV 像素座標。
- **只有同時滿足下列條件時才換算成公尺**：有 `matrix_tag`、有 `satellite`、有 `latlon`、`scale_check: passed`，且沒有 `needs_recalibration`。其餘一律維持像素，不會退回預設比例。換算公式：`156543.03392 × cos(緯度) ÷ 2^zoom ÷ scale`。

寫入這些欄位的工具（都是手動執行，不在主流程）：

| 工具 | 寫入的欄位 | 備註 |
|---|---|---|
| `document/conflict/scripts/migrate/migrate_homography_config.py [--dry-run]` | 從舊的 tag 鍵資料產生整份設定 | 只寫新檔，衝突時不寫 |
| `document/conflict/scripts/homography/geocode_cameras.py [--cameras <cam...>]`，加 `--apply` 寫入 | `latlon` 與來源、日期 | 會連網；先產生候選表 `models/homography/geocode_candidates.csv` |
| `document/conflict/scripts/homography/check_homography_scale.py --camera <cam> --points X1,Y1 X2,Y2 --reference-m 3.5 --feature 車道寬` | `scale_check` | 衛星圖上兩點換算後的長度必須落在已知長度的 ±15% 內；加 `--dry-run` 只印結果 |
| `document/conflict/scripts/homography/download_satellite.py --camera <cam> --purpose verify\|basemap [--replace]` | 加 `--replace` 時把 `matrix_tag` 改記為 `needs_recalibration` | 會連網；金鑰從環境變數或專案根目錄的 `.env` 讀取，不會印出；Demo Key 只能用於 `verify` |

> 外部服務的條款可能限制離線保存與衍生使用，底圖不納入 git。

### 5. 驗證用的 check points：`config/homography_checkpoints/<camera>.yaml`

```yaml
cctv_points:
  - [x1, y1]
  - [x2, y2]
sat_points:
  - [x1, y1]
  - [x2, y2]
```

- 注意這裡的衛星圖座標鍵是 **`sat_points`**，與 `homography/` 的 `map_points` 名稱不同，兩邊都是既有介面，不要互換。
- `cctv_points` 與 `sat_points` 必須一一對應、順序相同、數量相等。
- check points 必須是**額外挑選、與算矩陣用的訓練點不同的點**，才是有意義的驗證。與訓練點的 CCTV 座標相同的點會被排除；排除後少於 4 點時，報表的 `validated` 為 `False`、`reason` 為 `too_few_checkpoints`。建議 8 點以上。
- 執行驗證：

  ```bash
  python document/conflict/scripts/homography/validate_homography.py
  ```

  輸出到 `models/homography/validation_output/`，其中 `summary.csv` 每支有設定的鏡頭一列。沒有 check points 的鏡頭會標示 `no_checkpoints`，不代表矩陣有問題，只是缺驗證資料。

### 6. 常見任務

| 我想要… | 做法 |
|---|---|
| 讓一支新鏡頭能蒐集 Re-ID 裁切 | 補 `config/roi/<camera>.yaml`，並把鏡頭列入 `reid_sources` 的 `cameras` |
| 讓 stage3 的事件用公尺 | 補 `config/homography/<camera>.yaml` 的矩陣、經緯度，並通過 `scale_check` |
| 確認某支鏡頭的設定能載入 | `python -c "from safetrajai.collision.homography.camera_config import load_camera_config; print(load_camera_config('config/homography/C000054.yaml'))"` |
| 換新的衛星底圖 | `download_satellite.py --purpose basemap --replace`，之後重新校正並重做比例尺檢查 |
