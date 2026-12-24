# 黃金比對容忍度（nondeterminism baseline）

以未改動的程式碼（`BASE_COMMIT` = `9c6414b`）連跑兩次 `tests/golden/run_all.sh`（`before1`、`before2`），再以 `compare.py before1 before2` 量測自比差異。

- 環境：conda env `track_eval`（Python 3.10、torch 2.7.1+cu128、ultralytics 8.3.141）、NVIDIA GeForce RTX 5090
- 日期：2026-09-23

## 結論

**兩次執行完全一致，容忍度為 0。** 之後每個 Phase 的 `compare.py before1 after_pN` 都必須回報 `identical`；任何非零差異都視為行為改變。

## 比對結果

| 類別 | 檔案數 | 比對方式 | 差異檔案 | 最大絕對誤差 |
|---|---:|---|---:|---:|
| mot_tracks | 360 | stage1／stage2 的 7 欄 MOT 軌跡逐行逐值比對（5 情境 × 6 序列 × 6 類別 × 2 份） | 0 | 0 |
| yolo_labels | 1764 | stage1 逐幀 YOLO label 逐值比對 | 0 | 0 |
| trackeval | 126 | TrackEval `*_summary.txt`（108）與 stage2 Excel 報表（18）逐值比對 | 0 | 0 |
| grid_search | 2 | 結果 CSV（不含 `elapsed_sec`）與 best params 檔（不含 `# Generated:` 行） | 0 | 0 |
| conflict_events | 44 | `ttc_events`／`pet_events` 的 JSON 與 CSV 逐筆逐欄、`collision_{ttc,pet}_log.csv`；熱區圖只比路徑 | 0 | 0 |
| reid_crops | 3830 | 裁切檔相對路徑集合 | 0 | — |
| homography | 4 | `summary.csv`、`<tag>_stats.xlsx` 逐值；overlay／比對影片只比路徑 | 0 | 0 |
| other | 2214 | GT、seqinfo、`data.yaml` 等文字檔逐值；圖片／影片／PDF 只比路徑 | 0 | 0 |

## 比對規則備註

- 圖片、影片、PDF、`.npy`、`.pt` 只比對路徑是否存在；PDF 內嵌產生時間，逐位元比對會誤報。
- 字串中的 `runs/regression/golden/<run>/` 會先正規化再比對（例如 `data.yaml` 的 `path:` 欄位會寫入 run 名稱）。
- `_configs/` 與 `logs/` 不列入比對。

## 各步驟耗時（before1／before2，秒）

| 步驟 | before1 | before2 |
|---|---:|---:|
| pipeline_bytetrack | 40 | 40 |
| pipeline_botsort_noreid | 412 | 411 |
| pipeline_botsort_reid | 635 | 628 |
| pipeline_collision_detect | 404 | 404 |
| pipeline_botsort_save_reid_crops | 410 | 409 |
| grid_search | 13 | 14 |
| homography_validation | 2 | 2 |

## 基準切換：before1 → after1（2026-09-23，change `reorganize-dataset-and-eval-gt`）

評估 GT 改用人工 GT（`annotations_all8(orign)`／`mot_annotations_all8(orign)`）、ROI 改以鏡頭為鍵、stage1 軌跡不再依 ROI 過濾、stage2 改以忽略區域（UA-DETRAC 式）限縮範圍，這些是刻意的評估語意變更，golden 基準因此改為 `after1`。

- 自比：以最終程式碼連跑 `after1`、`after2`，`compare.py after1 after2` 全部為 0 差異，容忍度仍為 0。
- 與 `before1` 相同：`conflict_events`、`reid_crops`、`homography`、`yolo_labels`。
- 與 `before1` 不同（預期）：`mot_tracks`（stage1 不再過濾）、`trackeval`（評估語意）、`grid_search`（分數；最佳參數不變）、`other`（移除 stage1 `data.yaml`、新增 `trackers_raw/`）。
- 逐項說明與指標對照見 `openspec/changes/reorganize-dataset-and-eval-gt/verification.md`。`before1` 與 MOT17 式的 `after1_mot17`、`after2_mot17` 保留供對照。

（已被下一節取代：基準改為 `reid1`。）

## 基準切換：after1 → reid1（2026-09-24，change `rebuild-reid-dataset`）

Re-ID 裁切蒐集改為拒絕評估鏡頭（C000025），golden 的 `botsort_save_reid_crops` 情境因此改在來源資料集 `reid_sources` 的 C000043 上蒐集（`paths.cameras: [C000043]`），這是刻意的變更，golden 基準改為 `reid1`。

- 自比：以最終程式碼連跑 `reid1`、`reid2`，`compare.py reid1 reid2` 全部為 0 差異，容忍度仍為 0。
- 與 `after1` 相同：`bytetrack`、`botsort_noreid`、`botsort_reid`、`collision_detect` 四個情境，以及 grid search、homography；兩邊共有的檔案沒有任何差異。
- 與 `after1` 不同（預期，全部位於 `botsort_save_reid_crops/`）：
  - `mot_tracks`：C000025 的 6 段序列換成 C000043 的 1 段序列。這個情境 `save_txt: false`，兩邊的軌跡檔都是 0-byte。
  - `reid_crops`：3830 張 C000025 裁切換成 415 張 C000043 裁切（0.5 秒抽樣、最短邊 32px、ROI 過濾），另外新增 `_index/<seq>.csv`、`_index/<seq>.skipped.json`。
  - `other`：序列影片與文字檔換成 C000043。
- 耗時：`pipeline_botsort_save_reid_crops` 從約 410 秒增加到約 964 秒，整體約 16 分鐘。
- 逐項說明見 `openspec/changes/archive/2026-09-24-rebuild-reid-dataset/verification.md`。
- 2026-09-24 整理 `runs/` 時，`reid1` 以外的舊 run（`before1`、`after1`、`after2`、`after1_mot17`、`after2_mot17`、`reid2`）已移到 `runs/temp/refactor_golden/`。`compare.py` 只讀 `runs/regression/golden/`，需要與舊 run 比對時，先把它搬回該目錄。

（已被下一節取代：基準改為 `georef1`。）

## 基準切換：reid1 → georef1（2026-10-13，change `camera-homography-georef`）

Homography 改以鏡頭為鍵（`config/homography/<camera>.yaml`）、驗證報表新增欄位與點數規則，homography 驗證輸出因此刻意改變，golden 基準改為 `georef1`。

- 自比：以最終程式碼連跑 `georef1`、`georef1b`，`compare.py georef1 georef1b` 全部為 0 差異，容忍度仍為 0。
- 與 `reid1` 相同：mot_tracks、yolo_labels、trackeval、conflict_events（stage3 以新的鏡頭解析入口取得相同矩陣）、reid_crops、other 全部 0 差異。
- 與 `reid1` 不同（預期）：
  - `homography`：`summary.csv` 改為鏡頭鍵的新欄位（`camera`、`scale_check`、`m_per_pixel`、`check_*`、`train_residual_*`、`_m`）；C000025 只有 2 個 check points，改為 `too_few_checkpoints`；C000297 的 `.npy` check points 轉入後開始驗證，多出 `stats.xlsx` 與 6 張誤差熱力圖。
  - `grid_search`：`best_params_scooter.txt` 多一行 `'track_buffer': 120,`（數值差異 0）。這是 change `track-buffer-in-frames`（2026-10-06）就已存在、記錄在其 verification.md 的差異，與本 change 無關，這次一併納入基準。
- **之後的預期差異**：`summary.csv` 的 `scale_check`、`m_per_pixel` 與 `_m` 欄位直接取自鏡頭設定。任何鏡頭的 `latlon`、`scale_check` 或 check points 改變，homography 類別都會出現差異，屬於預期變更，要重建基準並在這裡記錄。
- 逐項說明見 `openspec/changes/camera-homography-georef/verification.md`。

（已被下一節取代：基準改為 `conflict1`。）

## 基準切換：georef1 → conflict1（2026-10-14，change `conflict-metrics`）

新增第 6 個情境 `conflict_analysis`（`tests/golden/configs/conflict_analysis.yaml`，與 `config/conflict_analysis.yaml` 只差輸出路徑）：stage1＋stage3，並開啟公尺單位的衝突指標分析。新增情境會多出整個 `conflict_analysis/` 目錄，golden 基準因此改為 `conflict1`。

- 自比：以最終程式碼連跑 `conflict1`、`conflict1b`，`compare.py conflict1 conflict1b` 全部為 0 差異，容忍度仍為 0。新的 `conflict` 類別有 42 個檔案（C000025 六段序列 × 7 個檔案），兩次執行逐位元相同。
- 與 `georef1` 相同：既有 5 個情境、grid search、homography 全部 0 差異，沒有只存在於 `georef1` 的檔案。
- 與 `georef1` 不同（預期，全部位於 `conflict_analysis/`）：只多出新情境的檔案，包括 `mot_tracks` 72、`yolo_labels` 441、`conflict_events` 44、`conflict` 42、`other` 471 個。新情境的既有 stage3 輸出（44 個檔案）與同一次執行的 `collision_detect/collision_output/` 逐位元相同。
- `compare.py` 調整：新增 `conflict` 類別（`collision_output/<seq>/conflict/`），並修正數值比較把兩個相同的無限大（`inf` 與 `inf`）算成不同的問題（inf − inf 為 NaN）。`pair_frames.csv` 的 TTC 欄位有 `inf`，修正前自比會出現假差異。
- 耗時：`pipeline_conflict_analysis` 約 426 秒，與 `collision_detect` 平行執行，整體仍約 16 分鐘（最長的是 `botsort_save_reid_crops` 968 秒）。
- 逐項說明見 `openspec/changes/archive/2026-10-14-conflict-metrics/verification.md`。

之後的比對一律使用 `python tests/golden/compare.py conflict1 <run>`。

## 預期差異：衛星圖版熱力圖（2026-11-06，`satmap1`）

stage3 在鏡頭有既有衛星矩陣與衛星底圖時，多輸出 `ttc_collision_heatmap_satellite.png`、`pet_collision_heatmap_satellite.png`（`collision_output/<seq>/`）與 `conflict/conflict_heatmap_satellite.png`。這些檔案只比路徑，所以對 `conflict1` 的比對會出現「只存在於新 run」的路徑，其餘全部不變。

- `compare.py runs/regression/golden_archive/conflict1 satmap1`：`conflict_events` 多 16 個檔案（`collision_detect` 與 `conflict_analysis` 各 8 個）、`conflict` 多 6 個檔案（每段序列一張 `conflict_heatmap_satellite.png`），共 22 個，沒有只存在於 `conflict1` 的檔案；`mot_tracks`、`yolo_labels`、`trackeval`、`grid_search`、`reid_crops`、`homography`、`other` 的檔案數相同，所有類別的數值差異都是 0。

## 基準內容更新：`conflict1` 併入衛星圖版熱力圖（2026-11-10）

上一節的差異屬於既有基準缺漏，而非行為改變：舊 `conflict1` 建立時，有衛星矩陣的鏡頭還沒有衛星底圖，所以沒有這批檔案；之後鏡頭設定補上衛星底圖後，同一套程式碼理所當然會多輸出它們，但基準一直沒有更新，導致之後每次比對都要額外核對這 22 個「只存在於新 run」的檔案是否正好等於這份清單。為避免每次都要人工核對，直接把這批檔案併入基準內容。

- 做法：`runs/regression/golden/reid_grid_coverage_20261110`（2026-11-10 跑的全量 golden run，與舊 `conflict1` 比對後唯一差異就是上一節列出的 22 個衛星熱力圖檔案，其餘全部 0 差異）直接搬移成為新的 `runs/regression/golden_archive/conflict1`；舊版保留在 `runs/regression/golden_archive/conflict1_pre_satellite_heatmap/`，未刪除。
- 檔案數：舊 6013 → 新 6035（+22，與上一節記錄的 16+6 完全一致）。
- 未另外重跑 `conflict1`／`conflict1b` 自比：衛星熱力圖只比路徑、不比內容，且上一節已證明這批檔案在既有程式碼下是確定性輸出（不是隨機差異），故沿用上一節的比對結果作為依據，視為 0 容忍度仍成立。
- （已被下一節取代：基準改為 `conflict2`。）之後的比對一律使用 `python tests/golden/compare.py runs/regression/golden_archive/conflict1 <run>`，應回報全部 0 差異（除非之後又有新的刻意變更）。

## 基準切換：conflict1 → conflict2（2026-12-21，環境重裝造成的數值漂移）

`runs/` 依任務重新分類（`refactor(runs)`，只改路徑）後跑的全量 golden run `runs_reorg_20261221`，與 `conflict1` 比對時每個情境都有差異：偵測標籤 2,205 個檔案全部不同，追蹤軌跡 264、TrackEval 93、衝突事件 48 個檔案不同，沒有缺少或多出的檔案（homography 驗證多 21 個輸出，對應 2026-11-11 新增的 check points）。

- 差異從偵測輸出開始，是框座標小數第 4～5 位、信心值約 0.001 的數值漂移（例如 `0.042618` → `0.042546`、`0.9503` → `0.9492`），門檻附近的框因此多一個或少一個，再往下游擴散。
- 自 `conflict1` 建立以來，主流程的偵測與追蹤程式、模型權重都沒有改變；`track_eval` 環境在 2026-11-25 整批重裝（torch 2.7.1+cu128、ultralytics 8.3.141、opencv-python 5.1.0.95、numpy 2.2.6），之後 2026-12-04 Docker 資料也重建過。判斷差異來自環境，不是路徑重構（使用者決定不另跑舊 commit 的對照實驗）。
- 做法：`runs_reorg_20261221` 直接搬移成 `runs/regression/golden_archive/conflict2`（6,056 個檔案）；`conflict1` 保留不動。
- 未做 `conflict2` 自比（連跑兩次比對）；若之後比對出現無法解釋的差異，先重跑一次自比確認環境是否具確定性。
- 之後的比對一律使用 `python tests/golden/compare.py runs/regression/golden_archive/conflict2 <run>`，應回報全部 0 差異。

## 2026-12-23：追蹤評估資料集改為 `cctv_all8_v1`（序列改名）

- golden 情境設定（`tests/golden/configs/*.yaml`）的 `paths.dataset` 由 `cctv_all8` 改為 `cctv_all8_v1`。GT 內容與影像是舊檔的 hardlink、位元相同；只有序列名稱由 `C000025 中華三路 民生二路(東北角)_<時間戳>_15s_<段>` 改為 `C000025_<時間戳>_15s_<段>`，所以輸出的目錄名稱、檔名與檔案內容中的序列名稱都會不同。
- 基準 `golden_archive/conflict2` 不改名、不改內容。`compare.py` 在比對時讀 `dataset/track/cctv_all8_v1/metadata/sequence_mapping.csv`，把舊名稱換成新名稱後再比（路徑、字串、JSON 鍵、文字檔每一行，兩邊都套用；沒有對照檔時不做任何轉換，行為與先前相同）。這個對照只處理名稱，數值與結構差異仍會被回報，容忍度仍為 0。
- 尚未以新資料集重跑完整 golden（需要 GPU，約 16 分鐘），所以 `compare.py conflict2 <新 run>` 在這次調整時只有合成資料的單元測試（`tests/project/test_golden_compare_names.py`）。下一次跑 golden 時，預期除序列名稱外零差異；若不是，才需要重建基準。
