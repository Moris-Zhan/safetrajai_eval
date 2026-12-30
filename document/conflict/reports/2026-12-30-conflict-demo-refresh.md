# 衝突分析 demo 重跑報告（2026-12-30）

OpenSpec change `conflict-demo-refresh`。README `## Conflict analysis` 的圖表從 2026-10／11 月的舊 run 換成以追蹤矩陣選定組合重跑的結果。本報告記錄組合、設定差異、新舊數字對照與限制。

## 結論

- 新 run 跑完 C000043、C000085 整段影片（各約 10 分鐘），舊 run 實際只追蹤每支影片前約 60 秒（C000043 到第 565 幀、C000085 到第 571 幀），README 舊說明寫成 full clip 是錯的。
- 在同一段前 60 秒比對，新舊結果相近（C000043 事件 25 對 23、C000085 2 對 3），新 run 軌跡長度中位數較長（C000043 21 對 11 幀）。整段事件數變多（C000043 726、C000085 30）來自涵蓋時間變長，而非軌跡斷裂。
- C000025 六段的 TTC 事件數從 11 變 9，各段變化在 ±1 件之內。
- 熱力圖色條已修正（JET、0–1、相對密度）；鳥瞰影片改用純色底圖並畫出 ROI 輪廓，可以公開。

## 組合與 run

| 項目 | 值 |
|---|---|
| 組合 | `yolo11x_base__botsort_native`（追蹤矩陣 2026-12-29，6 段 HOTA 83.88，與 `__botsort_dinov2` 同分；使用者 2026-12-30 選定） |
| 偵測器 | `models/detection/yolo11x_base.pt`，imgsz 640，`track_eval` 環境即時推論（未用偵測快取） |
| Tracker | BoTSORT，`gmc_method: sparseOptFlow`，`frame_rate: auto`，逐類別 Re-ID 開啟（原生 YOLO 編碼器，`yolo11x_base.pt`），`track_buffer` 10–15 幀 |
| run 目錄 | `runs/conflict/demo_refresh/20261230-yolo11x_base__botsort_native/`（不在 git） |
| 設定 | `configs/c43_c85.yaml`、`configs/c25.yaml`、`configs/c43_c85_stage3_roi.yaml`（只重跑 stage3，加 ROI 輪廓）；與 `config/collision/conflict_analysis.yaml` 的逐鍵差異在 `configs/diff.json` |
| 執行 | stage1 + stage3：C000043/C000085 11:02–11:52、C000025 至 11:58；stage3 重跑（ROI 輪廓）另約 10 分鐘；log 均以 `exit 0` 結束 |
| 輸出位置 | `collision_output` 寫在 `stage1/` 底下（`COLLISION_OUT_DIR` 相對於 `OUTPUT_ROOT`，與舊 run 相同）；README 圖取自 `c43_c85/stage1/.../collision_output_roi/` |

設定差異只有：偵測器、`tracking_params`、`class_tracking`、輸出路徑、輸入影片（C000043/C000085 用 `dataset/raw/homography_videos/`；C000025 用 `cctv_all8_v1` 的 `SPLIT: all`），以及 `conflict_analysis.bev_video`（C000043/C000085：`enabled: true, background: plain`；C000025：關閉）與 `blind_area: true`（只有 C000043/C000085，沿用舊 run）。stage3 參數不變（事件門檻 2.5 s、TTC 距離 2.0 m）。兩次 stage3（含與不含 ROI 輪廓）的 tracks、事件與 PET 數完全相同。

## 新舊數字對照

### C000043、C000085（非評估鏡頭）

| 鏡頭 | run | 涵蓋幀數 | tracks | TTC 事件 | PET 配對 |
|---|---|---:|---:|---:|---:|
| C000043 | 舊（2026-11-04） | 565 | 136 | 23 | 114 |
| C000043 | 新 | 5,645 | 2045 | 726 | 3495 |
| C000085 | 舊（2026-11-04） | 571 | 132 | 3 | 68 |
| C000085 | 新 | 5,732 | 913 | 30 | 615 |

舊 run：`runs/conflict/review/bev_check/full_stage1/`，`yolo11x_dennis.pt` + BoTSORT、Re-ID 關閉。

同一段前 60 秒的比對（由 stage1 MOT 檔與 `conflict_events.json` 計算，tracks 為未經 ROI 過濾的類別內 id 數）：

| 鏡頭 | run | 每幀框數 | tracks | 軌跡長度中位數（幀） | 事件 |
|---|---|---:|---:|---:|---:|
| C000043 | 舊 | 17.5 | 265 | 11 | 23 |
| C000043 | 新 | 19.3 | 223 | 21 | 25 |
| C000085 | 舊 | 8.7 | 213 | 4 | 3 |
| C000085 | 新 | 9.5 | 210 | 4 | 2 |

新 run 每 60 秒的事件數：C000043 為 25、83、70、29、44、101、47、150、129、48；C000085 為 2、1、2、2、5、5、2、7、1、3。C000043 前 60 秒是事件最少的時段之一。

### C000025（評估鏡頭，只取數字，未開啟任何圖檔）

| 段 | tracks（舊→新） | TTC 事件（舊→新） |
|---|---|---|
| 145630_15s_1 | 34→34 | 1→1 |
| 145630_15s_2 | 31→26 | 1→1 |
| 150634_15s_1 | 37→35 | 5→4 |
| 150634_15s_2 | 34→30 | 2→2 |
| 152639_15s_1 | 45→45 | 1→0 |
| 152639_15s_2 | 28→27 | 1→1 |

舊值來源：`runs/conflict/metrics/verify1/collision_output/`（2026-10-14，`yolo11x_dennis.pt` + BoTSORT、Re-ID 關閉）。所有新 `summary.json` 的 `skipped_reason` 為 null，`m_per_pixel` 0.0689。

## 圖檔與渲染檢查

| 檔案 | 來源 | 檢查 |
|---|---|---|
| `document/conflict/figures/C000085_conflict_heatmap.png`（114 KB） | 新 run `conflict_heatmap.png`，256 色壓縮 | 已開圖：色條為 JET 0–1、標籤 `Relative conflict density (normalized)`；畫面為 CCTV 畫面，無衛星影像 |
| `document/conflict/figures/C000085_bev_frame2293.png`（27 KB） | `collision_output_roi` 的 `bev.mp4` 第 2293 幀（同時進行事件數最多的幀之一），裁切並保留圖例 | 已開圖：純色底圖、ROI 輪廓、事件連線、盲區陰影與攝影機位置；無衛星影像或供應商標誌 |
| `document/conflict/figures/C000043_conflict_heatmap.png` | 舊 run，README 已不再使用，保留供本報告對照 | 2026-12-28 已開圖檢查 |

C000043 新熱力圖（726 個事件）幾乎覆蓋整個 ROI，不易看出熱點，所以 README 主圖改用 C000085，C000043 只列數字。

## 限制

- 追蹤參數在約 5 fps 的 C000025 上選出；C000043/C000085 為 9.4 fps，`track_buffer` 以幀計，換算成秒約為 C000025 的一半。前 60 秒比對未看到軌跡變碎，但其他時段未逐一檢查。
- C000043 新 run 中只有 1 幀的事件佔 40%（292/726），舊 run 前 60 秒為 26%（6/23）；這屬於 stage3 事件定義的特性，本次未調整。
- Homography 驗收（`homography_acceptance_report.md`）中 C000043 RMSE 9.95 m（檢核點不足）、C000085 RMSE 20.2 m（門檻待定），公尺單位的指標與鳥瞰位置只能當相對參考。
- 鳥瞰影片固定以 5 fps 輸出（既有限制 `bev_video_fps`），9.4 fps 的序列會呈現慢動作。
- 衝突指標是技術訊號，不是安全結論；HOTA 前幾名組合差距在 0.1 以內且沒有重複執行。
