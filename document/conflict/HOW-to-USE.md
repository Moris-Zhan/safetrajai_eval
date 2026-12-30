# 衝突分析（stage3）：How to Use

stage3 讀取 stage1 產生的逐類別軌跡，計算 TTC（Time-To-Collision）／PET（Post-Encroachment Time）碰撞事件；開啟 `conflict_analysis:` 時，另外對能換算公尺的鏡頭計算衝突指標，並可選擇輸出計數線流量、鳥瞰影片（BEV video）與盲區比例。
主要輸入：`config/collision/*.yaml`、鏡頭設定 `config/homography/<camera>.yaml`、`config/roi/<camera>.yaml`、`config/counting_lines/<camera>.yaml`。
主要輸出：`runs/tracking/track_eval/collision_output/<seq>/`（TTC／PET）、其下的 `conflict/`（衝突指標）與 `counting/`（計數線）；Homography 驗證輸出在 `models/homography/validation_output/`。

---

## 目錄

1. [快速開始](#快速開始quick-start)
2. [流程總覽](#流程總覽)
3. [步驟 1 查詢路口經緯度](#步驟-1-查詢路口經緯度)
4. [步驟 2 比例尺檢查](#步驟-2-比例尺檢查)
5. [步驟 3 下載衛星圖](#步驟-3-下載衛星圖)
6. [步驟 4 批次驗證 Homography](#步驟-4-批次驗證-homography)
7. [步驟 5 驗收判定](#步驟-5-驗收判定)
8. [步驟 6 執行 TTC 與 PET 碰撞事件](#步驟-6-執行-ttc-與-pet-碰撞事件)
9. [步驟 7 加上衝突指標與選用輸出](#步驟-7-加上衝突指標與選用輸出)
10. [遷移工具（已執行，僅供重現）](#遷移工具已執行僅供重現)
11. [設定參考（Configuration）](#設定參考configuration)
12. [疑難排解（Troubleshooting）](#疑難排解troubleshooting)

---

## 快速開始（Quick start）

> **前置條件**：使用 `/mnt/moris/miniconda3/envs/track_eval/bin/python`，從 repo 根目錄執行；鏡頭設定 `config/homography/<camera>.yaml` 已由遷移工具產生。衝突指標只對 C000025、C000043、C000054、C000085 這類有矩陣、經緯度且 `scale_check: passed` 的鏡頭計算。

```bash
python track_eval.py --config config/collision/collision_detect.yaml    # stage1 追蹤 + stage3 TTC/PET
python track_eval.py --config config/collision/conflict_analysis.yaml   # 同上，另加公尺單位的衝突指標
```

## 流程總覽

| 步驟 | 指令 | 輸入 | 輸出 | 下一步 |
|---|---|---|---|---|
| 0（已執行） | `migrate_homography_config.py` | `models/homography/matrices/H_<tag>.npy`、舊的 tag 鍵 check points | `config/homography/<camera>.yaml`、`config/homography_checkpoints/<camera>.yaml` | 1 |
| 1 | `geocode_cameras.py` | 鏡頭設定的路名 | `models/homography/geocode_candidates.csv`；加 `--apply` 時寫入 `latlon` | 2 |
| 2 | `check_homography_scale.py` | 衛星底圖上已知長度地物的兩點 | 鏡頭設定的 `scale_check` | 3 或 4 |
| 3 | `download_satellite.py` | 鏡頭設定的 `latlon`、`satellite` | `models/homography/verification/<camera>/` 或 `models/homography/satellite_images/` | 4 |
| 4 | `validate_homography.py` | 矩陣、`config/homography_checkpoints/` | `models/homography/validation_output/summary.csv` 等 | 5 |
| 5 | `acceptance_check.py` | `summary.csv` | 驗收報表 `.csv`＋`.md` | 6 |
| 6 | `track_eval.py --config config/collision/collision_detect.yaml` | 影片、偵測模型 | `collision_output/<seq>/` 的 TTC／PET 事件 | 7 |
| 7 | `track_eval.py --config config/collision/conflict_analysis.yaml` | 同上，加鏡頭設定 | `collision_output/<seq>/conflict/`（與選用的 `counting/`） | — |

選點工具（ROI、計數線、相機位置）在 `document/tools/`，用法見 [tools/HOW-to-USE.md](../tools/HOW-to-USE.md)。

## 步驟 1 查詢路口經緯度

先用 OpenStreetMap Overpass 查詢（不需要金鑰），查不到時若有 `GOOGLE_MAPS_DEMO_API_KEY`／`GOOGLE_MAPS_API_KEY` 以 Google Geocoding 備援（結果一律 `needs_review`）。不加 `--apply` 時只寫候選表，不修改鏡頭設定。

```bash
python document/conflict/scripts/homography/geocode_cameras.py --cameras C000025 C000085   # 查詢指定鏡頭（預設全部），寫候選 CSV；會連網
python document/conflict/scripts/homography/geocode_cameras.py --apply                     # 只把 status=ok 的候選寫進鏡頭設定
python document/conflict/scripts/homography/geocode_cameras.py --apply --accept C000033    # 另外套用確認過的 needs_review 候選
# --no-google：不使用 Google 備援；--candidates：候選 CSV 路徑（預設 models/homography/geocode_candidates.csv）
```

## 步驟 2 比例尺檢查

衛星底圖上兩點以 m/px（含 cos(緯度)）換算後必須落在 `--reference-m` 的 ±15% 內；有 Google 金鑰時另做影像比對（縮放比例須在 1±2% 內），沒有金鑰時只依已知長度判定。兩項都通過才寫入 `scale_check: passed`。

```bash
python document/conflict/scripts/homography/check_homography_scale.py --camera C000025 \
    --points 612,540 655,541 --reference-m 3.5 --feature "車道寬"   # 兩端點（衛星圖像素）與實際長度（公尺）
# --skip-image-match：不下載、只做已知長度檢查；--dry-run：只印結果，不寫入鏡頭設定
```

## 步驟 3 下載衛星圖

依鏡頭設定的經緯度下載 Google Static Maps 衛星圖。`verify` 只供比例尺檢查使用；`basemap` 是正式底圖，只接受 `GOOGLE_MAPS_API_KEY`。

```bash
python document/conflict/scripts/homography/download_satellite.py --camera C000025 --purpose verify             # 存到 models/homography/verification/<camera>/
python document/conflict/scripts/homography/download_satellite.py --camera C000999 --purpose basemap            # 存到 models/homography/satellite_images/
python document/conflict/scripts/homography/download_satellite.py --camera C000025 --purpose basemap --replace  # 替換既有底圖
```

> **注意**：Maps Demo Key（`GOOGLE_MAPS_DEMO_API_KEY`）依條款只能用於測試與原型開發，所以只能用於 `verify`。加 `--replace` 時舊檔移到 `temp/`，鏡頭設定的 `matrix_tag` 改記為 `needs_recalibration`，之後要重新校正並重做比例尺檢查。

## 步驟 4 批次驗證 Homography

驗證所有有矩陣的鏡頭，輸出 overlay、統計表、誤差熱力圖、比對影片與總表 `summary.csv`（每台有矩陣的鏡頭一列）。

```bash
python document/conflict/scripts/homography/validate_homography.py   # 輸出到 models/homography/validation_output/
```

> **注意**：這支腳本沒有命令列參數，加 `--help` 也會直接開始完整驗證並覆寫輸出。`validated` 欄位只檢查 check points 數量是否 ≥ 4，沒有誤差門檻；沒有 check points 時標為 `no_checkpoints`，不代表矩陣有問題。

## 步驟 5 驗收判定

讀取 `summary.csv`，對 C000025、C000043、C000054、C000085 套用誤差門檻，輸出 CSV＋Markdown 報表；不重新執行驗證。門檻 `ACCEPTANCE_RMSE_M` 目前是 `None`，點數合格的鏡頭回報 `threshold_tbd`。

```bash
python document/conflict/scripts/homography/acceptance_check.py --out document/conflict/reports/homography_acceptance_report   # 輸出路徑前綴，寫 .csv 與 .md
# --summary-csv：改讀其他 summary.csv（預設 models/homography/validation_output/summary.csv）
```

判定值（`no_matrix`、`too_few_checkpoints`、`pass`／`fail` 等）見 [guide.md 的判定邏輯](guide.md#判定邏輯verdict)。

## 步驟 6 執行 TTC 與 PET 碰撞事件

`collision_detect.yaml` 執行 stage1 追蹤（BoTSORT、Re-ID 關閉）與 stage3 TTC／PET，關閉 stage2 TrackEval。鏡頭沒有 Homography 設定時該序列退回 CCTV 像素座標。

```bash
python track_eval.py --config config/collision/collision_detect.yaml   # --track-config 可另外指定 class-aware tracker 設定
```

輸出在 `runs/tracking/track_eval/collision_output/<seq>/`：`ttc_events.{json,csv}`、`pet_events.{json,csv}`、`collision_ttc_log.csv`、`collision_pet_log.csv` 與熱區圖。

## 步驟 7 加上衝突指標與選用輸出

`conflict_analysis.yaml` 與 `collision_detect.yaml` 相同，只多 `conflict_analysis:` 區塊。只有能換算公尺（`meters_per_pixel` 可用）的鏡頭才計算，其餘序列只寫 `conflict/summary.json` 並記錄略過原因（`no_homography` 或 `no_meters_per_pixel`）。

```bash
python track_eval.py --config config/collision/conflict_analysis.yaml   # 輸出 collision_output/<seq>/conflict/
```

選用輸出都預設關閉，複製情境 config 另存新檔後加入：

```yaml
counting:
  enabled: true          # 計數線流量；需要 config/counting_lines/<camera>.yaml，輸出 collision_output/<seq>/counting/
conflict_analysis:
  enabled: true
  bev_video: true        # 鳥瞰影片 conflict/bev.mp4；需要衛星底圖
  blind_area: true       # 盲區比例 conflict/blind_area.csv；需要鏡頭設定的 camera_view_point
```

ROI、計數線、鳥瞰影片與盲區的規則與輸出欄位見 [guide.md](guide.md)。

## 遷移工具（已執行，僅供重現）

把舊的 tag 鍵 Homography 資料轉成鏡頭鍵設定檔，來源不會被修改；目標已存在且內容不同時整個遷移停止，不寫入任何檔案。

```bash
python document/conflict/scripts/migrate/migrate_homography_config.py --dry-run   # 只列出會產生的檔案
python document/conflict/scripts/migrate/migrate_homography_config.py             # 正式寫入
# --matrices-dir、--npy-checkpoints-dir、--checkpoints-dir、--camera-dir：改用其他來源或目標資料夾
```

## 設定參考（Configuration）

| 設定檔／參數 | 預設值 | 用途 |
|---|---|---|
| `config/collision/collision_detect.yaml` | — | stage1 + stage3 TTC／PET 情境 |
| `config/collision/conflict_analysis.yaml` | — | 同上，加 `conflict_analysis:` 區塊 |
| `collision.homography_camera_dir` | `config/homography` | 鏡頭鍵 Homography 設定資料夾 |
| `collision.max_ttc_frames` | `30` | TTC 模擬時間上限（幀數） |
| `collision.iou_threshold` | `0.8` | 判定碰撞的 IoU 門檻 |
| `collision.lookback_sec` | `3.0` | PET 允許比對的最大時間差（秒） |
| `collision.overlap_threshold` | `30.0` | PET 距離門檻（像素尺度，尚未以實際資料驗證） |
| `conflict_analysis.enabled` | 沒有區塊時關閉 | 開啟衝突指標 |
| `conflict_analysis.min_fps_for_acceleration` | `10` | fps 低於此值時不計算加速度類指標（MTTC、DR、MaxD、DRAC 超限、CI） |
| `conflict_analysis.event_threshold_s` | `2.5` | TTC 或 MTTC 低於此值的幀才構成事件（秒） |
| `conflict_analysis.bev_video` | 關閉 | 鳥瞰影片；區塊寫法可調 `max_side_px`、`tail_s` |
| `conflict_analysis.bev_video.background` | `satellite` | 鳥瞰影片與盲區的底圖；`plain` 改用與衛星圖同尺寸的純色底圖，不需衛星圖檔，可公開 |
| `conflict_analysis.blind_area` | 關閉 | 盲區分析；區塊寫法可調 `occluder_classes` |
| `counting.enabled` | 沒有區塊時關閉 | 計數線流量 |
| `config/homography/<camera>.yaml` | — | `matrix_tag`、`satellite`、`latlon`、`scale_check`、`camera_view_point` 等 |
| `config/homography_checkpoints/<camera>.yaml` | — | 驗證用 check points（`cctv_points`、`sat_points`） |
| `config/roi/<camera>.yaml` | 無檔案時整張影像 | 關注區域 |
| `config/counting_lines/<camera>.yaml` | 無檔案時不計數 | 計數線 |
| `ACCEPTANCE_RMSE_M`（`acceptance_check.py` 內常數） | `None` | 驗收誤差門檻，待定 |
| `GOOGLE_MAPS_API_KEY`、`GOOGLE_MAPS_DEMO_API_KEY` | — | 環境變數或 repo 根目錄 `.env` |

完整欄位說明見 [config-reference.md](../project/config-reference.md)。

## 疑難排解（Troubleshooting）

- **讀到舊的 `config/homography_points/<seq>.yaml` 時報錯** — 這個以序列為鍵的格式不再讀取；改用 `config/homography/<camera>.yaml`，`collision.homography_points_dir` 也要改成 `homography_camera_dir`。
- **`matrix_tag` 指向的矩陣不存在時報錯** — 確認 `models/homography/matrices/H_<matrix_tag>.npy` 存在，或修正鏡頭設定的 `matrix_tag`。
- **衝突指標被略過（`no_meters_per_pixel`）或事件仍是像素單位** — 只有同時有衛星矩陣（`matrix_tag`）、`satellite`、`latlon`、`scale_check: passed` 且沒有 `needs_recalibration` 時才換算公尺，沒有預設比例可退回；依步驟 1、2 補齊。
- **沒有 MTTC、DR、MaxD、DRAC 超限、CI 等加速度類指標** — 序列 fps 低於 `min_fps_for_acceleration`（預設 10）時會略過；C000025 約 5 fps，所以只有速度類指標。
- **需要 Google 金鑰** — 金鑰從環境變數或 `.env` 讀取，工具不會印出；不要把金鑰寫進指令、log 或文件。

細部規則見 [guide.md](guide.md)，歷史紀錄見 [reports/](reports/)。
