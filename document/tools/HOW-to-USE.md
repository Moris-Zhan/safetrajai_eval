# 工具（Tools）：How to Use

這個任務收錄兩類輔助工具：網頁選點器（picker），用來在沒有圖形介面的伺服器上，為鏡頭點選 homography 對應點、驗證點、計數線、相機位置與 ROI；以及 GT／追蹤結果疊圖影片（overlay video），用來在序列影片上檢查標註。
選點器輸出單檔離線 HTML 到 `runs/tools/picker/`（ROI 為 `runs/tools/roi_picker/`），頁面產生 YAML 供複製或下載，工具不會修改任何 config。
疊圖工具讀取 `--trackeval_root` 序列目錄與來源影片，輸出 `.mp4` 到 `--output_video`（預設 `./runs/gt_viz/C000025_gt.mp4`）。

---

## 目錄

1. [快速開始（Quick start）](#快速開始quick-start)
2. [流程總覽](#流程總覽)
3. [產生離線選點頁](#產生離線選點頁)
4. [產生 ROI 離線點選頁](#產生-roi-離線點選頁)
5. [部署成網頁服務](#部署成網頁服務)
6. [背景啟動網頁服務](#背景啟動網頁服務)
7. [在序列影片上疊 GT](#在序列影片上疊-gt)
8. [疊上每類一檔的標註](#疊上每類一檔的標註)
9. [設定參考（Configuration）](#設定參考configuration)
10. [疑難排解（Troubleshooting）](#疑難排解troubleshooting)

---

## 快速開始（Quick start）

> **前置條件**：在 repo 根目錄執行，使用 `track_eval` 環境的 Python；`homography`、`checkpoints`、`camera-position` 模式需要衛星圖已在 `models/homography/satellite_images/`。

```bash
python document/tools/scripts/picker/make_picker.py --camera C000054 --mode homography   # 產生 runs/tools/picker/ 下的離線 HTML
# 在本機瀏覽器開啟 HTML、點選，複製或下載 YAML，自行貼進 config/homography/C000054.yaml
bash document/tools/scripts/picker/start_picker_service.sh                               # 或改用網頁服務，從遠端瀏覽器開啟
```

## 流程總覽

| 步驟 | 指令 | 輸入 | 輸出 | 下一步 |
|---|---|---|---|---|
| 1 | `make_picker.py` | 鏡頭編號、CCTV 首幀、衛星圖 | `runs/tools/picker/` 離線 HTML，頁面產生 YAML | 把 YAML 放進 `config/homography/`、`config/homography_checkpoints/` 或 `config/counting_lines/` |
| 2 | `make_roi_picker.py` | 鏡頭編號、`dataset/raw/videos/<camera>/` 首幀 | `runs/tools/roi_picker/<camera>.html` | 把 YAML 存成 `config/roi/<camera>.yaml` |
| 3 | `serve_picker.py` | 存取權杖 | 網頁服務（預設 `0.0.0.0:8765`） | 瀏覽器開啟帶權杖的網址點選 |
| 4 | `start_picker_service.sh` | `PICKER_PORT`、`PICKER_LOG` | 背景執行的 `serve_picker.py`、日誌 | 從日誌第一行取得網址 |
| 5 | `visualize_gt_on_video.py` | `--trackeval_root`（`gt/gt.txt`、`seqinfo.ini`）、來源影片 | 疊上 GT 的 `.mp4` | 人工檢查標註 |
| 6 | `visualize_gt_on_class_video.py` | `--trackeval_root`（`trackers/mot_challenge/<benchmark>-<split>/YOLO11x__<class>/data/<seq>.txt`）、來源影片 | 合併各類標註的 `.mp4` | 檢查 ID switch 與跨類別誤配 |

## 產生離線選點頁

依 `--mode` 產生單檔 HTML（影像以 base64 內嵌），在本機瀏覽器點選後頁面即時產生 YAML。四種模式的點選方式與 YAML 去處見 [guide.md](guide.md#模式)。

```bash
python document/tools/scripts/picker/make_picker.py --camera C000054 --mode homography          # --mode: homography|checkpoints|counting-lines|camera-position
python document/tools/scripts/picker/make_picker.py --camera C000025 --mode counting-lines --out-dir runs/tools/picker   # --out-dir 預設 runs/tools/picker/
```

> **注意**：工具不會修改任何 config，產生的 YAML 要自己放回對應位置。

## 產生 ROI 離線點選頁

從 `dataset/raw/videos/<camera>/` 第一支影片取首幀，產生多邊形點選頁，頁面產生 `config/roi/<camera>.yaml` 的內容。完整步驟見 [ROI 教學](../conflict/guide.md#roi關注區域) 第 2 節。

```bash
python document/tools/scripts/picker/make_roi_picker.py --camera C000054                                 # 輸出 runs/tools/roi_picker/C000054.html
python document/tools/scripts/picker/make_roi_picker.py --camera C000054 --out-dir runs/tools/roi_picker # --out-dir 指定輸出目錄
```

## 部署成網頁服務

把選點器部署成網頁服務，頁面在點選時才產生，影像不離開這台主機。啟動時印出 `http://<主機>:<連接埠>/?token=<權杖>`，開啟一次後瀏覽器以 cookie 記住。

```bash
python document/tools/scripts/picker/serve_picker.py                                # 預設 0.0.0.0:8765
python document/tools/scripts/picker/serve_picker.py --port 9000 --host 127.0.0.1   # --host 127.0.0.1 只開本機，配合 SSH 通道或 kubectl port-forward
python document/tools/scripts/picker/serve_picker.py --token <權杖>                  # --token 指定權杖（也可用環境變數 PICKER_TOKEN）
```

> **注意**：服務是純 HTTP，沒有加密，只在信任的網路（內網、VPN、SSH 通道或 `kubectl port-forward`）使用，不要直接暴露到公開網路。服務不會寫入任何設定檔。

## 背景啟動網頁服務

以 `conda run -n track_eval` 在背景啟動 `serve_picker.py`。只需執行一次：該連接埠已有服務回應時，再次執行什麼都不做（印出 `picker service already running on port <port>`）。

```bash
bash document/tools/scripts/picker/start_picker_service.sh                      # 背景啟動，預設連接埠 8765
PICKER_PORT=9000 bash document/tools/scripts/picker/start_picker_service.sh     # PICKER_PORT 改連接埠；PICKER_LOG 改日誌路徑
```

> **注意**：日誌第一行含帶權杖的網址。服務是普通的背景行程，pod 重啟後要再執行一次。

## 在序列影片上疊 GT

讀取 `trackeval_root/gt/gt.txt`（MOT 格式，7 或 8 欄，第 7 欄為 class_id）與 `seqinfo.ini`，把 GT bbox、track_id 與類別畫在來源影片上。

```bash
python document/tools/scripts/visualization/visualize_gt_on_video.py \
  --trackeval_root dataset/track/cctv_all8_v1/sequences/C000025_20251209145630_15s_1 \
  --video_path dataset/track/cctv_all8_v1/sources/videos/C000025_20251209145630_15s_1.mp4 \
  --output_video runs/gt_viz/C000025_gt.mp4 \
  --class_names 0:person 1:car 2:scooter 3:bus 4:truck 5:small_truck \
  --show_class_filter person car        # 只畫這兩類；--video_path 可省略（自動偵測）
```

常用選項：`--color_by {class,id}`、`--no_id`、`--no_class`、`--show_conf`、`--no_legend`、`--bbox_alpha 0~1`（0 = 只畫框線）、`--max_frames N`（除錯用）。

## 疊上每類一檔的標註

與上一步介面相同，但讀取 `trackeval_root/trackers/mot_challenge/<benchmark>-<split>/YOLO11x__<class>/data/<seq>.txt`（每類一檔、無 class_id 欄，類別由資料夾名稱推出），合併畫在同一支影片上。

```bash
python document/tools/scripts/visualization/visualize_gt_on_class_video.py \
  --trackeval_root <序列根目錄> \
  --video_path <來源影片.mp4> \
  --output_video runs/gt_viz/C000025_gt.mp4 \
  --show_class_filter person car        # 只顯示這兩類
```

## 設定參考（Configuration）

| 設定檔／參數 | 預設值 | 用途 |
|---|---|---|
| `make_picker.py --out-dir` | `runs/tools/picker/` | 選點頁輸出目錄 |
| `make_roi_picker.py --out-dir` | `runs/tools/roi_picker/` | ROI 點選頁輸出目錄 |
| `config/homography/<camera>.yaml` | — | 決定衛星圖檔名；`cctv_points`／`map_points`、`camera_view_point` 貼回此處 |
| `serve_picker.py --host`／`--port` | `0.0.0.0`／`8765` | 服務監聽位址與連接埠 |
| `serve_picker.py --token`、`PICKER_TOKEN` | 讀 `runs/tools/picker/server_token`（首次啟動隨機產生，權限 600） | 存取權杖 |
| `PICKER_PORT` | `8765` | `start_picker_service.sh` 的連接埠 |
| `PICKER_LOG` | `runs/picker/server.log`（腳本程式碼的值；腳本註解與 guide.md 寫的是 `runs/tools/picker/server.log`） | `start_picker_service.sh` 的日誌路徑 |
| `--trackeval_root` | `dataset/track/cctv_all8_v1/sequences/C000025_20251209145630_15s_1` | 疊圖工具的序列根目錄 |
| `--video_path` | `dataset/track/cctv_all8_v1/sources/videos/C000025_20251209145630_15s_1.mp4` | 來源影片 |
| `--output_video` | `./runs/gt_viz/C000025_gt.mp4` | 輸出影片 |
| `--color_by`／`--bbox_alpha` | `class`／`0.0` | bbox 顏色依據與填色透明度 |

## 疑難排解（Troubleshooting）

- **找不到衛星圖** — 錯誤訊息會提示用 `document/conflict/scripts/homography/download_satellite.py` 下載到 `models/homography/satellite_images/`。
- **貼上的 homography 點沒有生效** — 該鏡頭已指定 `matrix_tag` 時查找順序是先 `matrix_tag`、再人工對應點，要移除 `matrix_tag` 才會生效。
- **成對模式點了沒反應** — 必須先點左圖、再點右圖，點錯邊會被忽略。
- **網頁服務回 401** — 沒有權杖或權杖錯誤；用日誌或啟動訊息中帶 `?token=<權杖>` 的網址開啟一次。
- **pod 重啟後服務不見** — 服務是普通背景行程，重新執行 `start_picker_service.sh`。

細部規則見 [guide.md](guide.md)，ROI 流程見 [ROI 教學](../conflict/guide.md#roi關注區域)。
