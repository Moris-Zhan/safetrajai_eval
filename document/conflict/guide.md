# 衝突分析（stage3）主題指南

本文件合併 ROI、計數線、鳥瞰影片、盲區分析與 Homography 驗收 spec 的說明；操作流程見 [HOW-to-USE.md](HOW-to-USE.md)，歷史紀錄見 [reports/](reports/)。

## ROI（關注區域）

（原 roi-guide.md）

### 1. 檔案格式：`config/roi/<camera>.yaml`

```yaml
camera: C000025
image_size: [640, 480]        # 必須與影片解析度一致，否則報錯（不會自動縮放）
polygon:                      # 像素座標，順序為左上→右上→右下→左下
  - [210, 90]
  - [580, 100]
  - [640, 320]
  - [0,   280]
```

- 鏡頭編號取自序列名稱第一個空白之前的字串（例如 `C000025 中華三路 民生二路(東北角)...` → `C000025`）。
- 沒有對應檔案時，以整張影像當作 ROI，並印出提示。
- 解析函式在 `safetrajai/roi.py`，stage1 繪製、stage2、stage3 與 Re-ID 裁切都用同一份。

### 2. 手動畫 ROI（完整步驟）

伺服器沒有圖形介面，所以改成輸出單檔 HTML，在自己電腦的瀏覽器上點選多邊形。整個流程是：**產生點選頁 → 在本機開啟 → 點出頂點 → 下載 YAML → 放回 `config/roi/` → 驗證**。

#### 步驟 1：產生點選頁

```bash
python document/tools/scripts/picker/make_roi_picker.py --camera C000054
python document/tools/scripts/picker/make_roi_picker.py --camera C000054 --out-dir runs/tools/roi_picker
```

- 程式從 `dataset/raw/videos/<camera>/` 第一支影片取首幀，以 base64 內嵌成單一 HTML 檔。
- 輸出到 `runs/tools/roi_picker/<camera>.html`（gitignore，CCTV 畫面不會進 git）。
- 頁面不需要網路，也不會上傳任何東西。

#### 步驟 2：在本機開啟網頁（三選一）

**方式 A：VS Code（最簡單）**
在 VS Code 的檔案總管找到 `runs/tools/roi_picker/`，對 HTML 檔按右鍵選 **Download...**，下載到本機後用瀏覽器打開。

**方式 B：scp 複製到本機**

```bash
scp "<user>@<server>:/mnt/moris/Dcoker_Project/Project/safetrajai_eval/runs/tools/roi_picker/*.html" .
```

**方式 C：在伺服器開臨時 HTTP 服務，再透過轉發的連接埠開啟**

```bash
cd runs/tools/roi_picker && python -m http.server 8765 --bind 127.0.0.1
```

- 用 VS Code Remote-SSH 時，它會自動轉發連接埠；否則在本機執行 `ssh -L 8765:127.0.0.1:8765 <server>`。
- 在瀏覽器開 `http://localhost:8765/C000054.html`。
- 用完按 Ctrl+C 停掉服務。

#### 步驟 3：在頁面上畫 ROI

1. 在畫面上**依序點出多邊形頂點**，建議順時針。座標會自動換算成原始影像的像素。
2. 點錯了可以按 **「復原上一點」**；想整個重畫就按 **「清除重畫」**。
3. 頁面下方會即時顯示 YAML（`camera`、`image_size`、`polygon`）。
4. 畫好後按 **「複製 YAML」** 或 **「下載 <camera>.yaml」**。

範圍的建議：框出路面上想分析或蒐集的區域，排除畫面邊緣、遠處的小目標，以及浮水印或時間戳的位置。框中心點落在 ROI 外的偵測，會被 stage3 與 Re-ID 裁切略過，在 stage2 則當作忽略區域處理。

#### 步驟 4：把 YAML 放回專案

放在 **`config/roi/`**，檔名維持 `<camera>.yaml`（例如 `C000054.yaml`）。程式以鏡頭編號找檔案，檔名不對就會找不到。

- VS Code：把檔案拖到檔案總管的 `config/roi/` 上就會上傳。
- scp：

  ```bash
  scp C000043.yaml C000054.yaml "<user>@<server>:/mnt/moris/Dcoker_Project/Project/safetrajai_eval/config/roi/"
  ```

- 不要覆蓋既有的 `C000025.yaml`（評估鏡頭）。

#### 步驟 5：驗證尺寸

對該鏡頭的一支影片解析 ROI；`image_size` 與影片解析度不符時會報錯：

```bash
python - <<'EOF'
from pathlib import Path
import cv2
from safetrajai.roi import resolve_roi
for cam in ["C000011", "C000012", "C000033", "C000043", "C000048", "C000054", "C000056", "C000085", "C000256"]:
    video = sorted(Path(f"dataset/raw/videos/{cam}").iterdir())[0]
    cap = cv2.VideoCapture(str(video))
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    cap.release()
    print(cam, size, resolve_roi(video.stem, size).shape)
EOF
```

#### 目前狀態（2026-09-24）

| 鏡頭 | ROI | 備註 |
|---|---|---|
| C000025 | 有 | 評估鏡頭 |
| C000043 | 有 704×480 | 來源鏡頭 |
| C000054 | 有 1280×720 | 來源鏡頭（31 支影片，佔來源影片總時數約 83%） |
| C000085 | 有 704×480 | 來源鏡頭 |
| C000011 | 有 704×480 | 來源鏡頭（2026-09-24 新增，約 10 分鐘） |
| C000012 | 有 1280×720 | 來源鏡頭（新增） |
| C000033 | 有 1280×720 | 來源鏡頭（新增） |
| C000048 | 有 1280×720 | 來源鏡頭（新增） |
| C000056 | 有 704×480 | 來源鏡頭（新增） |
| C000256 | 有 1280×720 | 來源鏡頭（新增） |
| C000026 | 不畫 | 與評估鏡頭 C000025 同一路口，影片歸位但不列入 `reid_sources` |

## 計數線流量統計（`counting:`）

（原 counting-guide.md）

stage3 的選用功能：統計車輛、機車、行人等穿越指定線段的數量與方向。**預設關閉**；沒有 `counting:` 區塊或沒有該鏡頭的計數線檔時，既有輸出完全不變。

### 1. 畫計數線

```bash
python document/tools/scripts/picker/make_picker.py --camera C000025 --mode counting-lines
```

在瀏覽器的 CCTV 首幀每兩點畫一條線，可命名（可省略，預設 `line_1`、`line_2`…），頁面用黃色箭頭標示 forward、白色箭頭標示 backward 的穿越方向（畫反了兩個箭頭會互換位置）；複製或下載 YAML，存成 `config/counting_lines/<camera>.yaml`（步驟見 [`document/tools/guide.md`](../tools/guide.md#網頁選點器make_pickerpy)）：

```yaml
camera: C000025
image_size: [640, 480]       # 必須與影片解析度一致，否則報錯（不縮放）
lines:
  - name: north_gate         # 名稱不可空白或重複
    points: [[120, 300], [480, 310]]   # 畫線順序 p1 → p2
    forward_label: southbound          # 可省略：預設由程式依線的方向自動判斷（見下）
    backward_label: northbound         # 可省略
```

### 2. 開啟

在情境 config 加上頂層區塊（例如複製 `config/collision/collision_detect.yaml` 另存新檔後加入）：

```yaml
counting:
  enabled: true
```

執行 `python track_eval.py --config <你的 config>`（需 `stages.run_stage3: true`）。

### 3. 規則

- **座標空間**：CCTV 像素座標，不依賴 Homography，所有鏡頭都可用。
- **判定點**：框底邊中點（接地點）；stage1 軌跡不依 ROI 過濾，所以 ROI 外的穿越也會計入。
- **方向**：依畫線順序。沿 p1→p2 看（影像座標，y 向下），從左側穿越到右側為 forward，反向為 backward。例：`(120,300)→(480,310)` 由上往下穿越是 forward（southbound）。
- **穿越條件**：同一軌跡相鄰兩個取樣點分在線的兩側，且路徑與線段本身相交（只經過延長線不算）。幀號缺口不特別處理。
- **去重**：軌跡鍵為 `(class, track_id)`；同一軌跡對同一條線同一方向只計一次，來回各算一次，所以在線上抖動不會重複計數。

#### 畫線順序與四個方向

方向由**畫線順序**決定：從第一點 p1 畫到第二點 p2，面向 p2 站在線上看畫面，從你的**左側穿越到右側**算 forward，反過來算 backward。`forward_label`／`backward_label` 就是你替這兩個方向取的名字。

| 畫法 | forward | backward |
|---|---|---|
| 水平線，由左畫到右 | 由上往下（畫面往下） | 由下往上 |
| 水平線，由右畫到左 | 由下往上 | 由上往下 |
| 垂直線，由上畫到下 | 由右往左 | 由左往右 |
| 垂直線，由下畫到上 | 由左往右 | 由右往左 |

斜線同一個規則。要讓某個方向剛好是 forward，就先決定好行進方向再決定線要從哪一端畫起；畫反了不會出錯，只是 forward 與 backward 的數字（與標籤）互換。

#### 方向標籤自動判斷

頁面只負責畫線；`forward`／`backward` 的標籤由程式在執行時依線的方向決定，不寫進 YAML：

- **有 Homography 的鏡頭**：把方向換到衛星圖（上方為北），標籤為 8 個羅盤方向：`northbound`、`northeastbound`、`eastbound`、`southeastbound`、`southbound`、`southwestbound`、`westbound`、`northwestbound`。
- **沒有 Homography 的鏡頭**：退回畫面方向：`up`、`up_right`、`right`、`down_right`、`down`、`down_left`、`left`、`up_left`。之後補上 Homography，標籤會自動升級成羅盤方向，不必重畫。
- 標籤描述的是**車輛在該方向穿越時的行進方向**（水平線由左畫到右、畫面上方為北時，forward 是 `southbound`）。
- 在 YAML 手寫 `forward_label`／`backward_label` 仍然有效並優先；兩個方向各自判斷，只寫一個時另一個仍自動推得。
- `summary.json` 每條線記錄 `label_source`（`manual`／`compass`／`screen`），看得出標籤怎麼來的。
- 鳥瞰影片的計數面板使用 OpenCV 內建字型，**畫不出中文**，所以自動標籤一律是英文；手寫中文標籤只會出現在 `counts.csv`／`summary.json`，影片面板會變成問號。

### 4. 輸出：`collision_output/<seq>/counting/`

| 檔案 | 內容 |
|---|---|
| `counts.csv` | 每次穿越一列：`frame,time_s,line,direction,label,class,track_id,cumulative`；`cumulative` 是該線、該方向、該類別到此為止的累計數（累計曲線即時間序列），`time_s = frame / fps` |
| `summary.json` | 各線各方向各類別的總數（含 `all`）、使用的線、`limitations`；沒有計數線檔的序列只有 `skipped_reason: no_counting_lines` |

### 5. 限制

- ID 切換會讓同一物體重複計數，漏追蹤則少計；數字只當技術訊號，不是正式流量。
- 計數線在 ROI 外的穿越也會計入。

## 鳥瞰影片（`conflict_analysis.bev_video`）

（原 bev-video-guide.md）

衝突指標分析的選用輸出：把軌跡畫在衛星圖上，產生 `collision_output/<seq>/conflict/bev.mp4`。**預設關閉**；關閉時既有輸出（含 `summary.json` 的 `params`）逐位元不變。

### 1. 開啟

在已有 `conflict_analysis:` 的情境 config（例如 `config/collision/conflict_analysis.yaml`）加入：

```yaml
conflict_analysis:
  enabled: true
  bev_video: true            # 簡寫；或用下面的區塊寫法調整
  # bev_video:
  #   enabled: true
  #   max_side_px: 960       # 影片長邊上限（像素）；只縮小，不放大
  #   tail_s: 3.0            # 尾跡長度（秒）；實際幀數 = round(tail_s × fps)
  #   background: satellite  # 底圖：satellite（衛星圖）或 plain（同尺寸純色，不需衛星圖檔）
```

未知欄位會報錯。需 `stages.run_stage3: true`。

### 2. 適用鏡頭

與衝突指標相同：需要 Homography 與公尺換算（`meters_per_pixel()` 可用）以及衛星底圖，目前是 C000025、C000043、C000054、C000085。鏡頭不適用時整個衝突分析被略過（`summary.json` 的 `skipped_reason` 為 `no_homography`／`no_meters_per_pixel`），不產生影片，也不退回像素；找不到衛星底圖時 `summary.json` 的 `bev_video` 記錄 `written: false` 與 `skipped_reason: no_satellite_image`。

### 3. 畫面內容

- 底圖：衛星圖，依 `max_side_px` 縮小，長寬取偶數（H.264 需要）。`background: plain` 時改用深灰純色底圖，尺寸取攝影機設定 `satellite` 的 `size × scale`，疊加座標不變，不讀衛星圖檔；衛星圖含第三方版權與標誌，對外公開的畫面請用 `plain`。攝影機設定沒有 `satellite` 欄位時仍記為 `no_satellite_image`。盲區分析使用同一個底圖設定。
- 軌跡：依類別上色的尾跡、軌跡 ID 與速度（km/h）；畫面左上為類別圖例（深色底）。
- 衝突事件：事件開始到結束的幀，在配對的兩個物體之間畫紅色連線。
- 計數線（同時開啟 `counting:` 且該鏡頭有計數線檔時）：黃色線段；右上角面板顯示各線各方向的累計數。`counting:` 關閉時畫面不含這些元素。
- 盲區（同時開啟 `blind_area` 且鏡頭有 `camera_view_point` 時）：ROI 內被遮住的區域壓暗，並以白色圓點標出相機視點；說明見 [盲區分析](guide.md#盲區分析conflict_analysisblind_area)。
- 時間範圍：從第一個到最後一個有軌跡的幀。

### 4. 限制

- 影片幀率固定為 5 fps（沿用既有 `VideoWriterWithFfmpeg` 行為），已記在 `summary.json` 的 `limitations`（`bev_video_fps`）；原始 fps 較高的序列會被視為慢動作。
- OpenCV 內建字型不支援中文，面板與圖例只用英文（標籤為 `northbound` 等程式自動判斷的名稱）。
- 速度標籤預設放在點的右上方；與已放好的標籤重疊時會上下錯開（最多 6 個文字高度），仍然太密集時會維持預設位置，標籤可能互相遮住。
- 投影誤差在畫面遠端最大，軌跡位置只當技術訊號。

## 盲區分析（`conflict_analysis.blind_area`）

（原 blind-area-guide.md）

衝突指標分析的選用輸出：估計「從相機看過去，被大型車輛擋住的地面」佔關注區域（ROI）的比例，逐幀輸出。**預設關閉**；關閉時既有輸出（含 `summary.json` 的 `params`）逐位元不變。

### 1. 取得相機位置（`camera_view_point`）

盲區需要相機在衛星圖上的位置：

```bash
python document/tools/scripts/picker/make_picker.py --camera C000025 --mode camera-position
```

在網頁的衛星圖上點出相機所在位置（只需一個點，再點一次會取代），複製產生的一行，貼進 `config/homography/<camera>.yaml`：

```yaml
camera_view_point: [412, 530]     # 衛星圖像素座標（與 Homography 轉換後的座標同一個空間）
```

操作步驟見 [`document/tools/guide.md`](../tools/guide.md#網頁選點器make_pickerpy)。

### 2. 開啟

```yaml
conflict_analysis:
  enabled: true
  blind_area: true                 # 簡寫；或用區塊調整遮蔽類別
  # blind_area:
  #   enabled: true
  #   occluder_classes: [car, small_truck, bus, truck]   # 預設；不含 person、scooter
  # object_width_m: {person: 0.5, car: 1.8, scooter: 0.8, small_truck: 2.0, bus: 2.5, truck: 2.5}
```

需 `stages.run_stage3: true`。與鳥瞰影片同時開啟（`bev_video`）時，影片會疊上盲區（見 [鳥瞰影片](guide.md#鳥瞰影片conflict_analysisbev_video)）。

### 3. 適用鏡頭與略過原因

和衝突指標相同，需要 Homography 與公尺換算（目前 C000025、C000043、C000054、C000085）；再加上 `camera_view_point` 與衛星底圖。不符合時不輸出 `blind_area.csv`，原因寫在 `summary.json` 的 `blind_area.skipped_reason`：

| `skipped_reason` | 意思 |
|---|---|
| `no_camera_view_point` | 鏡頭設定沒有 `camera_view_point` |
| `no_satellite_image` | 找不到衛星底圖 |

鏡頭沒有 Homography 或 m/px 時，整個衝突分析被略過（`summary.json` 頂層的 `skipped_reason`），也就沒有盲區。

### 4. 幾何假設

- **遮蔽物**：車輛視為矩形。中心是框底邊中點投影到衛星圖座標；長度取 `object_length_m`，寬度取 `object_width_m`；朝向是平滑後的速度方向。
- **朝向**：速度低於 `min_speed_mps` 時沿用前一個有效朝向（幀間斷超過 `max_gap_frames` 會把軌跡分成新的一段，朝向不跨段沿用）；軌跡或分段最前面還沒有朝向的幀，該車該幀不計；整條軌跡都沒動過的車不計。數量見 `summary.json` 的 `occluders_without_heading`、`frames_without_heading`。
- **遮蔽物來源**：全部軌跡（不依 ROI 過濾），因為 ROI 外的大車也會把陰影投進 ROI；面積只算 ROI 內。
- **陰影**：從視點看過去，矩形後方、兩條輪廓射線之間的區域，不含車體本身；多個陰影重疊的部分只算一次，站在別人陰影裡的車仍算盲區。
- **視點在車體內或邊上**：該車該幀不產生陰影，次數記在 `viewpoint_inside_skips`。
- **面積計算**：不用多邊形運算套件，在衛星圖像素網格上光柵化後數像素，每條邊約有半個像素的誤差（面積偏大幾個百分點）。

### 5. 輸出

`collision_output/<seq>/conflict/blind_area.csv`，每個影格一列（從第一個到最後一個有軌跡的幀）：

| 欄位 | 意思 |
|---|---|
| `frame`、`time_s` | 幀號、`frame / fps` |
| `num_occluders` | 當幀有產生陰影的遮蔽物數 |
| `blind_area_m2` | ROI 內的盲區面積（平方公尺） |
| `roi_area_m2` | ROI 面積（平方公尺） |
| `blind_ratio` | `blind_area_m2 / roi_area_m2` |

盲區成功輸出時，`conflict_events.csv`／`.json` 另外多一欄 `mean_blind_ratio`：事件從開始幀到結束幀（含）的 `blind_ratio` 平均（沒有對應幀時，CSV 為 `nan`、JSON 為 `null`）。盲區關閉或被略過時沒有這一欄，事件檔與原來完全相同。

`summary.json` 的 `blind_area` 區塊記錄視點、遮蔽類別、影格數、平均與最大比例及上述略過次數。

### 6. 限制

- **視為 2D**：車輛沒有高度，所以會高估盲區（真實車輛只遮住視線高度以下的範圍；相機越低、車越高，陰影越接近真實）。已寫入 `limitations`（`blind_area_2d`）。
- 結果受視點位置與朝向誤差影響；Homography 在畫面遠端誤差最大。
- 比例只當技術訊號，不是安全結論。`mean_blind_ratio` 同樣受 2D 高估影響，只能和同一鏡頭的其他事件做相對比較，不能當作「事件發生時真的被遮住」的證據。

## Homography 驗收 spec（`training_eval_audit.md` 補強優先順序 #4）

（原 homography-acceptance-spec.md）

日期：2026-11-11。

### 背景

`utils/modules/safetrajai/collision/homography/validation.py` 的 `validate_camera()` 目前「驗證」的定義只檢查獨立 check points 數量是否 ≥ `MIN_CHECKPOINTS`（4），完全沒有誤差大小的門檻。這個弱點在 2026-11-11 的調查中被實際資料印證：`C000054` 雖然點數足夠被標成 `validated=True`，但真實誤差（因點位順序記反）高達 51.6m，修正後才是合理的 2.64m（見 `document/conflict/reports/checkpoint_validation_2026-11-11.md`）。

這份文件記錄「正式化成驗收 spec」的第一步：**結構先搭好，門檻留待定**。使用者 2026-11-11 明確決定誤差門檻先不定案，等累積更多鏡頭的實測資料後再決定；但「有沒有一個可重複執行、會印出判定結果的 spec」不需要等門檻數字才能動工。

### 做法

新增 `document/conflict/scripts/homography/acceptance_check.py`，做法仿照 `document/reid/scripts/train/acceptance_grid.py` 的 `summarize`：讀取 `validate_homography.py` 既有輸出的 `models/homography/validation_output/summary.csv`，套用門檻判定，輸出 CSV＋Markdown 報表（`--out` 指定輸出路徑前綴，同時寫 `.csv` 與 `.md`）。

**刻意不改動 `validate_homography.py`／`validate_camera()` 本身**：這份 spec 是獨立的下游報表工具，不碰現有的 `validated` 欄位語意，避免連動影響 golden 比對的既有輸出（golden 基準的 `homography` 類別目前逐位元比對，改動驗證邏輯本身會需要重建基準，超出這次「先搭結構」的範圍）。

#### 判定邏輯（`verdict()`）

| 條件 | 判定 |
|---|---|
| `summary.csv` 裡沒有這支鏡頭（沒有矩陣） | `no_matrix` |
| `check_N` 是空值 | `no_checkpoints` |
| `check_N` < `MIN_CHECKPOINTS`（4） | `too_few_checkpoints` |
| 沒有 `check_dist_rmse_m`（`m_per_pixel` 不可用） | `no_meters_per_pixel` |
| 點數與公尺換算都可用，但 `ACCEPTANCE_RMSE_M` 是 `None` | `threshold_tbd` |
| 門檻已設定，`rmse_m ≤ ACCEPTANCE_RMSE_M` | `pass` |
| 門檻已設定，`rmse_m > ACCEPTANCE_RMSE_M` | `fail` |

`ACCEPTANCE_RMSE_M` 目前是 `None`（腳本內常數，有清楚註解說明原因）。之後決定門檻時，只需要把這個常數改成實際數值，不需要改動其他邏輯或報表格式。

#### 範圍

只涵蓋 `conflict_analysis` 實際依賴 `meters_per_pixel()` 的 4 支鏡頭：C000025、C000043、C000054、C000085（見 CLAUDE.md「衝突指標分析」一節）。其餘有矩陣但不在這 4 支鏡頭內的路口（例如 C000297）跟衝突指標的可信度無關，不在這份驗收 spec 範圍內。

### 目前的驗收報表（2026-11-11，首次執行）

執行 `python document/conflict/scripts/homography/acceptance_check.py --out document/conflict/acceptance_report` 產生，數據與 `checkpoint_validation_2026-11-11.md` 記錄的一致：

| 鏡頭 | check_N | RMSE (m) | 判定 |
|---|---|---|---|
| C000025 | 2 | 4.46 | too_few_checkpoints |
| C000043 | 3 | 9.95 | too_few_checkpoints |
| C000054 | 4 | 2.64 | threshold_tbd |
| C000085 | 6 | 20.22 | threshold_tbd |

原始報表檔案：`document/conflict/reports/homography_acceptance_report.csv`、`document/conflict/reports/homography_acceptance_report.md`（每次重跑 `acceptance_check.py` 都會覆寫，反映當下的 `summary.csv`）。

### 尚未解決

- **誤差門檻本身未定案**：這是刻意的，等累積更多實測資料（更多鏡頭、更多 check points）後再由使用者決定，不是這次的遺漏。
- **C000025／C000043 的 `too_few_checkpoints`**：需要再補點才能跨過 `MIN_CHECKPOINTS=4`，但 2026-11-11 的決定是「現有資料先夠用，不為了湊資料而回頭收集」，留待之後有需要時再處理。
- **spec 本身只到「讀報表、套門檻、出判定」這一層**，尚未決定門檻定案後是否要把這個判定接回 CI 或 pipeline（例如讓 golden 比對或 PR 檢查自動擋下不合格的鏡頭設定變更），這部分留給門檻定案之後再評估。
