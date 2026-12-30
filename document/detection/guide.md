# 偵測資料標註與 CVAT 操作指南

本文件合併原 `labeling-guide.md`（類別邊界與標註規則）與 `cvat-operations.md`（CVAT 部署、啟停與覆核腳本）。資料集製作規則見 [`dataset-build-rules.md`](dataset-build-rules.md)，指令流程見 [`HOW-to-USE.md`](HOW-to-USE.md)。

- [偵測標註規則（類別邊界）](#偵測標註規則類別邊界)
- [CVAT 操作手冊（偵測資料集覆核用）](#cvat-操作手冊偵測資料集覆核用)

## 偵測標註規則（類別邊界）

（原 labeling-guide.md）

狀態：**第 4 節全部確認**（2026-11-18）。第 1、2、5 項由使用者在稽核頁面的逐題裁決中確認，第 3、4、6～10 項由使用者在規則確認中同意建議；規則已移入第 1、2 節。第 3 節（人工 GT 內部不一致）仍依共識採多數標法，尚未逐項確認。

用途：pilot_v1 偵測微調訓練資料的人工覆核依據。訓練資料的類別要對齊評估資料集的人工 GT，因為人工 GT 內容不可修改。

### 規則來源

規則由評估資料集 `cctv_all8` 的人工 GT 歸納：單一鏡頭 C000025、6 段序列、441 幀、影像 640×480。每個道路使用者取面積最大的一幀，全部 317 個都看過（身分編號小於 0 的不計）。

| 類別 | 道路使用者數 | 框數 | 最小框（寬／高，px） |
| --- | --- | --- | --- |
| person | 26 | 1139 | 4／10 |
| car | 177 | 6125 | 7／7 |
| scooter | 99 | 2480 | 4／7 |
| small_truck | 9 | 396 | 8／8 |
| bus | 2 | 104 | 13／16 |
| truck | 4 | 157 | 17／20 |

限制：樣本少而且只有一支鏡頭。bus 只有 1 個可辨識的例子，truck 4 個，small_truck 9 個，所以很多車種在人工 GT 中沒有出現（第 4 節），不能從 GT 推出規則。

### 1. 各類別的定義（人工 GT 的實際標法）

| 類別 | 人工 GT 中的內容 | 例子（序列編號 s0～s5＋身分編號） |
| --- | --- | --- |
| person | 行人：走路或站立，包含人行道上、行人穿越道上、站在號誌桿旁的人；牽著機車走的人、推嬰兒車或推車的人、坐輪椅的人也只框人（使用者確認，2026-11-18） | s2#20、s5#9 |
| car | 所有載客車輛：轎車、掀背車、休旅車、MPV、**一體式車身的廂型車**、計程車 | 廂型車 s4#8、s3#22；車頂架載梯子的 MPV s2#36 |
| scooter | 機車與騎士合成**一個框**；雙載也是一個框。**看得出有騎士**才標；停放無人的機車不標（第 2 節）。重型機車、三輪機車、電動代步車、自行車與騎士也是 scooter（使用者確認，2026-11-18；自行車只有人工 GT 的 1 個例子 s3#3） | 雙載 s1#18、s3#7、s4#12 |
| small_truck | 輕型貨車：車頭與貨斗或貨廂分離，車寬與轎車相近；有貨斗的載客皮卡（沒載貨）也算（使用者確認，2026-11-18） | 箱式貨車 s2#27；帆布貨斗 s5#1；平板載貨 s2#5 |
| truck | 中大型貨車；聯結車、拖車頭、貨櫃車、混凝土預拌車也算（使用者確認，2026-11-18） | 傾卸車 s2#23、s3#24；吊車 s3#33；垃圾車 s1#35 |
| bus | 市區公車，以及載客的中大型車：遊覽車、接駁中巴、小巴（使用者確認，2026-11-18） | s5#21 |

車輛類別的判斷順序：

1. 有獨立貨斗或貨廂（與駕駛艙分離）→ 貨車；車身一體 → car。車頂或車內載貨不改變類別。
2. 貨車再依大小分（使用者確認，2026-11-18）：車身明顯比轎車寬、高出約一倍，或有雙後輪軸 → truck；其餘有獨立貨斗的 → small_truck。判斷依據是 17 題逐題裁決（small_truck 8 題、truck 9 題）。

### 2. 共通規則

- **騎士不另外標 person**：2480 個 scooter 框中，只有 1 個框裡另有 person 框。
- **小目標照標**：最小標到上表的尺寸。
- **被遮擋、被畫面邊緣截斷、動態模糊的道路使用者照標**（例：桿子後方的 car s0#33、畫面邊緣的 car s2#4）。
- **無法辨識的物體標 `ignore`（只限訓練資料，使用者確認，2026-12-02）**：放大後仍看不出是不是道路使用者，或看得出是道路使用者但無法決定是 6 類中的哪一類，就標 `ignore`，不要刪除。認得出類別的模糊物體依上一條照常標。
  - 匯出時 `ignore` 框內塗灰（114），保留的標籤不會被塗到；`ignore` 不是第 7 類，類別 ID 契約不變。
  - 刪除會讓物體留在畫面上卻沒有標籤，等於教模型「這是背景」；塗灰則讓模型看不到它。
  - 評估用的人工 GT（C000025、`fair_val`）不使用 `ignore`。
  - **之後所有訓練資料的 CVAT 標註任務都要有 `ignore` 標籤**（使用者確認，2026-12-02）。`cvat/scripts/review/create_train_pilot_task.py` 建任務時會自動加上；新的建任務腳本也要比照。評估 GT 的任務（例如 `create_fair_val_task.py`）不加。
- **靜止的道路使用者照標**：停等紅燈與路邊停放的 car 有標（24 條靜止軌跡）；停等的 scooter 有標（5 條；s2#3、s4#12 看得出有騎士，s1#10、s1#11、s1#12 只有 5～8 px 寬，無法確認）；站著不動的 person 有標（3 條）。
- **不是道路使用者的東西不標**：招牌、號誌、樹叢、交通錐、護欄、建築結構。pilot_v1 中這類框一律刪除。
- **一個框只框一個道路使用者**。框內有兩個以上明顯分開的道路使用者時，不分類別一律刪除（例如包住多台車或機車群；使用者確認，2026-11-18）。機車加騎士、雙載是正確的一個框，不算群框。刪除後的畫面記進 `cvat/outputs/review/box_issues.csv`（`kind=group_deleted`），第二階段再個別補框；補完之前，訓練切分要依清單排除這些畫面，避免未標註的車被當成背景。
- **單一物件但框過大**：不刪、不在覆核階段修，記進 `box_issues.csv`（`kind=loose`），第二階段再修正位置。
- **車上的乘客、貨斗上的人不另外標**（使用者確認，2026-11-18）。
- **停放無人的機車刪除**（使用者確認，2026-11-18）：看得出有騎士才標 scooter。5～8 px 的小框看不清楚有沒有騎士時維持原狀，不刪。依據是人工 GT 中成排停放的機車都沒有標，以及使用者在稽核頁面對 14 個 scooter 代表的 delete 裁決。

### 3. 人工 GT 內部不一致的地方（依共識預設採多數標法，列出供決定）

下列判斷都來自 10～20 px 的放大圖，只有第一項把握較高。

| 項目 | 觀察 | 建議的處理 |
| --- | --- | --- |
| 遠端貨車被標成 car | s4#72（20×22，13 幀）是白色車頭的箱式貨車，把握較高。s2#9（70 幀）、s2#7、s2#25、s0#34 是箱形車尾，s4#64、s5#15 可能是廂型車或箱式貨車，都看不清楚 | 訓練資料依實際車種標；小到無法辨識時維持原本的類別，不改（2026-12-02 起，訓練標籤修正試點以後的訓練資料改標 `ignore`，見第 2 節） |
| 自行車 | 車道上的自行車騎士 s3#3 標成 scooter（僅 1 例）；序列 s4 第 38 幀人行道上的自行車騎士沒有標 | 見第 4 節第 6 項 |
| 停車場的 car | 左上停車場的白色 car 在 s0 有標，s4 同位置的白色 car 沒有標（各只看一幀） | 停放的 car 照標 |
| 畫面最遠端 | 遠端車流只標到一定距離，更遠的沒有標 | 屬於第二階段（漏標）的範圍，那時再定最小尺寸 |
| bus s3#29 | 16×22、62 幀，被號誌遮住，無法確認是不是 bus | 不當作 bus 的定義依據 |

### 4. 人工 GT 沒有涵蓋的情況（需要使用者決定）

每一項附上建議；確認後移到第 1、2 節。

| # | 情況 | 建議 | 影響 |
| --- | --- | --- | --- |
| 1 | 遊覽車、接駁中巴、小巴 | **已確認：bus**（2026-11-18，已移入第 1 節） | 已套用的 truck→bus、car→bus 修正中有「tour bus」「shuttle bus」 |
| 2 | 中型貨車（介於輕型貨車與傾卸車之間，例如 5～8 噸箱式貨車） | **已確認**：車身明顯比轎車寬、比轎車高出一倍左右，或後輪雙軸 → truck；其餘 → small_truck（2026-11-18，已移入第 1 節） | small_truck 與 truck 的互相修正 |
| 3 | 載客皮卡（有貨斗、沒有載貨） | **已確認：small_truck**（2026-11-18，已移入第 1 節） | car 與 small_truck 之間 |
| 4 | 聯結車、拖車頭、貨櫃車、混凝土預拌車 | **已確認：truck**（2026-11-18，已移入第 1 節） | 無 |
| 5 | **無人停放的機車** | **已確認：刪除**（2026-11-18，已移入第 2 節）；看不清楚有沒有騎士的 5～8 px 小框維持原狀 | 人工 GT 中看得清楚的 scooter 框都有騎士，路邊成排停放的機車都沒有標。代價是模型會把停放機車當背景 |
| 6 | 自行車與騎士 | **已確認：scooter**（2026-11-18，已移入第 1 節；證據只有 1 個例子） | 類別表沒有自行車；只有 1 個例子 |
| 7 | 重型機車、三輪機車、電動代步車 | **已確認：scooter**（2026-11-18，已移入第 1 節） | 無 |
| 8 | 牽著機車走的人；推嬰兒車、推車、坐輪椅的人 | **已確認：只框人，標 person**（2026-11-18，已移入第 1 節） | 無 |
| 9 | 車上的乘客、貨斗上的人 | **已確認：不另外標**（2026-11-18，已移入第 2 節） | 無 |
| 10 | 一個框包住多台機車或多個道路使用者 | **已確認（2026-11-18，已移入第 2 節）**：包住多個目標、又標了錯誤類別的框一律刪除；只是位置偏、類別沒錯的框留到第二階段修正 | 已套用的修正 10701（一群機車，car→scooter）要重新檢查 |

### 5. 對 pilot_v1 已套用修正的影響

規則確認後，重新檢查 `cvat/outputs/review/corrections_*.csv` 中的這幾類：

- 改成 bus 的遊覽車、接駁車（第 4 節第 1 項已確認為 bus，檢查是否一致）。
- small_truck 與 truck 之間的修正（第 2 項已確認，檢查是否一致）；car 與 small_truck 之間的修正（第 3 項已確認，檢查載客皮卡）。
- 包住多個道路使用者、又標了錯誤類別的框（第 10 項已確認：刪除）。
- 涉及停放機車的刪除或保留（第 5 項已確認：無人停放的刪除；檢查過去保留或刪除是否一致）。

與人工 GT 一致、不需要重看的類型：廂型車與休旅車從 truck 改成 car、箱式輕型貨車從 car 改成 small_truck、沒有機車的行人從 scooter 改成 person、招牌與號誌等非道路使用者的刪除。

## CVAT 操作手冊（偵測資料集覆核用）

（原 cvat-operations.md）

用途：pilot_v1 偵測資料集的人工覆核使用本機自架的 CVAT（task id 3，`safetrajai detection pilot v1`）。這份文件記錄如何手動啟動、停止、檢查它，以及覆核時用到的腳本。CVAT 相關的東西都在 repo 根目錄的 `cvat/`（2026-11-26 由 `scripts/cvat_review`、`scripts/cvat_nuclio`、`ignore/cvat_deploy` 整併）：`review/`（覆核腳本）、`nuclio/`（自動標註函式）進版控；`deploy/`（CVAT 本體與 SDK venv）與 `bin/`（nuctl）被 gitignore。

### 部署位置

| 項目 | 位置 |
| --- | --- |
| CVAT 原始碼與 compose 檔 | `cvat/deploy/cvat/`（clone 自 `cvat-ai/cvat`） |
| compose 專案名稱 | `cvat` |
| compose 設定檔 | `docker-compose.yml` ＋ `components/serverless/docker-compose.serverless.yml` |
| SDK 的獨立 venv | `cvat/.venv/`（python3.10＋`cvat-sdk==2.79.0`，不動 conda env `track_eval`）。venv 不能搬移，換位置要重建：`/usr/bin/python3.10 -m venv cvat/.venv && cvat/.venv/bin/pip install cvat-sdk==2.79.0` |
| nuctl | `cvat/bin/nuctl`（1.16.3，與 `quay.io/nuclio/dashboard:1.16.3-amd64` 一致） |
| 自動標註函式 | `cvat/serverless/pytorch/ultralytics/yolo11/nuclio/`（`pth-safetrajai-yolo11-detector`，基準模型 `yolo11x_base.pt`，門檻同 `botsort_reid_timm.yaml`） |
| 網址 | `http://localhost:8080` |
| 連線設定 | 環境變數或 repo 根目錄 `.env` 的 `CVAT_URL`、`CVAT_USERNAME`、`CVAT_PASSWORD`（不要把值寫進文件或回覆） |

### 啟動、停止、檢查

以下指令都在 `cvat/deploy/cvat/` 執行。

```bash
cd cvat/deploy/cvat

# 啟動既有容器（不重建，資料庫與 volume 不動）
docker compose -p cvat -f docker-compose.yml -f components/serverless/docker-compose.serverless.yml -f ../docker-compose.override.yml start

# 停止（保留容器與資料）
docker compose -p cvat -f docker-compose.yml -f components/serverless/docker-compose.serverless.yml -f ../docker-compose.override.yml stop

# 檢查：回應 200 代表 API 正常（啟動後約需 10～60 秒）
curl -s -o /dev/null -w '%{http_code}\n' http://localhost:8080/api/server/about
docker compose ls -a          # 專案狀態
docker ps --format '{{.Names}}\t{{.Status}}' | grep -E 'cvat|traefik'
```

只啟動網頁介面（`cvat_ui` 預設可能是停止的；用 SDK 套用修正時不需要它，要在瀏覽器看標註才啟動）：

```bash
docker compose -p cvat -f docker-compose.yml -f components/serverless/docker-compose.serverless.yml -f ../docker-compose.override.yml start cvat_ui
```

#### 不要做的事

- **不要用 `docker compose down -v`**：`-v` 會刪掉資料庫 volume，所有標註與修正結果都會消失。
- **不要用 `up -d --force-recreate` 或重建容器**，除非已先備份。一般重啟只用 `start`。
- 不要把帳號密碼寫進文件、commit 或回覆。

### 覆核用的腳本（`cvat/scripts/review/`）

CVAT SDK 腳本一律用獨立 venv 的 Python：`cvat/.venv/bin/python`。

| 腳本 | 用途 |
| --- | --- |
| `fetch_task_annotations.py --task-id 3 --out cvat/outputs/review/pilot_v1_annotations.json` | 把 CVAT 目前的標註匯出成 JSON（每次套用修正後重新匯出核對） |
| `apply_corrections.py --task-id 3 --corrections <csv> [--dry-run]` | 套用修正檔（欄位 `track_id,action,new_label,reason`；`action` 是 `delete` 或 `relabel`）。先自動備份，全部成功後才寫入紀錄 |

套用修正的固定流程：先 `--dry-run` 確認計畫的刪除與改類別數量，再正式套用，最後用 `fetch_task_annotations.py` 重新匯出，核對 track 總數與各類別數。

產出位置（都在 `cvat/outputs/review/`，gitignore）：

- 備份：`backups/task3_pre_corrections_<UTC 時間>.json`
- 已套用紀錄：`corrections_applied.csv`（欄位 `track_id,action,old_label,new_label,reason,verified`）
- 框位置與群框清單：`box_issues.csv`（第二階段用）

### 已知問題

- `cvat_vector`（日誌收集）啟動時掛載 `vector.toml` 失敗，一直是 Created 狀態；不影響標註作業，可以不理它。
- `cvat_ui` 可能是停止的，見上面「只啟動網頁介面」。
- 曾發現整組 CVAT 容器同時乾淨停止（Exited 0），主機上同時有另一個不相關的 docker 專案；原因不明。用上面的 `start` 即可恢復，資料不受影響。

### fair_val task（task 1，2026-11-26 重新部署後）

2026-11-26 發現原本的 CVAT 容器與 volume 都不存在：docker 的資料放在容器內的 `/var/lib/docker`（overlay，非掛載磁碟），環境重啟後會消失，task 3 的資料庫也跟著沒了（pilot 標註另有 `cvat/outputs/review/pilot_v1_annotations.json` 快照與備份）。**所以每次標註告一段落都要立刻匯出到掛載磁碟。**

重新部署（含 serverless，才有 nuclio 自動標註）：

```bash
cd cvat/deploy/cvat
docker compose -p cvat -f docker-compose.yml -f components/serverless/docker-compose.serverless.yml -f ../docker-compose.override.yml up -d   # 首次會下載映像檔；override 停用無法掛載的 cvat_vector
docker compose -p cvat -f docker-compose.yml -f components/serverless/docker-compose.serverless.yml -f ../docker-compose.override.yml start cvat_ui
cd ../../.. && bash cvat/scripts/deploy.sh > runs/tools/cvat_nuclio/deploy_<日期>.log 2>&1   # 建函式映像約 10～20 分鐘（下載 torch cu128）；映像在 docker 內，環境重啟後要重跑
# 新資料庫要建管理員：帳密取自 .env 的 CVAT_USERNAME／CVAT_PASSWORD，以 DJANGO_SUPERUSER_* 環境變數傳給
#   docker exec -w /home/django cvat_server python3 manage.py createsuperuser --noinput（不要把值印出來）
```

**2026-12-04 23:41 第二次遺失**：環境重啟後 Docker 又是全空，task 1（fair_val）與 task 2（訓練試點，job 2 已修正完、含 123 個 ignore）都消失；fair_val 有本地快照，試點 job 2 沒有匯出，只能重標。內嵌 Docker 看不到 `/mnt/moris`（2026-12-08 用 `-v /:/host:ro` 的容器確認），所以 compose 的 volume 改綁 `/mnt/moris` 也沒用，要等 pod 設定把 `/mnt/moris` 掛進 Docker sidecar。在那之前：

- **自動備份**（2026-12-08 起）：`cvat/scripts/review/ensure_backup_watch.sh` 在背景啟動 `backup_cvat_task.py --watch`（pidfile 防重複）；專案 `.claude/settings.json` 的 SessionStart hook 每次開新的 Claude 對話都會呼叫它，所以環境重啟後只要開一次對話就會接上。也可以手動執行這支腳本。
  - 每 10 分鐘檢查一次，任務的 `updated_date` 有變才下載完整備份，檔名 `task<id>_<建立時間>_<備份時間>.zip`（UTC）；用任務編號＋建立時間區分，因為新資料庫會重用編號。
  - 保留：每個任務保留最近 10 份＋每天最後一份（永久）。
  - 紀錄在 `cvat/data/backups/backup.log`；CVAT 沒開時只記一行跳過；其他錯誤寫 `BACKUP_FAILED`，下次成功時自動刪除，SessionStart hook 看到它會發出警告。
  - 要立刻備份一次：`cvat/.venv/bin/python cvat/scripts/review/backup_cvat_task.py [--task <id>]`。
- 還原：CVAT 首頁 Tasks →「+」→ Create from backup，選最新的 zip。
- 2026-12-08 重新部署：nuclio 函式沒有重建（試點用底稿，不需要自動標註）；試點任務重建成 task 1（job 1 主動、job 2 隨機）。
- **2026-12-09 14:26 第三次遺失**：Docker 又是全空；12-10 重新部署後以 SDK `client.tasks.create_from_backup(<zip>)` 從 `task1_20261208T002947Z_20261208T085243Z.zip` 還原，task／job 編號不變（task 1、job 1／2），3,515 個框與重啟前最後一份快照逐幀相同，沒有遺失。第一次有自動備份接住。
- **2026-12-18～12-21 第四次遺失**：最後一次成功備份是 2026-12-18 03:48Z；從 2026-12-21 08:09Z 起 `backup.log` 每輪都是 `CVAT unreachable`，dind 內沒有任何容器、CVAT 映像與 volume 都不在（推定這段期間 pod 重啟）。2026-12-30 使用者同意後重新部署：`compose up` 拉到 CVAT server 2.87.1（`dev` tag，SDK venv 仍是 2.79.0，只會印版本警告），以 `.env` 帳密建立管理員，再用 SDK `create_from_backup` 依序還原 `task1_20261214T063047Z_20261214T090134Z.zip`（task 1，job 1／2，3,437 框）與 `task2_20261215T001859Z_20261218T034746Z.zip`（task 2，job 3～11，18,520 框）；task／job 編號不變，各類別框數與 zip 逐類別相同。12-18 03:48Z 之後若有在 CVAT 上的修改則無法救回。備份程式在下一輪寫出新備份，nuclio 函式沒有重建。同日 `cvat/` 目錄重整：備份移到 `cvat/data/backups/`，SDK venv 改為 `cvat/.venv`，並新增 `cvat/deploy/docker-compose.override.yml` 停用 `cvat_vector`（見 [`cvat/HOW-to-USE.md`](../../cvat/HOW-to-USE.md) 的目錄搬移對照）。

訓練試點覆核頁（2026-12-08 起，取代在 CVAT 逐框修正；設計見 `finetune-plan.md` 第 4.4 節）：

```bash
cvat/.venv/bin/python cvat/scripts/review/fetch_train_pilot.py              # 1. 快照目前的 CVAT 標註
python cvat/scripts/review/sync_train_pilot_review.py build-data                          # 2. artifact 的 data.json 與影像
# 3. 發布到私人 artifact（slug abd12e1a-9a2f-4462-9c9f-ad6b726145cc，頁面原始碼 cvat/scripts/review/train_pilot_artifact.html），使用者在頁面上覆核
# 4. 同步：Claude 把 artifact 資料庫（answers、overlaps）匯出成 cvat/outputs/review/train_pilot/db_dump_<UTC>.json，再執行
cvat/scripts/review/sync_train_pilot.sh cvat/outputs/review/train_pilot/db_dump_<UTC>.json       #    plan → 寫回（自動備份、衝突幀跳過、逐幀驗證）→ 新快照 → data.json
# 5. 有變動時重新發布 data.json
```

覆核進行中不要在 CVAT 改同一個 task：快照之後在 CVAT 改過的幀，寫回時會被跳過。寫回後要繼續覆核，先重跑第 1 步再重開頁面。

traefik 只接受 `Host: localhost`（`CVAT_HOST` 預設），用 pod 名稱連會 404；瀏覽器要經由 `http://localhost:8080`。

fair_val（`document/detection/reports/finetune-plan.md` 第 3.6 節）的腳本：

| 腳本 | 環境 | 用途 |
| --- | --- | --- |
| `document/detection/scripts/data/build_fair_val.py --per-camera 50` | track_eval | 從 C000012、C000056 的驗證序列平均抽幀，產生基準模型底稿 `dataset/detection/benchmarks/fair_val/prefill.json`（信心 ≥ 0.1；< 0.3 標 `low_conf`） |
| `cvat/scripts/review/create_fair_val_task.py` | cvat/.venv | 建立 task、上傳影像、匯入底稿（矩形 shape，每類別有 `low_conf` 勾選屬性），task id 寫在 `fair_val/cvat_task.json` |
| `cvat/scripts/review/export_fair_val.py` | cvat/.venv | 把 task 目前的框匯出成 `fair_val/labels/*.txt`（YOLO）、`annotations_<UTC>.json` 快照與 `data.yaml`；可重複執行 |
