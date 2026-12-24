# CVAT 操作手冊（偵測資料集覆核用）

用途：pilot_v1 偵測資料集的人工覆核使用本機自架的 CVAT（task id 3，`safetrajai detection pilot v1`）。這份文件記錄如何手動啟動、停止、檢查它，以及覆核時用到的腳本。CVAT 相關的東西都在 repo 根目錄的 `cvat/`（2026-11-26 由 `scripts/cvat_review`、`scripts/cvat_nuclio`、`ignore/cvat_deploy` 整併）：`review/`（覆核腳本）、`nuclio/`（自動標註函式）進版控；`deploy/`（CVAT 本體與 SDK venv）與 `bin/`（nuctl）被 gitignore。

## 部署位置

| 項目 | 位置 |
| --- | --- |
| CVAT 原始碼與 compose 檔 | `cvat/deploy/cvat/`（clone 自 `cvat-ai/cvat`） |
| compose 專案名稱 | `cvat` |
| compose 設定檔 | `docker-compose.yml` ＋ `components/serverless/docker-compose.serverless.yml` |
| SDK 的獨立 venv | `cvat/deploy/cvat_client_venv/`（python3.10＋`cvat-sdk==2.79.0`，不動 conda env `track_eval`）。venv 不能搬移，換位置要重建：`/usr/bin/python3.10 -m venv cvat/deploy/cvat_client_venv && cvat/deploy/cvat_client_venv/bin/pip install cvat-sdk==2.79.0` |
| nuctl | `cvat/bin/nuctl`（1.16.3，與 `quay.io/nuclio/dashboard:1.16.3-amd64` 一致） |
| 自動標註函式 | `cvat/nuclio/yolo11_detector/`（`pth-safetrajai-yolo11-detector`，基準模型 `yolo11x_base.pt`，門檻同 `botsort_reid_timm.yaml`） |
| 網址 | `http://localhost:8080` |
| 連線設定 | 環境變數或 repo 根目錄 `.env` 的 `CVAT_URL`、`CVAT_USERNAME`、`CVAT_PASSWORD`（不要把值寫進文件或回覆） |

## 啟動、停止、檢查

以下指令都在 `cvat/deploy/cvat/` 執行。

```bash
cd cvat/deploy/cvat

# 啟動既有容器（不重建，資料庫與 volume 不動）
docker compose -p cvat -f docker-compose.yml -f components/serverless/docker-compose.serverless.yml start

# 停止（保留容器與資料）
docker compose -p cvat -f docker-compose.yml -f components/serverless/docker-compose.serverless.yml stop

# 檢查：回應 200 代表 API 正常（啟動後約需 10～60 秒）
curl -s -o /dev/null -w '%{http_code}\n' http://localhost:8080/api/server/about
docker compose ls -a          # 專案狀態
docker ps --format '{{.Names}}\t{{.Status}}' | grep -E 'cvat|traefik'
```

只啟動網頁介面（`cvat_ui` 預設可能是停止的；用 SDK 套用修正時不需要它，要在瀏覽器看標註才啟動）：

```bash
docker compose -p cvat -f docker-compose.yml -f components/serverless/docker-compose.serverless.yml start cvat_ui
```

### 不要做的事

- **不要用 `docker compose down -v`**：`-v` 會刪掉資料庫 volume，所有標註與修正結果都會消失。
- **不要用 `up -d --force-recreate` 或重建容器**，除非已先備份。一般重啟只用 `start`。
- 不要把帳號密碼寫進文件、commit 或回覆。

## 覆核用的腳本（`cvat/review/`）

CVAT SDK 腳本一律用獨立 venv 的 Python：`cvat/deploy/cvat_client_venv/bin/python`。

| 腳本 | 用途 |
| --- | --- |
| `fetch_task_annotations.py --task-id 3 --out runs/detection/label_review/pilot_v1_annotations.json` | 把 CVAT 目前的標註匯出成 JSON（每次套用修正後重新匯出核對） |
| `apply_corrections.py --task-id 3 --corrections <csv> [--dry-run]` | 套用修正檔（欄位 `track_id,action,new_label,reason`；`action` 是 `delete` 或 `relabel`）。先自動備份，全部成功後才寫入紀錄 |

套用修正的固定流程：先 `--dry-run` 確認計畫的刪除與改類別數量，再正式套用，最後用 `fetch_task_annotations.py` 重新匯出，核對 track 總數與各類別數。

產出位置（都在 `runs/detection/label_review/`，gitignore）：

- 備份：`backups/task3_pre_corrections_<UTC 時間>.json`
- 已套用紀錄：`corrections_applied.csv`（欄位 `track_id,action,old_label,new_label,reason,verified`）
- 框位置與群框清單：`box_issues.csv`（第二階段用）

## 已知問題

- `cvat_vector`（日誌收集）啟動時掛載 `vector.toml` 失敗，一直是 Created 狀態；不影響標註作業，可以不理它。
- `cvat_ui` 可能是停止的，見上面「只啟動網頁介面」。
- 曾發現整組 CVAT 容器同時乾淨停止（Exited 0），主機上同時有另一個不相關的 docker 專案；原因不明。用上面的 `start` 即可恢復，資料不受影響。

## fair_val task（task 1，2026-11-26 重新部署後）

2026-11-26 發現原本的 CVAT 容器與 volume 都不存在：docker 的資料放在容器內的 `/var/lib/docker`（overlay，非掛載磁碟），環境重啟後會消失，task 3 的資料庫也跟著沒了（pilot 標註另有 `runs/detection/label_review/pilot_v1_annotations.json` 快照與備份）。**所以每次標註告一段落都要立刻匯出到掛載磁碟。**

重新部署（含 serverless，才有 nuclio 自動標註）：

```bash
cd cvat/deploy/cvat
docker compose -p cvat -f docker-compose.yml -f components/serverless/docker-compose.serverless.yml up -d   # 首次會下載映像檔；cvat_vector 掛載失敗可忽略
docker compose -p cvat -f docker-compose.yml -f components/serverless/docker-compose.serverless.yml start cvat_ui
cd ../../.. && bash cvat/nuclio/deploy.sh > runs/tools/cvat_nuclio/deploy_<日期>.log 2>&1   # 建函式映像約 10～20 分鐘（下載 torch cu128）；映像在 docker 內，環境重啟後要重跑
# 新資料庫要建管理員：帳密取自 .env 的 CVAT_USERNAME／CVAT_PASSWORD，以 DJANGO_SUPERUSER_* 環境變數傳給
#   docker exec -w /home/django cvat_server python3 manage.py createsuperuser --noinput（不要把值印出來）
```

**2026-12-04 23:41 第二次遺失**：環境重啟後 Docker 又是全空，task 1（fair_val）與 task 2（訓練試點，job 2 已修正完、含 123 個 ignore）都消失；fair_val 有本地快照，試點 job 2 沒有匯出，只能重標。內嵌 Docker 看不到 `/mnt/moris`（2026-12-08 用 `-v /:/host:ro` 的容器確認），所以 compose 的 volume 改綁 `/mnt/moris` 也沒用，要等 pod 設定把 `/mnt/moris` 掛進 Docker sidecar。在那之前：

- **自動備份**（2026-12-08 起）：`cvat/review/ensure_backup_watch.sh` 在背景啟動 `backup_cvat_task.py --watch`（pidfile 防重複）；專案 `.claude/settings.json` 的 SessionStart hook 每次開新的 Claude 對話都會呼叫它，所以環境重啟後只要開一次對話就會接上。也可以手動執行這支腳本。
  - 每 10 分鐘檢查一次，任務的 `updated_date` 有變才下載完整備份，檔名 `task<id>_<建立時間>_<備份時間>.zip`（UTC）；用任務編號＋建立時間區分，因為新資料庫會重用編號。
  - 保留：每個任務保留最近 10 份＋每天最後一份（永久）。
  - 紀錄在 `cvat_backups/backup.log`；CVAT 沒開時只記一行跳過；其他錯誤寫 `BACKUP_FAILED`，下次成功時自動刪除，SessionStart hook 看到它會發出警告。
  - 要立刻備份一次：`cvat/deploy/cvat_client_venv/bin/python cvat/review/backup_cvat_task.py [--task <id>]`。
- 還原：CVAT 首頁 Tasks →「+」→ Create from backup，選最新的 zip。
- 2026-12-08 重新部署：nuclio 函式沒有重建（試點用底稿，不需要自動標註）；試點任務重建成 task 1（job 1 主動、job 2 隨機）。
- **2026-12-09 14:26 第三次遺失**：Docker 又是全空；12-10 重新部署後以 SDK `client.tasks.create_from_backup(<zip>)` 從 `task1_20261208T002947Z_20261208T085243Z.zip` 還原，task／job 編號不變（task 1、job 1／2），3,515 個框與重啟前最後一份快照逐幀相同，沒有遺失。第一次有自動備份接住。

訓練試點覆核頁（2026-12-08 起，取代在 CVAT 逐框修正；設計見 `finetune-plan.md` 第 4.4 節）：

```bash
cvat/deploy/cvat_client_venv/bin/python cvat/review/fetch_train_pilot.py              # 1. 快照目前的 CVAT 標註
python cvat/review/sync_train_pilot_review.py build-data                          # 2. artifact 的 data.json 與影像
# 3. 發布到私人 artifact（slug abd12e1a-9a2f-4462-9c9f-ad6b726145cc，頁面原始碼 cvat/review/train_pilot_artifact.html），使用者在頁面上覆核
# 4. 同步：Claude 把 artifact 資料庫（answers、overlaps）匯出成 runs/detection/label_review/train_pilot/db_dump_<UTC>.json，再執行
cvat/review/sync_train_pilot.sh runs/detection/label_review/train_pilot/db_dump_<UTC>.json       #    plan → 寫回（自動備份、衝突幀跳過、逐幀驗證）→ 新快照 → data.json
# 5. 有變動時重新發布 data.json
```

覆核進行中不要在 CVAT 改同一個 task：快照之後在 CVAT 改過的幀，寫回時會被跳過。寫回後要繼續覆核，先重跑第 1 步再重開頁面。

traefik 只接受 `Host: localhost`（`CVAT_HOST` 預設），用 pod 名稱連會 404；瀏覽器要經由 `http://localhost:8080`。

fair_val（`document/detection/reports/finetune-plan.md` 第 3.6 節）的腳本：

| 腳本 | 環境 | 用途 |
| --- | --- | --- |
| `document/detection/scripts/data/build_fair_val.py --per-camera 50` | track_eval | 從 C000012、C000056 的驗證序列平均抽幀，產生基準模型底稿 `dataset/detection/eval/fair_val/prefill.json`（信心 ≥ 0.1；< 0.3 標 `low_conf`） |
| `cvat/review/create_fair_val_task.py` | cvat_client_venv | 建立 task、上傳影像、匯入底稿（矩形 shape，每類別有 `low_conf` 勾選屬性），task id 寫在 `fair_val/cvat_task.json` |
| `cvat/review/export_fair_val.py` | cvat_client_venv | 把 task 目前的框匯出成 `fair_val/labels/*.txt`（YOLO）、`annotations_<UTC>.json` 快照與 `data.yaml`；可重複執行 |
