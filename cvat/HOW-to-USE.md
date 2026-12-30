# CVAT 覆核工具：How to Use

`cvat/` 放偵測資料覆核用的 CVAT 工具：`scripts/review/` 是建任務、抓標註、備份、覆核網頁、覆核資料演算法與寫回腳本，`scripts/deploy.sh` 部署 `serverless/` 底下的 Nuclio 自動標註函式，`deploy/docker-compose.override.yml` 是本機的 compose 疊加檔。`deploy/cvat/`（CVAT 本體）、`bin/`（nuctl）、`.venv/`（SDK venv）、`data/`、`outputs/` 被 `cvat/.gitignore` 忽略。
輸入：`dataset/detection/benchmarks/fair_val/`、`dataset/detection/sources/annotated/review/<round>/` 的影像與底稿（由 `document/detection/scripts/data/` 產生）。輸出：CVAT 任務、`cvat/outputs/review/` 的快照與覆核答案、`cvat/data/backups/` 的備份。
CVAT 的部署、啟停與已知問題見 [`document/detection/guide.md`](../document/detection/guide.md#cvat-操作手冊偵測資料集覆核用)，偵測資料的完整流程見 [`document/detection/HOW-to-USE.md`](../document/detection/HOW-to-USE.md)。

---

## 目錄

1. [快速開始](#快速開始quick-start)
2. [流程總覽](#流程總覽)
3. [CVAT 任務：建立、抓取、備份、匯出](#cvat-任務建立抓取備份匯出)
4. [本機覆核網頁服務](#本機覆核網頁服務)
5. [覆核資料演算法](#覆核資料演算法)
6. [同步與寫回](#同步與寫回)
7. [Nuclio 自動標註函式](#nuclio-自動標註函式)
8. [設定參考（Configuration）](#設定參考configuration)
9. [疑難排解（Troubleshooting）](#疑難排解troubleshooting)

---

## 快速開始（Quick start）

> **前置條件**：在 repo 根目錄執行；CVAT 已啟動（`http://localhost:8080`）。用到 `cvat_sdk` 的腳本一律用 `cvat/.venv/bin/python`，其餘用 conda env `track_eval`（`/mnt/moris/miniconda3/envs/track_eval/bin/python`）。連線資訊從環境變數或 `.env` 的 `CVAT_URL`、`CVAT_USERNAME`、`CVAT_PASSWORD` 讀取，不要把值寫進文件或回覆。下面是一個訓練標籤覆核輪次的最短流程。

```bash
REVIEW_ROUND=train_r2 cvat/.venv/bin/python cvat/scripts/review/create_train_pilot_task.py \
  --name "safetrajai train round 2" --segment-size 100                        # 建任務、上傳影像與底稿（含 ignore 標籤）
REVIEW_ROUND=train_r2 cvat/.venv/bin/python cvat/scripts/review/fetch_train_pilot.py   # 快照目前的 CVAT 標註
REVIEW_ROUND=train_r2 python cvat/scripts/review/sync_train_pilot_review.py build-data                   # 產生覆核頁的 data.json 與影像
python cvat/scripts/review/review_server.py --round train_r2                           # 本機覆核頁 127.0.0.1:8772（用 localhost 轉送開啟）
# 頁面按「這批完成，請同步」後，review_server.py 在背景執行 cvat/scripts/review/sync_train_pilot.sh 寫回 CVAT
cvat/.venv/bin/python cvat/scripts/review/backup_cvat_task.py       # 立刻備份所有任務
```

---

## 流程總覽

| 步驟 | 指令 | 輸入 | 輸出 | 下一步 |
| --- | --- | --- | --- | --- |
| 建任務 | `create_fair_val_task.py` | `dataset/detection/benchmarks/fair_val/{images/,prefill.json}` | CVAT 任務、`fair_val/cvat_task.json` | CVAT 修正 |
| 建任務 | `create_train_pilot_task.py` | `dataset/detection/sources/annotated/review/<round>/` | CVAT 任務、`<round>/cvat_task.json` | `fetch_train_pilot.py` |
| 抓取 | `fetch_task_annotations.py` | CVAT task（pilot_v1，task 3） | `cvat/outputs/review/pilot_v1_annotations.json` | 覆核資料演算法、`serve_review.py` |
| 抓取 | `fetch_train_pilot.py` | 訓練試點 task | `snapshot_<UTC>.json` | `sync_train_pilot_review.py build-data` |
| 備份 | `backup_cvat_task.py`、`ensure_backup_watch.sh` | 所有 CVAT task | `cvat/data/backups/*.zip` | 還原時 Create from backup |
| 匯出 | `export_fair_val.py` | fair_val task | `fair_val/labels/*.txt`、`data.yaml` | `eval_finetune.py --sets fair_val` |
| 演算法 | `dedup_clusters.py` → `appearance_sample.py` → `reid_outlier_scan.py` | pilot_v1 標註 JSON | 群集與代表 CSV | `build_review_montage.py` |
| 演算法 | `static_clusters.py`、`rank_suspicion.py` | pilot_v1 標註 JSON | 排序 CSV | `build_review_montage.py --rank-csv` |
| 演算法 | `build_review_montage.py` | 未覆核的 track | 拼貼圖與 `index.json` | 修正 CSV → `apply_corrections.py` |
| 演算法 | `build_audit_sample.py`、`build_acceptance_sample.py` | 已套用修正、標註 | `audit_sample.json`、`acceptance_sample.json` | `serve_audit.py` |
| 演算法 | `phase2_frames.py` → `recover_candidates.py` → `suggest_masks.py` | pilot_v1 標註與影像 | 漏標候選、遮罩建議 | `serve_masks.py` |
| 演算法 | `propagate_labels.py` | 已完成的覆核幀 | 建議與 `propagate_backtest.json` | `review_server.py` |
| 覆核頁 | `serve_review.py`、`serve_audit.py`、`serve_masks.py`、`serve_person_review.py`、`serve_fp_review.py`、`review_server.py` | 上列產出 | 答案 jsonl／db | 寫回或匯出 |
| 寫回 | `apply_corrections.py` | 修正 CSV | CVAT 標註、`corrections_applied.csv` | `fetch_task_annotations.py` 核對 |
| 寫回 | `sync_train_pilot.sh`（`sync_train_pilot_review.py`、`apply_train_pilot_review.py`、`train_pilot_review.py`） | 覆核頁 db 匯出 | CVAT 標註、新快照、`data.json` | 繼續覆核 |
| 寫回 | `apply_prelabel.py` | `prefill_<name>.json` | CVAT 中未開啟幀的新底稿 | `fetch_train_pilot.py` |
| 自動標註 | `deploy.sh`（`main.py`、`model_handler.py`） | `models/detection/yolo11x_base.pt` | Nuclio 函式 | CVAT 自動標註 |

## CVAT 任務：建立、抓取、備份、匯出

`create_fair_val_task.py` 建立 fair_val 任務（6 類，各有 `low_conf`／`overlap` 勾選屬性，不帶 `ignore`）；`create_train_pilot_task.py` 建立訓練標籤任務，主動部分在 job 1、隨機部分在 job 2，另有第 7 個標籤 `ignore`。`fetch_task_annotations.py` 抓 pilot_v1 的完整追蹤標註，`fetch_train_pilot.py` 抓訓練試點的快照；`export_fair_val.py` 把 fair_val 匯出成 YOLO 標籤，可重複執行。`backup_cvat_task.py` 下載 CVAT 自己格式的任務備份，`ensure_backup_watch.sh` 在背景啟動它的 `--watch` 模式（由專案 SessionStart hook 呼叫）。

```bash
cvat/.venv/bin/python cvat/scripts/review/create_fair_val_task.py                 # task id 寫入 fair_val/cvat_task.json
cvat/.venv/bin/python cvat/scripts/review/create_train_pilot_task.py              # REVIEW_ROUND 預設 train_pilot
cvat/.venv/bin/python cvat/scripts/review/fetch_task_annotations.py --task-id 3 \
  --out cvat/outputs/review/pilot_v1_annotations.json                               # 每次套用修正後重新匯出核對
cvat/.venv/bin/python cvat/scripts/review/fetch_train_pilot.py                    # -> cvat/outputs/review/<round>/snapshot_<UTC>.json
cvat/.venv/bin/python cvat/scripts/review/export_fair_val.py                      # labels/、annotations_<UTC>.json、data.yaml
cvat/.venv/bin/python cvat/scripts/review/backup_cvat_task.py --task 2            # 單一任務立刻備份；不帶 --task 則備份全部
bash cvat/scripts/review/ensure_backup_watch.sh                                                     # 背景每 --interval 秒檢查，已在跑就不動作
```

> **注意**：CVAT 的 Docker 資料在環境重啟後會消失，每次標註告一段落都要匯出或備份到掛載磁碟；還原用 CVAT 首頁 Tasks →「+」→ Create from backup。

## 本機覆核網頁服務

所有服務都需要存取權杖（共用 `cvat/outputs/review/server_token`，第一次用 `?token=`，之後是 cookie），頁面在請求時才產生，影像不離開這台主機；服務是純 HTTP，只在信任的網路（VPN、SSH 通道、kubectl port-forward、VS Code 轉送）使用。`review_server.py` 是 `train_pilot_artifact.html` 的本機版，取代 claude.ai artifact，答案存在 `cvat/outputs/review/<round>/db/`。

```bash
python cvat/scripts/review/serve_review.py --host 127.0.0.1 --port 9001                 # 逐 track 覆核（預設 small_truck、bus，埠 8766）
python cvat/scripts/review/serve_audit.py --host 0.0.0.0 --port 8767                    # 驗收 Claude 的判決；/summary 報告不一致率與 5% 門檻
python cvat/scripts/review/serve_masks.py --host 0.0.0.0 --port 8768                    # 確認／編輯建議的遮罩多邊形
python cvat/scripts/review/serve_person_review.py --host 0.0.0.0 --port 8770            # 覆核 mine_person_frames.py 挖出的 person 候選
python cvat/scripts/review/serve_fp_review.py --fp runs/detection/finetune/errors_v3/fp_base_person.json --camera C000056   # 誤報抽查（埠 8771）
python cvat/scripts/review/serve_fp_review.py --fp runs/detection/finetune/errors_v3/fp_base_person.json --camera C000056 --summary   # 依分層加權的判決比例
python cvat/scripts/review/review_server.py --round train_r2 --host 127.0.0.1 --port 8772   # 訓練標籤覆核；REVIEW_ROUND 也可指定輪次
```

## 覆核資料演算法

這些腳本只讀 CVAT 匯出的標註與影像，不修改 CVAT，用來減少人工覆核量或排序先後。`dedup_clusters.py` 把同一實體物件被拆成的多條 track 合併成群；`appearance_sample.py` 把剩下的獨立 track 以 DINOv2 外觀分 K 群各抽代表（代表的判決不能套用到整群）；`reid_outlier_scan.py` 找出外觀與已確認參考 track 差異大的候選。`static_clusters.py`（只支援 scooter）找同位置反覆出現的 track，`rank_suspicion.py` 依群框與過大框規則排序 car／scooter，`build_review_montage.py` 產生覆核拼貼圖。`build_audit_sample.py`、`build_acceptance_sample.py` 抽出 `serve_audit.py` 用的驗收樣本。`phase2_frames.py` 抽整張幀，`recover_candidates.py` 找可能漏標的物件，`suggest_masks.py` 依此建議鏡頭遮罩。`propagate_labels.py` 從同一序列已覆核的幀推出建議，供 `review_server.py` 使用。

```bash
python cvat/scripts/review/dedup_clusters.py --label small_truck --exclude-ids <已覆核 id> \
  --clusters-out cvat/outputs/review/small_truck_clusters.csv \
  --singles-out cvat/outputs/review/small_truck_singles.csv              # 同鏡頭、同位置、同尺寸、幾乎靜止、外觀相似才成群
python cvat/scripts/review/appearance_sample.py --label small_truck \
  --track-ids-csv cvat/outputs/review/small_truck_singles.csv --k 14 \
  --out cvat/outputs/review/small_truck_appearance_sample.csv            # K 群各抽一條代表
python cvat/scripts/review/reid_outlier_scan.py --label small_truck --reference-ids <確認正確的 id> \
  --out cvat/outputs/review/small_truck_outliers.csv                     # 只排序，不改標籤
python3 cvat/scripts/review/static_clusters.py --label scooter                          # 不適用 car：停放的車是真的
python3 cvat/scripts/review/rank_suspicion.py --label car                               # 每批 100 條
python cvat/scripts/review/build_review_montage.py --label small_truck --sample 200 --seed 0   # 也可用 --rank-csv / --batch
python3 cvat/scripts/review/build_audit_sample.py --seed 0 --per-group 40
python cvat/scripts/review/build_acceptance_sample.py --clusters 20                     # 每類別的群數 = 題數
python cvat/scripts/review/phase2_frames.py --seed 0                                    # -> cvat/outputs/review/phase2/
python cvat/scripts/review/recover_candidates.py --conf 0.10                            # 整張幀＋重疊切塊推論，找沒被框到的物件
python cvat/scripts/review/suggest_masks.py --min-conf 0.5                              # -> phase2/masks_suggested/<camera>.json
python cvat/scripts/review/propagate_labels.py backtest --round train_r2                # 留一法回測各規則的精確度
```

## 同步與寫回

`apply_corrections.py` 把修正 CSV（`track_id,action,new_label,reason`；`delete` 或 `relabel`）套用回 CVAT，先自動備份。訓練標籤覆核的同步由 `sync_train_pilot.sh` 一次完成：`sync_train_pilot_review.py plan` 產生 `final_<UTC>.json` → `apply_train_pilot_review.py` 寫回（先備份，快照後在 CVAT 改過的幀列為衝突、不覆寫）→ `fetch_train_pilot.py` 新快照 → `sync_train_pilot_review.py build-data`。`train_pilot_review.py` 是覆核頁與寫回腳本共用的純邏輯，不依賴 cv2／cvat_sdk。`apply_prelabel.py` 把 `prelabel_round.py prefill` 的新底稿寫進沒有答案、也沒被改過的幀。

```bash
cvat/.venv/bin/python cvat/scripts/review/apply_corrections.py --task-id 3 \
  --corrections cvat/outputs/review/corrections.csv --dry-run           # 先確認刪除與改類別數量，再拿掉 --dry-run 正式套用
cvat/scripts/review/sync_train_pilot.sh cvat/outputs/review/train_pilot/db_dump_<UTC>.json   # REVIEW_ROUND 選擇輪次（預設 train_pilot）
python cvat/scripts/review/sync_train_pilot_review.py plan --answers cvat/outputs/review/train_pilot/db_dump_<UTC>.json   # 單獨執行 plan
cvat/.venv/bin/python cvat/scripts/review/apply_train_pilot_review.py --dry-run   # 預設用最新的 final_*.json
REVIEW_ROUND=train_r2 cvat/.venv/bin/python cvat/scripts/review/apply_prelabel.py --name r2_prelabel_v1 --dry-run
```

> **注意**：覆核進行中不要在 CVAT 改同一個 task，快照之後改過的幀寫回時會被跳過。寫回後要繼續覆核，先重新抓快照再重開頁面；`apply_prelabel.py` 之後也要跑 `fetch_train_pilot.py` 與 `sync_train_pilot_review.py build-data`。

## Nuclio 自動標註函式

`scripts/deploy.sh` 把 `serverless/pytorch/ultralytics/yolo11/nuclio/`（函式名稱 `pth-safetrajai-yolo11-detector`，`function-gpu.yaml`）部署到本機 CVAT；部署前會把 `models/detection/yolo11x_base.pt` 複製進函式目錄。`main.py` 與 `model_handler.py` 是函式本體（推論邏輯與 `safetrajai` 的 detector 一致），不是人會執行的 CLI。

```bash
bash cvat/scripts/deploy.sh > runs/tools/cvat_nuclio/deploy_<日期>.log 2>&1   # 需要含 serverless 疊加檔啟動的 CVAT 與 cvat/bin/nuctl；建映像約 10～20 分鐘
```

## 設定參考（Configuration）

| 設定檔／參數 | 預設值 | 用途 |
| --- | --- | --- |
| `cvat/.venv/` | python3.10＋`cvat-sdk==2.79.0` | CVAT SDK 腳本的獨立 venv（沒有 cv2）；不能搬移，換位置要重建 |
| `CVAT_URL`、`CVAT_USERNAME`、`CVAT_PASSWORD` | 環境變數或 repo 根目錄 `.env` | CVAT 連線；腳本不印出密碼 |
| `REVIEW_ROUND` | `train_pilot` | 選擇 `dataset/detection/sources/annotated/review/<round>` 與 `cvat/outputs/review/<round>` |
| `backup_cvat_task.py --interval` / `--keep` | `600` / `10` | 監看間隔（秒）與每個任務保留的最近備份數（另保留每天最後一份） |
| `cvat/outputs/review/server_token` | — | 各覆核網頁共用的存取權杖 |
| 覆核網頁預設埠 | 8766 / 8767 / 8768 / 8770 / 8771 / 8772 | `serve_review.py` / `serve_audit.py` / `serve_masks.py` / `serve_person_review.py` / `serve_fp_review.py` / `review_server.py` |
| `cvat/bin/nuctl` | 1.16.3 | 版本要與 `quay.io/nuclio/dashboard` 映像一致 |
| CVAT 網址 | `http://localhost:8080` | traefik 只接受 `Host: localhost` |
| `cvat/deploy/docker-compose.override.yml` | 停用 `cvat_vector` | 啟動時放在最後一個 `-f`：`docker compose -p cvat -f docker-compose.yml -f components/serverless/docker-compose.serverless.yml -f ../docker-compose.override.yml up -d`（在 `cvat/deploy/cvat/` 執行） |
| `cvat/data/backups/` | — | CVAT task 備份、`backup.log`、`state.json`、`watch.pid` |
| `cvat/data/imports/`、`cvat/data/exports/` | 空 | 準備匯入 CVAT 的檔案、從 CVAT 匯出的原始 dataset zip（目前沒有腳本寫入） |
| `cvat/outputs/review/` | — | 覆核快照、答案、候選清單與覆核網頁權杖 |

### 目錄搬移對照（2026-12-30）

dated reports 與舊紀錄仍使用舊路徑，對照如下：

| 舊路徑 | 新路徑 |
| --- | --- |
| `cvat/review/` | `cvat/scripts/review/` |
| `cvat/nuclio/deploy.sh` | `cvat/scripts/deploy.sh` |
| `cvat/nuclio/yolo11_detector/` | `cvat/serverless/pytorch/ultralytics/yolo11/nuclio/` |
| `cvat/deploy/cvat_client_venv/` | `cvat/.venv/`（重建，舊 venv 隔離在 `temp/cvat_client_venv_20261230/`） |
| `runs/detection/label_review/` | `cvat/outputs/review/` |
| `dataset/detection/sources/annotated/cvat_backups/`（更早為 `sources/cvat_backups/`、`human/cvat_backups/`） | `cvat/data/backups/` |

## 疑難排解（Troubleshooting）

- **環境重啟後 CVAT 任務全部消失** — Docker 資料不在掛載磁碟上。重新部署後用 CVAT 的 Create from backup（或 SDK `client.tasks.create_from_backup(<zip>)`）從 `cvat/data/backups/` 最新的 zip 還原；Nuclio 函式映像也要重跑 `deploy.sh`。
- **`ensure_backup_watch.sh` 印出 `WARNING: last CVAT backup failed`** — 上一輪備份失敗（`BACKUP_FAILED`），檢查 `cvat/data/backups/backup.log`；下次成功時標記會自動刪除。
- **`compose up -d` 因 `cvat_vector` 掛載 `vector.toml` 失敗而 exit 1** — 內嵌 Docker 無法掛載 `/mnt/moris` 的檔案。啟動時加上 `-f ../docker-compose.override.yml`（2026-12-30 起，把 `cvat_vector` 放進 `disabled` profile），不影響標註。
- **瀏覽器打不開 CVAT 網頁** — `cvat_ui` 可能是停止的，用 `docker compose ... start cvat_ui` 啟動（見 guide.md）；用 pod 名稱連線會 404，要經由 `http://localhost:8080`。
- **寫回時部分幀列為衝突** — 快照之後在 CVAT 改過的幀不會被覆寫；重新抓快照、重開覆核頁再處理。
- **CVAT SDK 印出 `SDK version` 警告** — SDK 與伺服器版本不同時出現，`sync_train_pilot.sh` 會濾掉這行；不影響執行。

CVAT 部署與操作細節見 [`document/detection/guide.md`](../document/detection/guide.md)，歷史紀錄見 [`document/detection/reports/`](../document/detection/reports/finetune-plan.md)。
