# 偵測資料與微調（Detection）：How to Use

這個任務從原始 CCTV 影片取樣、產生偽標籤，經 CVAT 與本機覆核頁修正後匯出 YOLO 微調資料集，再訓練、評估偵測器，並以精煉輪次（iterative label refinement）用自動檢查擴充訓練標籤，最後做多架構比較與評測報告。
輸入：`dataset/raw/videos/` 原始影片、`models/detection/yolo11x_base.pt` 基準模型、CVAT 標註。輸出：`dataset/detection/<version>/`（YOLO 訓練集）、`dataset/detection/eval/{fair_val,refine_val}/`（固定評估集）、`dataset/detection/sources/`（標註來源）、`runs/detection/finetune/`（訓練、評估與精煉紀錄）。
CVAT 端的工具（建任務、備份、覆核頁、寫回）見 [`cvat/HOW-to-USE.md`](../../cvat/HOW-to-USE.md)。

---

## 目錄

1. [快速開始](#快速開始quick-start)
2. [流程總覽](#流程總覽)
3. [步驟 1：取樣與偽標籤](#步驟-1取樣與偽標籤)
4. [步驟 2：建立覆核底稿](#步驟-2建立覆核底稿)
5. [步驟 3：CVAT／本機覆核輪次](#步驟-3cvat本機覆核輪次)
6. [步驟 4：匯出訓練集](#步驟-4匯出訓練集)
7. [步驟 5：訓練與評估](#步驟-5訓練與評估)
8. [步驟 6：精煉輪次](#步驟-6精煉輪次)
9. [步驟 7：多架構比較與評測報告](#步驟-7多架構比較與評測報告)
10. [遷移工具（已執行，僅供重現）](#遷移工具已執行僅供重現)
11. [設定參考（Configuration）](#設定參考configuration)
12. [疑難排解（Troubleshooting）](#疑難排解troubleshooting)

---

## 快速開始（Quick start）

> **前置條件**：在 repo 根目錄執行，使用 conda env `track_eval`（`/mnt/moris/miniconda3/envs/track_eval/bin/python`）。人工標籤集 `hl_v1` 與 `refine_val` 已建立，參考偵測模型的分數已寫入 `runs/detection/finetune/refine/state.json`。下面是一輪精煉的最短指令鏈。

```bash
python document/detection/scripts/refine/refine_round.py check --export <ft_rN>                 # 預覽一致性檢查要解碼的幀數
python document/detection/scripts/refine/refine_round.py check --export <ft_rN> --run           # 讀原始影片，寫出每個框的 stable/suspect/low
python document/detection/scripts/refine/refine_round.py export --name <ft_rN+1> --base <ft_rN> --labels hl_v1 --run   # 下一輪訓練集
python document/detection/scripts/refine/refine_round.py train --export <ft_rN+1>               # 一次策略嘗試（當機會自動續跑）
python document/detection/scripts/refine/refine_round.py eval --trial <rN_tK>                   # 在 tune / refine_val / fair_val 三個評估集上評估
python document/detection/scripts/refine/refine_round.py decide --trial <rN_tK>                 # 依門檻判定並更新 state 與 trials.jsonl
```

---

## 流程總覽

| 步驟 | 指令 | 輸入 | 輸出 | 下一步 |
| --- | --- | --- | --- | --- |
| 1 | `sample_and_pseudolabel.py` | `config/datasets.yaml` 的 `detection_source` 影片 | `dataset/detection/sources/pseudo/<version>/` | `track_pilot_videos.py` |
| 1 | `track_pilot_videos.py` | 同一份 10 支影片 | `runs/detection/label_review/pilot_v1_tracking/` | 匯入 CVAT |
| 1 | `mine_person_frames.py` | 原始影片（排除評估鏡頭） | `runs/detection/label_review/person_candidates.json` | person 覆核 |
| 2 | `build_fair_val.py` | pilot_v1 驗證序列 | `dataset/detection/eval/fair_val/` | `create_fair_val_task.py` |
| 2 | `build_train_pilot.py` | pilot_v1 訓練鏡頭的幀 | `dataset/detection/sources/review/<round>/` | `create_train_pilot_task.py` |
| 2 | `prelabel_round.py` | 已完成的覆核幀 | 暫時底稿 `prefill_<name>.json` | `apply_prelabel.py` |
| 3 | `propagate_person_answers.py` | person 覆核答案 | `runs/detection/label_review/person_verdicts.json` | `export_training_set.py` |
| 4 | `export_training_set.py` | CVAT 快照、遮罩、偽標籤 | `dataset/detection/<version>/` | `train_finetune.py` |
| 4 | `export_human_override.py` | 既有 export、人工標籤 | 新 export（人工幀覆蓋） | `train_finetune.py` |
| 4 | `compare_label_style.py` | tune GT、export | 風格與門檻報告 JSON | 決定是否採用 export |
| 5 | `train_finetune.py` | export | `runs/detection/finetune/<name>/` | `eval_finetune.py` |
| 5 | `eval_finetune.py` | 權重、export 或三個評估集 | `results.json` 或單一 JSON | `count_detection_errors.py`／`decide` |
| 5 | `count_detection_errors.py` | 權重、export | `errors.json`、`fp_*.json` | `serve_fp_review.py` |
| 5 | `wise_ft.py` | 基準與微調權重 | 混合後的 checkpoint | `eval_finetune.py` |
| 6 | `refine_round.py` | 人工標籤、export、評估結果 | `dataset/detection/sources/human_labels/`、`runs/detection/finetune/refine/` | 下一輪 |
| 6 | `consistency_check.py` | 標籤產生模型、export | `<sequence>.jsonl` | `agent-prepare` |
| 6 | `agent_verdicts.py` | 可疑框 | 拼圖、`batch_<k>.json`、`agent_cache.jsonl` | `export` |
| 7 | `bench_detectors.py` | 訓練清單、export | `runs/detection/finetune/bench/<model>/` | `build_eval_report.py` |
| 7 | `build_eval_report.py` | 精煉與比較的 JSON | 評測報告 md／html | — |
| — | `migrate_detection_layout.py` | 舊版 `dataset/detection/` | 版本式結構 | — |

## 步驟 1：取樣與偽標籤

`sample_and_pseudolabel.py` 從 9 支鏡頭挑出的 10 個檔案依固定秒數取樣，用基準模型產生單幀偽標籤；`track_pilot_videos.py` 對同一份清單跑完整逐幀 class-aware 追蹤，產生帶 track ID 的 MOT 檔，供匯入 CVAT。`mine_person_frames.py` 從原始影片挖出含行人的幀，作為補充 person 標籤的候選。

```bash
python document/detection/scripts/data/sample_and_pseudolabel.py --interval-sec 1.0 --version pilot_v2   # 取樣間隔（預設 1.5 秒）與版本名稱
python document/detection/scripts/data/track_pilot_videos.py                                            # 無參數，輸出到 runs/detection/label_review/pilot_v1_tracking/
python document/detection/scripts/data/mine_person_frames.py --seconds 1 --seconds-c000054 3            # C000054 有 31 支長影片，另設間隔
```

> **注意**：`mine_person_frames.py` 永遠不讀評估鏡頭（C000025，以及 `--exclude` 預設的 C000012、C000056）。

`build_pseudo_pool.py select` 為「讓其他偵測器追上基準模型」的偽標籤資料挑幀（只讀檔案，不載入模型、不用 GPU）：每支原始影片約每 2 秒取一幀，排除訓練、驗證、`fair_val`、`refine_val` 已用幀的前後 5 幀，整支排除驗證鏡頭，挖掉評估片段與其前後緩衝，並限制單一鏡頭的張數。輸出 `dataset/detection/sources/pseudo/<version>/selection.json`，供之後的標註步驟使用。

```bash
python document/detection/scripts/data/build_pseudo_pool.py select --version pl1 \
    --exclude-camera C000012 C000056 \
    --skip C000025:20251209145630:461-582 \
    --cap C000054=2500
# --exclude-camera：驗證用鏡頭，整支排除
# --skip：評估片段（原始影片第 486 到 557 幀）加前後各 25 幀緩衝
# --cap：C000054 的 31 個檔只算一個鏡頭，限制張數避免資料過度集中
```

> **注意**：此腳本與 `mine_person_frames.py` 不同，會讀 C000025 的原始影片（使用者 2026-12-30 同意，評估片段本身已排除）。這是同一個鏡頭、不同時段的幀，不是獨立場景，用它訓練後的追蹤分數不能當成對未見鏡頭的泛化結果。

`build_pseudo_pool.py label` 用基準模型（預設 `models/detection/yolo11x_base.pt`，imgsz 640）標註挑好的幀，**會載入模型並使用 GPU**：信心 ≥ `--label-conf` 的框成為標籤，介於 `--ignore-conf` 與 `--label-conf` 之間的框塗灰（114）且不給標籤，低於 `--ignore-conf` 的框不使用；落在鏡頭遮罩內的標籤被丟棄，遮罩區同樣塗灰。輸出 `images/`、`labels/`、`manifest.csv` 與 `label_record.json`（參數、各類別框數、含各類別的張數、遮罩丟棄數）。

```bash
python document/detection/scripts/data/build_pseudo_pool.py label --version pl1 --limit 50 --name probe   # 先用 50 幀測速，輸出到 probe/
python document/detection/scripts/data/build_pseudo_pool.py label --version pl1                            # 全部幀，輸出到 labelled/
# --limit：只標註這麼多幀，平均分散在整份挑幀結果上；測速用
# --name：輸出資料夾名稱，測速與正式不要共用
# --label-conf 0.5 --ignore-conf 0.25：預設值；--overwrite 才會覆蓋已存在的輸出
```

> **注意**：C000025 與 C000026 沒有鏡頭遮罩設定，這兩個鏡頭的標籤不會被遮罩丟棄。

## 步驟 2：建立覆核底稿

`build_fair_val.py` 從 C000012、C000056 的驗證序列平均抽幀，產生公平鏡頭評估 GT 的基準模型底稿（建一次）。`build_train_pilot.py` 從訓練鏡頭挑出主動（active）與隨機（random）兩部分的幀，底稿帶 `low_conf`／`overlap`／`check_class` 旗標；`--random 0` 是只用主動分數的後續輪次。`prelabel_round.py` 用已覆核的幀訓練暫時底稿模型，確認比基準模型需要更少修改後，替還沒開啟的幀產生新底稿；它不是微調候選。

```bash
python document/detection/scripts/data/build_fair_val.py --per-camera 50                     # 每支鏡頭抽 50 幀；--conf / --low-conf 控制底稿門檻
python document/detection/scripts/data/build_train_pilot.py --active 75 --random 75          # 試點：主動 75 + 隨機 75 幀
python document/detection/scripts/data/build_train_pilot.py --active 850 --random 0 \
  --out dataset/detection/sources/review/train_r2 \
  --exclude-manifest dataset/detection/sources/review/train_pilot/manifest.csv \
  --take-all C000043 C000085                                                                 # 第二輪：排除已覆核幀，指定鏡頭全取
python document/detection/scripts/data/prelabel_round.py export --name r2_prelabel_v1        # 人工標籤 -> 暫時模型的訓練集（每段序列保留約 1/5 當比較）
python document/detection/scripts/train/train_finetune.py --export r2_prelabel_v1 --name r2_prelabel_v1 --optimizer AdamW --lr0 1e-4 --freeze 10 --epochs 30
python document/detection/scripts/data/prelabel_round.py compare --name r2_prelabel_v1       # 保留幀上比較基準模型與暫時模型各需幾次修改
python document/detection/scripts/data/prelabel_round.py prefill --name r2_prelabel_v1       # 產生 dataset/detection/sources/review/<round>/prefill_<name>.json
```

> **注意**：底稿在上傳前會過濾跨類別重疊框（IoU ≥ `--overlap-iou`），每輪 CVAT 標註前都要做。訓練用的 CVAT 任務一律帶 `ignore` 標籤，評估 GT 的任務不帶（見 [`guide.md`](guide.md#偵測標註規則類別邊界)）。

## 步驟 3：CVAT／本機覆核輪次

底稿建好後，用 `cvat/review/` 的腳本建 CVAT 任務、在覆核頁修正、寫回 CVAT 並備份，完整指令見 [`cvat/HOW-to-USE.md`](../../cvat/HOW-to-USE.md)。挖掘的 person 候選由 `serve_person_review.py` 覆核，再用 `propagate_person_answers.py` 以 DINOv2 外觀相似度把人工答案延伸到相似框；門檻以留一法（leave-one-out）校準，低於門檻的框留待人工。

```bash
python document/detection/scripts/data/propagate_person_answers.py --min-agreement 0.95   # 複製判決需達到的留一法一致率
```

## 步驟 4：匯出訓練集

`export_training_set.py` 把 CVAT 快照匯出成 YOLO 微調資料集，依序列切分（`--val` 預設 C000012、C000056），套用鏡頭遮罩並把 `ignore` 框塗灰（114）；`--base-labels`、`--labels-weights` 改用基準模型預測或一致性檢查結果當訓練標籤。`export_human_override.py` 複製一份 export，把人工覆核過的幀換成人工標籤（以硬連結共用其餘檔案）。`compare_label_style.py` 以基準模型為共同尺度，比較 export 與 cctv_all8_v1 tune GT 的標註風格（`style`），或檢查偽標籤門檻（`thresholds`）。

```bash
python document/detection/scripts/data/export_training_set.py --version ft_v3 \
  --restore-group-deleted runs/detection/label_review/backups/task3_pre_corrections_20261113T033126Z.json \
  --mined-person-frames                                                                      # 群框刪除幀塗灰保留，加入挖掘的 person 幀
python document/detection/scripts/data/export_human_override.py --base ft_e0 --name ft_e2 --round train_r2   # 用覆核輪次的人工幀覆蓋
python document/detection/scripts/data/export_human_override.py --base ft_e2 --name ft_r1 --labels hl_v1 --split train   # 改用凍結的人工標籤集
python document/detection/scripts/refine/compare_label_style.py style --out runs/detection/finetune/style/gt_tune.json   # GT 的風格基準
python document/detection/scripts/refine/compare_label_style.py style --export v5a --split train --max-images 800 \
  --reference runs/detection/finetune/style/gt_tune.json --previous runs/detection/finetune/style/ft_v3_train.json \
  --out runs/detection/finetune/style/v5a_train.json                                         # 與 GT 的距離、是否比上一版更接近
python document/detection/scripts/refine/compare_label_style.py thresholds --out runs/detection/finetune/style/thresholds_tune.json
```

> **注意**：評估鏡頭 C000025 不能出現在匯出的 manifest；`compare_label_style.py` 只讀 cctv_all8_v1 的 tune split，holdout 會被拒絕。細部規則見 [`dataset-build-rules.md`](dataset-build-rules.md)。

## 步驟 5：訓練與評估

`train_finetune.py` 在 export 上微調並寫 `train_record.json`；`eval_finetune.py` 以最後一個 epoch 的 `weights/last.pt` 在 export 驗證集上逐鏡頭比較多組權重，`--sets` 則一次評估 tune、refine_val、fair_val 三個評估集。`count_detection_errors.py` 以固定信心門檻計算誤報與漏框，`--dump-fp` 輸出給 `serve_fp_review.py` 抽查。`wise_ft.py` 把微調權重與起始權重線性混合（WiSE-FT），檢查退步的微調能否不重訓就救回。

```bash
nohup python document/detection/scripts/train/train_finetune.py --export ft_v3 --name ft_v3_e0 \
  --optimizer AdamW --lr0 0.0002 --workers 0 --epochs 50 --patience 50 \
  > runs/detection/finetune/ft_v3_e0.log 2>&1 &                                              # 長時間執行，放背景
python document/detection/scripts/train/train_finetune.py --export ft_v3 --name ft_v3_e0 --resume   # 當機後從 weights/last.pt 接續
python document/detection/scripts/train/eval_finetune.py --export ft_v3 --out runs/detection/finetune/eval_v3c \
  base=models/detection/yolo11x_base.pt v3_e0=runs/detection/finetune/ft_v3_e0/weights/last.pt   # name=path 成對
python document/detection/scripts/train/eval_finetune.py --sets tune refine_val fair_val --imgsz 640 \
  --out runs/detection/finetune/refine/eval/base.json base=models/detection/yolo11x_base.pt     # 三個評估集，--out 是單一 JSON
python document/detection/scripts/data/count_detection_errors.py --export ft_v3 --out runs/detection/finetune/errors_v3 \
  --dump-fp person base=models/detection/yolo11x_base.pt                                     # 門檻預設 0.15 / 0.25 / 0.5
python document/detection/scripts/train/wise_ft.py --tuned runs/detection/finetune/ft_v2_e0/weights/best.pt \
  --alpha 0.5 --out runs/detection/finetune/wise/e0_a050.pt                                  # alpha 0 = 基準，1 = 微調
```

> **注意**：`--optimizer` 保持 auto 時 Ultralytics 會忽略 `--lr0`，要明確指定 AdamW。評估前先確認 run 資料夾裡有 `train_record.json`，代表所有 epoch 都跑完。

## 步驟 6：精煉輪次

`refine_round.py` 驅動精煉輪次：凍結人工標籤集、建立精煉驗證集、記錄參考偵測模型分數，之後每輪做一致性檢查、子代理判斷可疑框、匯出下一輪訓練集，再以 train／eval／decide 跑策略嘗試（每輪最多 8 次，被接受就結束該輪）。`consistency_check.py` 以多尺度、水平翻轉與前後 ±2 幀把每個框判為 `stable`、`suspect` 或 `low`；`agent_verdicts.py` 產生可疑框的 12 格拼圖並驗證子代理寫回的 `verdict_<k>.json`，子代理依 `agent_verdict_prompt.md` 的類別定義與 8 種判斷作答。

```bash
python document/detection/scripts/refine/refine_round.py labels --name hl_v1                 # 凍結人工標籤集並切出精煉驗證幀（版本不會被覆寫）
python document/detection/scripts/refine/refine_round.py refine-val --labels hl_v1           # -> dataset/detection/eval/refine_val/
python document/detection/scripts/refine/refine_round.py reference --eval runs/detection/finetune/refine/eval/base.json --model base   # 參考分數寫入 state.json
python document/detection/scripts/refine/refine_round.py check --export ft_r1 --run          # 一致性檢查（不加 --run 只預覽）
python document/detection/scripts/refine/consistency_check.py --weights models/detection/yolo11x_base.pt --export ft_r1 \
  --sequence C000043_20250514071352 --out runs/detection/finetune/refine/check/C000043_20250514071352.jsonl   # 單一序列直接執行
python document/detection/scripts/refine/refine_round.py agent-prepare --check <check/*.jsonl> --weights <label 模型> \
  --labels hl_v1 --name <batch 名稱> --limit <框數> --run                                     # 產生 batch_<k>.png / batch_<k>.json
# 子代理依 document/detection/scripts/refine/agent_verdict_prompt.md 判斷，寫出 verdict_<k>.json
python document/detection/scripts/refine/refine_round.py agent-collect --name <batch 名稱>   # 驗證後寫入 agent_cache.jsonl
python document/detection/scripts/refine/refine_round.py agent-calibrate --check <check/*.jsonl> --weights <label 模型> --labels hl_v1   # -> calibration.json
python document/detection/scripts/refine/refine_round.py export --name ft_r2 --base ft_r1 --labels hl_v1 --budget-boxes <框數> --run
python document/detection/scripts/refine/refine_round.py train --export ft_r2 --lr0 <lr> --freeze <N> --human-repeat <N> --auto-ratio <比例>   # --smoke NAME 只做流程檢查
python document/detection/scripts/refine/refine_round.py eval --trial r2_t2
python document/detection/scripts/refine/refine_round.py decide --trial r2_t2               # 被接受時另跑追蹤比較；--no-track 略過
python document/detection/scripts/refine/refine_round.py track --model <權重> --subset tune  # ByteTrack / BoT-SORT 情境的 HOTA -> track_eval.json
python document/detection/scripts/refine/refine_round.py seed1 --trial r2_t2                 # 正式驗收前補跑 seed 1（同一份訓練清單，不計入嘗試次數）
python document/detection/scripts/refine/refine_round.py eval --trial r2_t2_s1                # 評估 seed 1
python document/detection/scripts/refine/refine_round.py decide-seed1 --model r2_t2           # 以同一組門檻判定，通過才記入 seed1_passed
python document/detection/scripts/refine/refine_round.py accept --model r2_t2                 # 正式驗收：保留序列三情境，ByteTrack 整體 HOTA 判定（共 3 次機會，開始即計 1 次）
```

> **注意**：判定門檻（`decide()`）：`refine_val` 與 `tune` 以 mAP50、`fair_val` 以 mAP50-95 判定，細節見 [`reports/finetune-plan.md`](reports/finetune-plan.md) 第 8.2 節。holdout 只供正式驗收，策略嘗試使用會被拒絕。

## 步驟 7：多架構比較與評測報告

`bench_detectors.py run` 用各模型自己的 conda 環境（`det_bench`；YOLOv13 用 `det_bench_v13`）執行共用的 `train_finetune.py` 與 `eval_finetune.py`，記錄套件版本、參數量與延遲；`class-count`、`measure` 是內部子命令。`build_eval_report.py` 只讀上述各步驟的 JSON，產生評測報告 markdown 與 html。

```bash
python document/detection/scripts/train/bench_detectors.py run --model yolo12n_smoke --export ft_r2 \
  --train-list runs/detection/finetune/refine/lists/r2_t2.txt                                # --model 可選 rtdetr_x / yolo11x_coco / yolo12n_smoke / yolo12x / yolo26x / yolov13x
python document/detection/scripts/train/build_eval_report.py                                 # 預設寫 models/detection/評測報告_標籤精煉與多架構比較.md 與 runs/detection/finetune/refine/report/index.html
```

> **注意**：`track_eval` 固定 `ultralytics==8.3.141`，`det_bench` 是 8.4.253；同一份權重在兩個版本的驗證程式下 mAP 不同，排名只在同一個驗證程式內比較。

## 遷移工具（已執行，僅供重現）

`migrate_detection_layout.py` 把 `dataset/detection/` 從功能式結構（`exports/`、`human/`、`refine/`、`pseudo/`）改成版本式結構（`<version>/`、`eval/`、`sources/`、`temp/`），只用同磁碟改名，不複製、不刪除。

```bash
python document/detection/scripts/migrate/migrate_detection_layout.py            # dry run：印出計畫與檔案數
python document/detection/scripts/migrate/migrate_detection_layout.py --apply    # 執行搬移並寫 sources/migration_moves.json
```

## 設定參考（Configuration）

| 設定檔／參數 | 預設值 | 用途 |
| --- | --- | --- |
| `models/detection/yolo11x_base.pt` | `train_finetune.py --weights` 預設 | 基準模型，也是第 1 輪精煉的參考偵測模型與標籤產生模型 |
| `config/datasets.yaml` 的 `detection_source` | — | `sample_and_pseudolabel.py` 的影片來源 |
| `config/tracking/botsort_reid_timm.yaml` | `--track-config` 預設 | `track_pilot_videos.py`、`sample_and_pseudolabel.py` 的追蹤設定 |
| `config/detection_masks/<camera>.json` | — | 鏡頭遮罩（排除區），匯出時塗灰；`--no-masks`、`--no-val-masks` 可關閉 |
| `export_training_set.py --val` | `C000012 C000056` | 驗證序列；其餘序列為訓練 |
| `export_training_set.py --mask-drop-ratio` | `0.5` | 框面積在遮罩內達此比例就丟棄 |
| `build_fair_val.py --conf` / `--low-conf` | `0.1` / `0.3` | 底稿保留門檻與 `low_conf` 旗標門檻 |
| `--overlap-iou` | `0.7` | 跨類別重疊過濾門檻（`safetrajai.detection.prefill`） |
| `train_finetune.py --epochs` / `--imgsz` / `--batch` / `--patience` | `50` / `640` / `16` / `20` | 訓練設定 |
| `train_finetune.py --workers` | `8` | dataloader workers；訓練 segfault 時調低 |
| `count_detection_errors.py --conf` | `0.15 0.25 0.5` | 計數用信心門檻；0.15 對應追蹤器的 person 門檻 |
| `runs/detection/finetune/refine/state.json` | — | 精煉狀態：參考分數、已接受模型與輪次 |
| `runs/detection/finetune/refine/r<N>/trials.jsonl` | — | 每次策略嘗試的紀錄 |
| 評估鏡頭 | `C000025 C000012 C000056` | 不可用於訓練或子代理判斷 |

## 疑難排解（Troubleshooting）

- **訓練途中隨機 segfault** — 根本原因未查明（`CUDA_LAUNCH_BLOCKING=1` 無效）。用同一個指令加 `--resume` 從 `weights/last.pt` 接續，或調低 `--workers`；`refine_round.py train` 內建續跑迴圈，當機後自動從 `weights/last.pt` 接續，沒有 checkpoint 時從頭重跑。評估前確認有 `train_record.json`。
- **訓練或評估遲遲不開始** — `refine_round.py` 與 `bench_detectors.py` 會先等其他工作釋放 GPU 記憶體（`wait_for_gpu`，每 60 秒檢查一次，使用量低於 2000 MiB 才開始），不會停掉其他程式；等待是正常的。
- **出現 `refused:` 並結束** — 評估鏡頭（C000025、C000012、C000056）的幀不可進入訓練幀或子代理判斷，`refine_round.py` 與 `export_human_override.py` 遇到時會拒絕執行（`agent_verdicts.py` 則直接排除這些幀）；確認輸入沒有包含這些鏡頭。
- **CVAT SDK 印出 `SDK version` 警告** — `cvat_client_venv` 的 SDK 與伺服器版本不同時會出現，`sync_train_pilot.sh` 會濾掉這行；不影響執行。

標註類別邊界與 CVAT 操作見 [`guide.md`](guide.md)，資料集製作規則見 [`dataset-build-rules.md`](dataset-build-rules.md)，歷史紀錄與決策見 [`reports/`](reports/finetune-plan.md)。
