> 快照：2026-12-24 15:51 由 `document/detection/scripts/train/build_eval_report.py` 產生的 `models/detection/評測報告_標籤精煉與多架構比較.md`（不在 git 內），原文照錄。`r2_t2` 當時已通過試驗關卡，尚未通過 holdout 正式驗收（task 9.3）；之後的更新以原檔或新的 reports 紀錄為準。

# 評測報告：標籤精煉與多架構比較

產生日期：2026-12-24（由 `document/detection/scripts/train/build_eval_report.py` 讀取各步驟 JSON 產生）

## 1. 基本設定

- 訓練資料：匯出版本 `v2.1.0`，訓練清單 `refine/lists/r2_t2.txt`（2,824 張）；驗證集為 `v2.1.0` 的 `images/val`。
- 評估集：`tune`（C000025）、`refine_val`（397 張）、`fair_val`（100 張，C000012 與 C000056，獨立標註）；三個評估鏡頭都不在訓練資料內。
- 指標：mAP50-95 與 mAP50，輸入解析度 640。`tune` 與 `refine_val` 的標準答案是參考模型自己的預測框，只作輔助；`fair_val` 是獨立標註，作為主要比較依據。
- 微調模型 `r2_t2`：起點為 `yolo11x_base`，50 epochs，AdamW、lr0 1e-5，凍結前 10 層並凍結 BatchNorm，人工幀重複 3 次，自動標籤比例 1.0，seed 0。
- 多架構模型：官方 COCO 權重起點，100 epochs，不凍結，imgsz 640，seed 0，batch 16（YOLOv13x 為 8）。
- 驗證程式：**8.3.x**（`track_eval`，Ultralytics 8.3.141；YOLOv13x 在 `det_bench_v13`，8.3.63，兩者對同一權重結果相同）與 **8.4.253**（`det_bench`）。

## 2. 精煉結果（參考模型與 r2_t2）

驗證程式 8.3.x：

| 模型 | tune mAP50-95 | tune mAP50 | refine_val mAP50-95 | refine_val mAP50 | fair_val mAP50-95 | fair_val mAP50 |
|---|---|---|---|---|---|---|
| yolo11x_base（參考） | 0.8719 | 0.9819 | 0.5349 | 0.5832 | 0.5086 | 0.5500 |
| r2_t2（微調） | 0.7953 | 0.9625 | 0.5854 | 0.7065 | 0.5390 | 0.6481 |

調參序列（C000025）追蹤驗證，整體 HOTA / IDSW：

| 模型 | ByteTrack | BoTSORT 無 Re-ID | BoTSORT 有 Re-ID |
|---|---|---|---|
| yolo11x_base（參考） | 0.7870 / 17 | 0.8449 / 7 | 0.8349 / 17 |
| r2_t2（微調） | 0.7766 / 21 | 0.8279 / 14 | 0.8175 / 27 |

## 3. 多架構比較

### 3.1 驗證程式 8.3.x

| 模型 | tune mAP50-95 | tune mAP50 | refine_val mAP50-95 | refine_val mAP50 | fair_val mAP50-95 | fair_val mAP50 |
|---|---|---|---|---|---|---|
| r2_t2（微調） | 0.7953 | 0.9625 | 0.5854 | 0.7065 | 0.5390 | 0.6481 |
| YOLO11x（COCO） | 0.4736 | 0.6727 | 0.5321 | 0.6748 | 0.4320 | 0.5616 |
| YOLOv13x | 0.4606 | 0.6492 | 0.5311 | 0.6682 | 0.4249 | 0.5487 |
| YOLO12x | 0.4384 | 0.6065 | 0.5159 | 0.6538 | 0.4059 | 0.5133 |
| RT-DETR-x | 0.3474 | 0.5076 | 0.4445 | 0.5645 | 0.3215 | 0.4320 |
| YOLO26x | — | — | — | — | — | — |

「—」表示該驗證程式無法載入此架構。

### 3.2 驗證程式 8.4.253

| 模型 | tune mAP50-95 | tune mAP50 | refine_val mAP50-95 | refine_val mAP50 | fair_val mAP50-95 | fair_val mAP50 |
|---|---|---|---|---|---|---|
| r2_t2（微調） | 0.7818 | 0.9569 | 0.5794 | 0.7035 | 0.5320 | 0.6452 |
| YOLO11x（COCO） | 0.3899 | 0.5618 | 0.4748 | 0.6208 | 0.3696 | 0.5014 |
| YOLOv13x | — | — | — | — | — | — |
| YOLO12x | 0.3819 | 0.5427 | 0.4653 | 0.6085 | 0.3675 | 0.4794 |
| RT-DETR-x | 0.3636 | 0.5314 | 0.4980 | 0.6380 | 0.3379 | 0.4526 |
| YOLO26x | 0.3901 | 0.5481 | 0.5229 | 0.6698 | 0.3976 | 0.5213 |

同一份權重在兩種驗證程式版本下分數不同，兩個表之間不可直接比較；排名以同一個表內為準。

## 4. 追蹤比較（調參序列 C000025）

| 偵測模型 | ByteTrack HOTA | ByteTrack IDSW | BoTSORT 無 Re-ID HOTA | BoTSORT 無 Re-ID IDSW | BoTSORT 有 Re-ID HOTA | BoTSORT 有 Re-ID IDSW |
|---|---|---|---|---|---|---|
| yolo11x_base（參考） | 0.7870 | 17 | 0.8449 | 7 | 0.8349 | 17 |
| r2_t2（微調） | 0.7766 | 21 | 0.8279 | 14 | 0.8175 | 27 |
| YOLO11x（COCO） | 0.6766 | 15 | 0.7170 | 13 | 0.7114 | 23 |

## 5. 模型基本資料

| 模型 | 環境 | Ultralytics | 參數量 | 延遲 ms（含前後處理） | 訓練 epochs | 起點權重 sha256 | 訓練後權重 sha256 |
|---|---|---|---|---|---|---|---|
| r2_t2（微調） | det_bench | 8.4.253 | 145,584,066 | 8.44 | 50 | `823ac535c8dbbe13c83cf669ee90c0b6de6ba744f932e3ff4ab910a2bb69eadd` | `b10cfba16181b139b40cce46273d6feb273b4ed01cd28294e96cb016247cba1c` |
| YOLO11x（COCO） | det_bench | 8.4.253 | 56,880,706 | 6.74 | 100 | `7bc158aa95c0ebfdd87f70f01653c1131b93e92522dbe15c228bcd742e773a24` | `d4dbea1b54a0a994fbc03d6cddb66021dea0f580098eea9cfb5c39372c742216` |
| YOLOv13x | det_bench_v13 | 8.3.63 | 63,892,073 | 10.03 | 100 | `df5f9af2e1ba506c4b164cd2278ae6e9eff23295265df3a137e1ce8cc4c1700d` | `3fef3c666e7a2f77331771595873d8f280b1c5af283502867a5bc3ec16f3150f` |
| YOLO12x | det_bench | 8.4.253 | 59,125,314 | 8.21 | 100 | `682ce8dadee004dbe964950f1bf3eda451671815a6ed62db80b398916b9b7c6f` | `c32dd3097e437b899993aefa728919b4e8f629664e38cce251e3edd3f2231156` |
| RT-DETR-x | det_bench | 8.4.253 | 67,315,782 | 12.05 | 100 | `81071ffee0986edff2dd2d790da364843b66717cdc61d9491edb50790fd3345b` | `e2c57036a913b6093d34f2f9a06ed5cffab7ab9167098add9a96841478fc16ea` |
| YOLO26x | det_bench | 8.4.253 | 58,822,428 | 6.48 | 100 | `9fdd44a31c504547ffb81d2c6d9e6dac3493c8eaa8b0398d3f43bae6c7003e92` | `de6500dac887f84a7f4b5c8e2d326c03c3b4077776f46c37e082ebef638e0727` |

`r2_t2` 的架構是專案自訂的 YOLO11x（深度 1.33、寬度 1.25，25 層），與官方 YOLO11x（深度 1.0、寬度 1.5，24 層）不同，參數量為其 2.56 倍。
訓練後權重只記 sha256，不複製到 `models/`（`r2_t2` 例外，已放在 `models/detection/yolo11x_refined_r2_t2.pt`）。

## 6. 未執行的項目

- YOLO26x、YOLOv13x：凍結的追蹤程式在 `track_eval`（Ultralytics 8.3.141）無法載入這兩種架構，沒有跑追蹤。
- YOLO26x：8.3.x 驗證程式無法載入，只有 8.4.253 的分數。YOLOv13x：8.4.253 無法載入，只有 8.3.x 的分數。

## 7. 正式驗收前補跑 seed 1（r2_t2）

同一份訓練清單，只更換訓練 seed；驗證程式 8.3.x，640。

| 模型 | tune mAP50-95 | tune mAP50 | refine_val mAP50-95 | refine_val mAP50 | fair_val mAP50-95 | fair_val mAP50 |
|---|---|---|---|---|---|---|
| r2_t2 seed 0 | 0.7953 | 0.9625 | 0.5854 | 0.7065 | 0.5390 | 0.6481 |
| r2_t2 seed 1 | 0.7967 | 0.9620 | 0.5842 | 0.7054 | 0.5405 | 0.6483 |

精煉驗證幀逐類 mAP50：

| 模型 | person | car | scooter | small_truck | bus | truck |
|---|---|---|---|---|---|---|
| 參考模型 | 0.4333 | 0.9441 | 0.9079 | 0.5314 | 0.4150 | 0.2675 |
| seed 0 | 0.4370 | 0.9694 | 0.9356 | 0.7699 | 0.7927 | 0.3344 |
| seed 1 | 0.4308 | 0.9687 | 0.9348 | 0.7747 | 0.7908 | 0.3324 |

seed 1 判定：未通過（未過條件：refine_val_classes），依規格不進行正式驗收。
