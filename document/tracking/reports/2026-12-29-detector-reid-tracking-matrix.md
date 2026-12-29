# 偵測器 × Re-ID × 追蹤器矩陣報告（2026-12-29）

執行編號：`matrix_20261229`。共 28 組：完成 28、失敗 0、未執行 0。所有分數使用 0–100 尺度，評估範圍是 C000025 的全部 6 段序列，合併分數依 GT 框數對類別與序列加權（IDSW 為加總）。

## 一致性關卡

即時推論與偵測快取的合併 HOTA 差距必須不超過 0.01（0–100 尺度）。偵測器 `yolo11x_base`：即時 83.8704、快取 83.8704、差距 0.0000，結果：通過。

## 主表（依合併 HOTA 排序）

| 排名 | 組合 | HOTA | DetA | AssA | IDF1 | IDSW | 耗時（秒） |
|---|---|---|---|---|---|---|---|
| 1 | yolo11x_base__botsort_native | 83.88 | 81.87 | 87.11 | 97.83 | 11 | 228.2 |
| 2 | yolo11x_base__botsort_dinov2 | 83.88 | 81.87 | 87.11 | 97.83 | 11 | 70.7 |
| 3 | yolo11x_base__botsort_none | 83.87 | 81.87 | 87.11 | 97.83 | 11 | 27.6 |
| 4 | r2_t2__botsort_dinov2 | 82.56 | 80.89 | 85.34 | 96.45 | 14 | 70.3 |
| 5 | r2_t2__botsort_native | 82.53 | 80.89 | 85.28 | 96.39 | 16 | 235.7 |
| 6 | r2_t2__botsort_none | 82.52 | 80.85 | 85.33 | 96.46 | 15 | 25.4 |
| 7 | yolo11x_base__bytetrack | 79.03 | 76.77 | 82.79 | 94.38 | 23 | 26.2 |
| 8 | r2_t2__bytetrack | 77.93 | 76.13 | 81.11 | 93.57 | 33 | 26.3 |
| 9 | yolo11x_coco__botsort_native | 69.07 | 63.96 | 75.84 | 84.08 | 15 | 215.4 |
| 10 | yolo11x_coco__botsort_dinov2 | 69.07 | 63.96 | 75.84 | 84.08 | 15 | 65.1 |
| 11 | yolo11x_coco__botsort_none | 68.80 | 63.80 | 75.39 | 83.92 | 18 | 25.2 |
| 12 | yolov13x__botsort_dinov2 | 67.93 | 62.02 | 76.34 | 79.09 | 16 | 73.1 |
| 13 | yolov13x__botsort_native | 67.86 | 62.00 | 76.23 | 79.05 | 17 | 253.6 |
| 14 | yolov13x__botsort_none | 67.39 | 61.94 | 75.46 | 78.38 | 20 | 27.2 |
| 15 | yolo12x__botsort_none | 65.81 | 59.07 | 75.07 | 77.89 | 15 | 25.3 |
| 16 | yolo11x_coco__bytetrack | 65.65 | 60.06 | 73.03 | 81.54 | 22 | 25.8 |
| 17 | yolo12x__botsort_dinov2 | 65.51 | 58.36 | 75.26 | 77.56 | 13 | 67.6 |
| 18 | yolo12x__botsort_native | 65.48 | 58.34 | 75.21 | 77.54 | 14 | 225.6 |
| 19 | yolov13x__bytetrack | 65.17 | 59.09 | 74.16 | 76.68 | 16 | 25.3 |
| 20 | yolo26x__botsort_none | 64.71 | 58.28 | 73.12 | 79.62 | 21 | 25.1 |
| 21 | rtdetr_x__botsort_dinov2 | 64.51 | 58.33 | 73.20 | 75.59 | 27 | 82.1 |
| 22 | rtdetr_x__botsort_none | 64.27 | 58.46 | 72.35 | 75.42 | 31 | 25.6 |
| 23 | yolo26x__botsort_dinov2 | 64.23 | 57.45 | 73.10 | 78.91 | 17 | 68.4 |
| 24 | yolo26x__botsort_native | 64.18 | 57.46 | 72.98 | 78.72 | 18 | 228.2 |
| 25 | rtdetr_x__botsort_native | 64.02 | 58.26 | 72.23 | 74.88 | 41 | 273.0 |
| 26 | yolo12x__bytetrack | 62.69 | 55.62 | 72.72 | 75.54 | 25 | 25.6 |
| 27 | yolo26x__bytetrack | 62.50 | 55.38 | 72.01 | 77.98 | 15 | 25.8 |
| 28 | rtdetr_x__bytetrack | 61.35 | 55.14 | 70.38 | 72.54 | 43 | 26.2 |

## 前 5 名的逐類 HOTA

| 組合 | bus（GT 21） | car（GT 2084） | person（GT 234） | scooter（GT 1324） | small_truck（GT 146） | truck（GT 81） |
|---|---|---|---|---|---|---|
| yolo11x_base__botsort_native | 94.53 | 87.07 | 88.02 | 76.37 | 92.85 | 93.54 |
| yolo11x_base__botsort_dinov2 | 94.53 | 87.07 | 88.02 | 76.37 | 92.85 | 93.54 |
| yolo11x_base__botsort_none | 94.53 | 87.06 | 88.02 | 76.37 | 92.85 | 93.54 |
| r2_t2__botsort_dinov2 | 95.31 | 86.47 | 87.48 | 73.85 | 90.01 | 93.41 |
| r2_t2__botsort_native | 95.31 | 86.47 | 87.48 | 73.75 | 90.01 | 93.41 |

## 偵測模型與環境

| 偵測器 | ultralytics | 環境 | fair_val mAP50-95 |
|---|---|---|---|
| r2_t2 | 8.3.141 | track_eval | 53.90 |
| rtdetr_x | 8.3.141 | track_eval | 32.15 |
| yolo11x_base | 8.3.141 | track_eval | 50.86 |
| yolo11x_coco | 8.3.141 | track_eval | 43.20 |
| yolo12x | 8.3.141 | track_eval | 40.59 |
| yolo26x | 8.4.253 | det_bench | — |
| yolov13x | 8.3.63 | det_bench_v13 | 42.49 |

沒有 fair_val mAP50-95 的偵測器：yolo26x（找不到 8.3.x 驗證分數檔），不畫在散布圖上。

## 策略組 S2（重調參數）

S2 只對上表出現的組合執行（yolo11x_base__botsort_dinov2），其餘組合未執行。每次嘗試調一個類別，只搜尋門檻類參數；接受條件是合併 HOTA 至少 +0.5、每類 HOTA 下降不超過 0.5、IDSW 不增加，三項都以該組合調參前的結果為基準。

| 組合 | 嘗試 | 類別 | 網格最佳參數 | 合併 HOTA 增益 | IDSW 變動 | 結果 | 未通過的條件 |
|---|---|---|---|---|---|---|---|
| yolo11x_base__botsort_dinov2 | 1 | scooter | match_thresh=0.9, second_match_thresh=0.4, unconfirmed_match_thresh=0.7 | -1.2052 | +0 | 未接受 | combined_gain, class_drop:scooter |
| yolo11x_base__botsort_dinov2 | 2 | car | match_thresh=0.7, second_match_thresh=0.5, unconfirmed_match_thresh=0.85 | +0.0000 | +0 | 未接受 | combined_gain |
| yolo11x_base__botsort_dinov2 | 3 | person | match_thresh=0.8, second_match_thresh=0.2, unconfirmed_match_thresh=0.6 | +0.0000 | +0 | 未接受 | combined_gain |
| yolo11x_base__botsort_dinov2 | 4 | small_truck | match_thresh=0.7, second_match_thresh=0.45, unconfirmed_match_thresh=0.85 | -0.0060 | +0 | 未接受 | combined_gain |
| yolo11x_base__botsort_dinov2 | 5 | truck | match_thresh=0.6, second_match_thresh=0.45, unconfirmed_match_thresh=0.85 | +0.0000 | +0 | 未接受 | combined_gain |
| yolo11x_base__botsort_dinov2 | 6 | bus | match_thresh=0.6, second_match_thresh=0.45, unconfirmed_match_thresh=0.85 | +0.0000 | +0 | 未接受 | combined_gain |

## 圖

![HOTA 熱力圖](2026-12-29-detector-reid-tracking-matrix-heatmap.svg)

![mAP 與 HOTA 散布圖](2026-12-29-detector-reid-tracking-matrix-scatter.svg)

## 限制

- 只在單一鏡頭（C000025，6 段各約 72 幀）評估，結果不能外推到其他鏡頭或更長的序列。
- S2 的分數是同資料調參後的上限：調參與評估用同一批序列，沒有獨立的保留資料。
- 偵測模型分別在 3 個 ultralytics 版本下推論（8.3.141, 8.3.63, 8.4.253），版本差異可能影響偵測框與信心值，與模型本身的差異無法分開。
- bus 的 GT 框只有 21 個，逐類 HOTA 在 bus 的小幅差異不具統計意義。
- 差異很小的組合（例如同一偵測器的不同 Re-ID 水準）沒有重複實驗與信賴區間，不能宣稱有顯著差別。
