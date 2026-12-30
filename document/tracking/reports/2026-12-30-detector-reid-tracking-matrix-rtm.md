# 偵測器 × Re-ID × 追蹤器矩陣：需求對照表（RTM，2026-12-30）

本附錄對照 OpenSpec 變更 `detector-reid-tracking-matrix` 的規格（`specs/tracking-model-comparison/spec.md`）與實際證據，附屬於 [2026-12-29 的比較報告](2026-12-29-detector-reid-tracking-matrix.md)（執行編號 `matrix_20261229`，程式版本 02252e6）。原報告不改動；本附錄只記錄驗收狀態。

狀態定義：PASS（已執行且符合）、PARTIAL（只驗證部分，缺口寫在備註）、NOT RUN（沒有在真實資料上執行）。

## 驗證環境與總結

| 項目 | 結果 |
|---|---|
| 矩陣相關測試 | 15 個檔案共 212 項通過（`pytest tests/tracking/test_det_cache.py … test_grid_search_core.py`，13.1 秒） |
| 全套測試 | `pytest tests` 1709 通過、11 略過、2 失敗；2 個失敗是變更前就存在的 `test_gt_overlay`、`test_video_probe`，沒有新增失敗（見 tasks.md 7.1） |
| 矩陣結果 | `results.jsonl` 共 32 筆紀錄、28 個組合，最新狀態 28 組全部 done；曾有 4 筆失敗紀錄（`yolov13x` 的 4 組），已重跑成功 |
| S2 | `s2_trials.jsonl` 6 筆嘗試，全部未接受 |
| 17 個情境 | PASS 11、PARTIAL 4、NOT RUN 2；另有 1 項需求層級的 PARTIAL（S2 只調 1 組，見 R7-A） |

## 對照表

| ID | 需求與情境 | 實作 | 證據 | 狀態 |
|---|---|---|---|---|
| R1-S1 | 快取產生：6 段序列各一份，幀數與影片相同，metadata 欄位齊全 | `safetrajai.detection.det_cache`、`export_det_cache.py` | 7 份快取各有 6 個 npz 與 manifest，版本與環境欄位一致（tasks.md 4.1）；`test_det_cache.py` 的 metadata 與匯出測試 | PASS |
| R1-S2 | 快取已存在時失敗且不改檔 | 同上 | `test_export_refuses_an_existing_cache_and_changes_nothing`、`test_export_refuses_when_a_stale_partial_directory_exists` | PASS |
| R2-S1 | 未設定偵測來源時行為與變更前相同，golden 比對通過 | `VideoSequenceTracker`、`grid_search/core.py` 依 `det_source` 選擇偵測器 | 全套測試沒有新增失敗；golden 比對依使用者決定只跑 bytetrack 情境（tasks.md 1.3），其餘 5 個 golden 情境沒有重跑 | PARTIAL |
| R2-S2 | 快取與設定不符時失敗並指出欄位 | `CachedDetector` | `test_det_cache.py`：imgsz／iou 不符、缺序列、幀數超出或與影片不符、尚未開始序列，各有一項 | PASS |
| R3-S1 | 關卡通過：記錄兩組分數與差距 | `safetrajai.matrix.parity`、`run_parity_gate.py` | `runs/tracking/model_matrix/parity.json`：`yolo11x_base`、Re-ID 關閉，live 83.8704、cache 83.8704、差距 0.0，6 類逐類差距皆 0.0，`passed: true`；`test_matrix_parity.py` 12 項 | PASS |
| R3-S2 | 關卡未通過：記錄差距，矩陣拒絕執行 | `check_parity` | `test_failed_parity_refuses_to_run_and_reports_the_gap`、`test_missing_parity_record_refuses_to_run`、`test_unreadable_parity_record_refuses_to_run` | PASS |
| R4 | 評估範圍：6 段序列，不分 tune／holdout | `splits/all.txt` | 每個組合 6 段；報告全文沒有出現 tune 或 holdout 字樣（grep 計數 0） | PASS |
| R5-S1 | 單一變因：任兩組只差偵測來源與逐類 Re-ID | `check_single_variable` | `test_all_28_generated_configs_pass_the_single_variable_check`、`test_extra_differences_fail_and_name_the_offending_path`；違反時產生器拋錯並指出欄位。備註：檢查結果沒有另存成檔案，規格寫的「記錄這一點」只有部分達成 | PARTIAL |
| R5-S2 | 某組失敗時記錄並繼續，報告標示失敗而非 0 分 | `run_matrix` | `results.jsonl` 有 4 筆 `yolov13x` 失敗紀錄與錯誤摘要，其他組繼續（tasks.md 4.2）；`test_a_failed_combo_is_recorded_and_the_others_still_run`、`test_failed_and_not_run_combos_are_marked_with_words` | PASS |
| R6 | S1：7 個偵測器 × ByteTrack，與實驗組並列 | 同一份矩陣定義與快取 | 28 組含 7 組 ByteTrack 全部 done；報告主表把 28 組放在同一張表依 HOTA 排序 | PASS |
| R7-S1 | S2 接受：記錄、另存新設定、不改既有 config | `decide_s2`、`write_accepted_config` | 真實資料上 6 次嘗試都未接受，沒有發生接受；單元測試涵蓋：+0.5 剛好接受、+0.49 不接受、逐類 −0.5 剛好接受、−0.6 不接受、IDSW 相等接受、接受後另存且不覆寫 | NOT RUN |
| R7-S2 | S2 達到上限：8 次都沒接受則停止並列出每次結果 | `MAX_ATTEMPTS = 8` | 只用了 6 次（6 個類別各 1 次），沒有到上限；`test_the_ninth_attempt_is_refused_and_leaves_no_record` 驗證第 9 次被拒 | NOT RUN |
| R7-S3 | 每次嘗試一列紀錄，含參數、分數、判定、未通過條件 | `record_trial` | `s2_trials.jsonl` 6 列，欄位含 `params`、`scores`、`accepted`、`failed_conditions`、`combined_gain`、`idsw_delta`；報告的 S2 表逐次列出 | PASS |
| R7-A | S2 對象：全部 28 組中合併 HOTA 前 2 名 | `run_s2_attempt.py` | 前 2 名是 `yolo11x_base__botsort_native` 與 `__botsort_dinov2`（HOTA 同為 83.8752）；只調了 dinov2，native 經使用者同意不執行（tasks.md 6.2），所以未達規格字面要求 | PARTIAL |
| R8 | 執行授權：未經核准不啟動；煙霧測試後回報實測與估計 | `--approved` 旗標 | `test_without_the_approved_flag_nothing_runs`（`run_matrix`、`run_parity_gate`、`run_s2_attempt` 各一項）；煙霧測試實測 70.7 秒，估計全矩陣約 32 分鐘（tasks.md 3.2）。備註：三次核准是對話中的明確同意，沒有另存成檔案 | PASS |
| R9-S1 | 報告內容：主表每列含 6 類逐類 HOTA、合併 HOTA、IDSW；附表；兩張圖；0–100 尺度；限制說明 | `safetrajai.matrix.report`、`build_matrix_report.py` | 報告含 28 組主表（HOTA、DetA、AssA、IDF1、IDSW）、兩張 SVG、限制三項（單一鏡頭、S2 為同資料上限、3 個 ultralytics 版本）、0–100 尺度。缺口：逐類 HOTA 只列前 5 名（`TOP_COMBOS_PER_CLASS_TABLE = 5`），其餘 23 組沒有逐類欄位；主表以「組合」一欄代替偵測模型、Re-ID 水準、tracker 三欄；AssA、DetA、IDF1 在主表而非附表 | PARTIAL |
| R9-S2 | 缺少結果時標示「失敗」或「未執行」，不用 0 或空白 | 報告建構 | `test_rows_are_sorted_by_hota_and_missing_values_stay_empty_instead_of_zero`、`test_failed_and_not_run_combos_are_marked_with_words`；這次 28 組齊全，真實報告沒有出現該情況 | PASS |
| R9-S3 | bus 註明只有 1 條軌跡、21 列可評估的 GT | 限制第 4 項 | 報告寫「bus 的 GT 框只有 21 個」，沒有寫「1 條軌跡」。我另用 `gt.txt` 計算（未排除 ROI 外的 GT）得 bus 共 104 列、2 條軌跡，與規格的「1 條」無法直接對照，沒有確認 | PARTIAL |

## 未解決的缺口

- R9-S1：逐類 HOTA 缺 23 組。每組的逐類分數都已存在 `results.jsonl` 的 `scores.per_class`，補齊只需要改報告產生器並另出一份新修訂的報告，不需要重跑任何追蹤。
- R9-S3：bus 的「1 條軌跡」要先用與評估相同的 ROI 規則重算，才能決定報告該寫幾條。
- R5-S1：若要符合「記錄」，需把 28 組的單一變因檢查結果寫成檔案。
- R7-A：要符合規格字面，需另外取得同意後跑 native 的 S2（單次完整評估約 228 秒，估計 6 次約 23 分鐘，未實測）。
- R2-S1：其餘 5 個 golden 情境沒有重跑。

## 範圍聲明

本附錄只記錄驗收狀態，沒有更動規格、報告或結果檔。上表的 PARTIAL 與 NOT RUN 不能算作通過；規格要求與實際做法的差異都是使用者在過程中決定的（golden 只跑 bytetrack、native 不調參），已在各列註明。
