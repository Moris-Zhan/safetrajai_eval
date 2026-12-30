# 偵測資料集版面 v2：驗收與需求對照表

日期：2026-12-30。範圍：OpenSpec 變更 `detection-dataset-layout-v2`（任務 1 到 7）。測試版本：HEAD `a10a437` 加上尚未提交的變更。本檔是當天的驗收紀錄，之後不改寫。

## 結論

實作與驗證狀態：任務 22／25 完成，另有 7.1、7.2 在本檔完成後勾選；任務 5.4 為 BLOCKED（CVAT 連不上）。驗收（G5）：PARTIAL，原因是 5.4 未完成、使用者審核尚未進行、評估集凍結條款沒有檢查。交付（G6）：未封存，也沒有 commit。

驗收過程發現並修正一個缺陷：`build_stacked_version.py` 建立版本後留下空的 `staging/` 資料夾，違反「不建立空目錄」。已加 2 個測試並修正，真資料上的空資料夾已移除。

## 7.1 整合檢查

| 檢查 | 指令 | 結果 |
|---|---|---|
| 偵測與專案測試 | `pytest tests/detection tests/project` | 740 通過、8 略過、0 失敗 |
| 全部測試 | `pytest tests` | 1,838 通過、11 略過、0 失敗 |
| 腳本 `--help` | `document/` 與 `cvat/review/` 下 93 支 Python 腳本 | 91 通過；2 支沒有 argparse，見下方 |
| `git status` | 40 個已追蹤檔案有變更、15 個未追蹤（含本報告） | 見下方 |

與修改前相比：修改前 HEAD 有 2 個失敗（`test_video_probe.py`、`test_gt_overlay.py`），都在 HEAD 的乾淨副本上重現，原因是環境的 OpenCV 5.1.0。這次已分別修正，現在 0 失敗。全部測試的略過數在這次修正前後都是 11（其中 8 項在偵測與專案測試內）；修正前的基準略過數我沒有另外在 HEAD 乾淨副本上量測，所以只能說這次修正沒有改變略過數。

兩支 `--help` 沒通過的腳本都不是這次變更造成：

- `cvat/review/export_fair_val.py`：沒有 argparse，`--help` 會直接執行並連 CVAT（localhost:8080 拒絕連線）。任務 4.2 已記錄。
- `document/conflict/scripts/homography/validate_homography.py`：沒有 argparse，`--help` 會直接執行，60 秒內沒結束；此檔最後修改於 12-24，這次沒有動。

`git status` 內容：已追蹤的變更集中在 `cvat/review`、`document/detection`、`tests/detection`、`utils/modules/safetrajai`，另有 `tests/tracking`、`tests/tools`、`README.md`、`document/project`。不是這次變更的檔案有 `skills-lock.json`、`.playwright-mcp/` 與 `document/CCTV 視角盤點.html`。`openspec/` 依使用者指示維持未追蹤。

## 7.2 需求對照表（RTM）

狀態定義：PASS 已執行且符合；PARTIAL 部分驗證；NOT RUN 未執行；N/A 不適用。沒有 FAIL 與 BLOCKED 項目（BLOCKED 只有任務 5.4，不屬於規格需求）。

| 編號 | 需求與情境 | 實作 | 測試 | 真資料證據 | 狀態 |
|---|---|---|---|---|---|
| R1 | 依任務優先、版本集中分層：第一層只含五個名稱 | `detection_layout.py`、`migrate_detection_layout_v2.py` | `test_real_dataset_follows_the_task_first_layout`、`test_old_top_level_folders_are_gone_and_no_empty_scaffolding_is_made` | 第一層為 `benchmarks`、`datasets`、`sources`、`temp`；`sources/` 沒有 `raw` | PASS |
| R1 | 不建立空目錄 | `build_stacked_version.py` | `test_the_staging_folder_is_removed_again_when_it_ends_up_empty`、`test_a_staging_folder_that_already_held_other_work_is_kept` | 驗收時發現空 `staging/`，已修正並移除；現在不存在 | PASS（先 FAIL 後修正） |
| R2 | 版本可單獨使用 | `migrate_detection_layout_v2.py`、`build_stacked_version.py` | `test_real_dataset_follows_the_task_first_layout` | 5 個版本：`data.yaml` 的 `path:` 等於各自資料夾、train／val 為相對路徑、影像與標籤成對、沒有指向版本外的連結 | PASS |
| R2 | 搬動後路徑同步改寫 | `migrate_detection_layout_v2.py` | `test_yaml_path_points_to_the_new_location_and_nothing_else_changes` | 14 個 `data.yaml` 在遷移時改寫，現存 5 個版本的路徑核對一致 | PASS |
| R3 | 舊紀錄改名且內容不變 | `migrate_detection_layout_v2.py` | `test_export_record_is_renamed_to_manifest_with_identical_content` | 4 個版本遷移後沒有 `export_record.json`。注意：之後依使用者要求改版本名稱，`version` 與 `base` 的值已改，舊值保留在 `previous_name`、`legacy_base`，這是使用者明確要求，不屬於遷移步驟 | PASS（附註） |
| R3 | 新版本記錄來源 | `build_stacked_version.py` | `test_the_manifest_names_the_parent_the_pool_and_keeps_the_human_frames` | `v3.0.0` 記錄 `base`、教師權重、標註門檻 0.5、忽略門檻 0.25、`pseudo.source`、`pseudo.selection`、各類別框數（共 51,755）、建立時間。偏離：父版本鍵名用既有慣例 `base`，不是設計寫的 `parent`；挑幀版本以池名稱 `pl1` 與挑幀參數表示；教師權重是絕對路徑 | PASS（附註） |
| R4 | 評估集獨立存在 | `migrate_detection_layout_v2.py` | `test_real_dataset_follows_the_task_first_layout` | `benchmarks/fair_val`、`benchmarks/refine_val` 都有 `data.yaml` | PASS |
| R4 | 訓練影像不含評估鏡頭 | `build_stacked_version.py`（預設排除） | `test_detection_training_images_never_come_from_an_evaluation_camera`、`test_pool_frames_from_evaluation_cameras_are_left_out_and_listed` | 5 個版本的 `images/train` 都是 0 個評估鏡頭檔案 | PASS |
| R4 | 評估集建立後不得被訓練指令修改 | 無專屬機制 | 無 | 沒有檢查（沒有雜湊清單或唯讀保護） | NOT RUN |
| R5 | 保留名稱被拒 | `detection_layout.version_root`、`build_stacked_version.check_name` | `test_version_root_rejects_reserved_names`、`test_refine_export_rejects_a_reserved_name_before_any_other_check`、`test_reserved_and_unsafe_version_names_are_refused`（8 個參數） | 只驗證了 `refine_round.py export`、`build_stacked_version.py` 與 `version_root()`；其他匯出腳本沒有逐一驗證 | PARTIAL |
| R5 | 既有版本不被覆寫 | `build_stacked_version.check_name` | `test_an_existing_version_is_never_overwritten` | `--name v3.0.0` 在已存在時以錯誤中止 | PASS |
| R6 | 疊加版本張數 | `build_stacked_version.py` | `test_the_stack_has_the_base_train_frames_plus_the_kept_pool_frames_and_a_label_per_image`、`test_the_validation_set_is_identical_to_the_base_file_by_file` | train 5,013、val 816；val 與 `v2.1.0` 逐檔相同（0／1,632 不同）；base train 逐檔相同（0／3,528）；池檔案逐檔相同（0／6,498）；沒有連結。數字依使用者決定改為排除 C000025 的 90 張，規格原寫 5,103 | PASS（附註） |
| R6 | 人工幀重複次數仍可套用 | `refine_round.build_train_list` | 真資料執行 | 人工幀 ×3、自動比例 1.0 得 6,073 行，等於 530×3＋1,234＋3,249；`replaced_stems` 530 且與 `v2.1.0` 相同。規格原寫 6,163 | PASS（附註） |
| R6 | 來源檔案缺漏時中止 | `build_stacked_version.plan_stack` | `test_missing_files_abort_before_any_write_and_every_one_is_listed`、`test_a_base_train_frame_without_its_label_aborts` | 單元測試；真資料沒有缺漏，所以沒有實際觸發 | PASS |
| R7 | 遷移預設不改動 | `migrate_detection_layout_v2.py` | `test_dry_run_changes_nothing`、`test_the_dry_run_lists_renames_and_yaml_rewrites_without_touching_anything` | 先 dry run 再 `--apply`；檔案數 106,202→106,203（多出的是搬移紀錄） | PASS |
| R7 | 目標衝突時中止、重複執行不做事 | 同上 | `test_a_conflicting_target_aborts_before_any_move`、`test_a_second_run_finds_nothing_to_do`、`test_a_second_full_run_finds_no_rename_and_no_yaml_rewrite` | 單元測試 | PASS |
| R7 | 可依搬移紀錄還原 | 同上 | `test_revert_restores_the_tree_byte_for_byte`、`test_revert_refuses_when_an_original_location_is_occupied` | 只在測試用資料樹驗證；沒有在真資料上執行 `--revert` | PARTIAL |
| R8 | 預覽列出影響範圍、只取代舊路徑前綴 | `rewrite_run_paths.py` | `test_preview_writes_nothing`、`test_a_prefix_only_matches_at_a_path_boundary`、`test_the_line_count_never_changes` | 套用 222 個檔案、37,242 處；改寫後檔案與備份只差路徑前綴；`r2_t2` 清單 2,824 行、0 個檔案缺漏 | PASS |
| R8 | 可還原 | `rewrite_run_paths.py` | `test_revert_puts_every_file_back_byte_for_byte`、`test_revert_refuses_when_a_file_was_edited_after_the_rewrite` | 備份與紀錄的 sha256 逐檔核對一致；只在測試資料樹執行過還原，沒有在真資料上還原 | PARTIAL |
| R9 | 即時程式碼沒有舊路徑 | 全部相關腳本 | `test_live_code_has_no_legacy_layout_paths` | 掃描通過；`cvat/review` 的 4 支腳本因 CVAT 用戶端環境沒有 `safetrajai`，直接寫新版面的字面路徑，沒有透過版面模組（任務 4.2 已記錄），所以「只透過版面模組」只是部分達成 | PARTIAL |
| R9 | 預設版本存在 | 全部相關腳本 | `test_default_versions_named_by_scripts_exist_in_the_layout` | 重新掃描：`serve_fp_review.py`、`export_human_override.py`、`refine_round.py` 的預設為 `v1.0.0`，存在。`wise_ft.py` 的預設是權重檔、`acceptance_grid.py` 的是設定檔，不是資料集版本 | PASS |

## 額外驗證（不在原規格內，來自版本命名要求）

| 項目 | 證據 | 狀態 |
|---|---|---|
| 版本改名（4 個資料夾、4 個 manifest、4 個 `data.yaml`、6 個執行路徑） | `rename_detection_versions.py` 14 項測試；真資料套用；`data.yaml` 與 manifest 逐一核對 | PASS |
| 名稱改寫（109 個檔案、31,016 處） | 7 項新測試；備份 `runs/detection/path_rewrite_backup/20261230T035404Z`；sha256 零不符；反向對照後與備份相同 | PASS |
| 5 份版本 `README.md` | `test_version_readme.py` 13 項；張數與 manifest 核對一致 | PASS |
| `probe_video` 與 `test_gt_overlay` 修正 | 1838 通過 | PASS |

## 已知限制與未解決項目

- 任務 5.4（CVAT 備份監看）BLOCKED：CVAT 連不上，沒有新備份可核對。
- 27 個 `.log` 檔仍含舊名稱，依設計不改；123 個 `.pt` 權重內嵌舊資料路徑，不改，只影響 `resume`。
- `--revert`（版面遷移、路徑改寫、版本改名）只在測試資料樹驗證，沒有在真資料上執行。
- `test_gt_overlay` 的 OpenCV 5 快照是目前程式輸出，只能擋之後的退化。`pyproject.toml` 的 `opencv-python` 沒有鎖版本，換主版本時該測試會略過。
- `v3.0.0` 只是資料，尚未訓練；「其他模型追上基準模型」還沒有任何驗證。
- 本變更尚未經使用者審核，也沒有封存；封存時要把 `specs/detection-dataset-layout` 同步為主規格。
