"""Markdown (Traditional Chinese) and JSON rendering of validation and migration results."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict
from datetime import date

from safetrajai.track_dataset.migration import LegacyScan, MigrationPlan
from safetrajai.track_dataset.validation_runner import ValidationResult


def validation_json(result: ValidationResult) -> str:
    payload = {
        "error_count": result.error_count,
        "findings": [asdict(finding) for finding in result.findings],
        "stats": result.stats,
        "duplicates": asdict(result.duplicates) if result.duplicates is not None else None,  # type: ignore[call-overload]
        "time_relations": result.time_relations,
        "split_leakage": result.split_leakage,
        "unassigned": result.unassigned,
        "pair_compare": result.pair_compare,
        "segment_overlap": result.segment_overlap,
        "inputs_read": result.inputs_read,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2) + "\n"


def render_validation_report(result: ValidationResult, target: str) -> str:
    counts = Counter(finding.severity for finding in result.findings)
    lines = [
        "# Validation Report",
        "",
        f"- 驗證對象：`{target}`（日期 {date.today().isoformat()}）",
        f"- 結果：error {counts.get('error', 0)}、warning {counts.get('warning', 0)}、info {counts.get('info', 0)}",
        f"- 讀取的小型文字檔與標頭數量：{result.inputs_read}",
        "- 未分配 split 的序列（只記錄、不自行分配）：" + (", ".join(result.unassigned) or "無"),
        "",
        "## 序列統計",
        "",
        "| 序列 | 影像 | GT 列數 | 軌跡數 | frame 範圍 | 影片 fps | 影片幀數 | 尺寸 | 類別（列數） |",
        "|---|---:|---:|---:|---|---:|---:|---|---|",
    ]
    for name, stat in result.stats.items():
        lines.append(
            f"| {name} | {stat['images']} | {stat['gt_rows']} | {stat['tracks']} | {stat['frame_min']}–{stat['frame_max']} "
            f"| {stat['video_fps']} | {stat['video_frames']} | {stat['size']} | {stat['classes']} |"
        )
    lines += ["", "## 發現", "", "| 嚴重度 | 檢查 | 序列 | 說明 |", "|---|---|---|---|"]
    order = {"error": 0, "warning": 1, "info": 2}
    for finding in sorted(result.findings, key=lambda f: (order[f.severity], f.check, f.sequence)):
        lines.append(f"| {finding.severity} | {finding.check} | {finding.sequence} | {finding.detail} |")
    duplicates = result.duplicates
    if duplicates is not None:
        lines += [
            "",
            "## 跨序列重複影像",
            "",
            f"- 列出影像：{duplicates.files_listed}；共用 inode 的跨序列配對：{len(duplicates.shared_inode_pairs)}",  # type: ignore[attr-defined]
            f"- 大小相同的跨序列候選配對：{duplicates.size_collision_pairs}，逐位元比對：{duplicates.compared_pairs}，內容相同：{len(duplicates.identical_pairs)}",  # type: ignore[attr-defined]
        ]
    if result.pair_compare:
        total = sum(row["pairs"] for row in result.pair_compare.values())  # type: ignore[misc]
        same = sum(row["identical"] for row in result.pair_compare.values())  # type: ignore[misc]
        lines += ["", "## img1 與 sources 影像逐位元比對", "", f"- 比對 {total} 對，內容相同 {same} 對。"]
        lines += [f"- {name}：{row['pairs']} 對，相同 {row['identical']}，不同 {row['different']}" for name, row in result.pair_compare.items()]
    if result.segment_overlap:
        lines += ["", "## 同時間戳記 _1／_2 片段重疊檢查", ""]
        for row in result.segment_overlap:
            statusText = {"overlap": "重疊", "no_overlap": "不重疊", "undetermined": "無法判定"}[str(row["status"])]
            lines.append(f"- {row['timestamp']}（{', '.join(row['sequences'])}）：**{statusText}**")  # type: ignore[arg-type]
            for name, loc in (row.get("located") or {}).items():  # type: ignore[union-attr]
                lines.append(f"  - {name}：raw 影片幀 {loc['raw_frame_start']}–{loc['raw_frame_end']}，平均誤差 {loc['mean_error']}，單調 {loc['monotonic']}")
    lines += ["", "## 時間關係（同鏡頭、起始時間差小於 210 秒）", ""]
    lines += [f"- {r['a']} ↔ {r['b']}：起始差 {r['start_gap_s']} 秒（同一段錄影：{r['same_recording']}）" for r in result.time_relations] or ["- 無"]
    lines += ["", f"## tune／holdout 洩漏檢查\n\n- 共同序列：{result.split_leakage.get('shared_sequences')}\n- 跨 split 的時間接近配對：{result.split_leakage.get('cross_split_time_relations')}"]
    return "\n".join(lines) + "\n"


def render_migration_report(plan: MigrationPlan, scan: LegacyScan, done: dict[str, int] | None) -> str:
    lines = [
        "# Migration Report",
        "",
        f"- 日期：{date.today().isoformat()}",
        f"- 來源：`{scan.root}`；目的：`{plan.destination}`",
        f"- 序列數：{plan.summary['sequences']}；操作：mkdir {plan.summary['mkdir']}、link {plan.summary['link']}、write {plan.summary['write']}",
        f"- 實際執行：{done if done is not None else '尚未執行（dry run）'}",
        "- 方式：影像、GT、影片、YOLO 標註皆為 hardlink（同一檔案系統，不複製位元組）；舊目錄保留，驗證後才隔離。",
        "- 未分配 split 的序列：" + (", ".join(scan.unassigned) or "無"),
        "",
        "| 新名稱 | 舊名稱 | split |",
        "|---|---|---|",
    ]
    splitOf = {name: split for split, names in scan.splits.items() for name in names}
    lines += [f"| {seq.name.new} | {seq.legacy_name} | {splitOf.get(seq.name.new, '未分配')} |" for seq in scan.sequences]
    return "\n".join(lines) + "\n"
