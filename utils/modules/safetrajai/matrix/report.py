"""Matrix report: one table, a heatmap and a scatter plot built from the recorded results only (all scores 0-100)."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

COLUMNS = ("botsort_none", "botsort_native", "botsort_dinov2", "bytetrack")
COLUMN_LABELS = {
    "botsort_none": "BoTSORT\nno Re-ID",
    "botsort_native": "BoTSORT\nnative Re-ID",
    "botsort_dinov2": "BoTSORT\nDINOv2 Re-ID",
    "bytetrack": "ByteTrack",
}
TOP_COMBOS_PER_CLASS_TABLE = 5
SVG_DPI = 100


def latest_results(results_path: Path) -> dict[str, dict]:
    latest: dict[str, dict] = {}
    if not results_path.is_file():
        return latest
    for line in results_path.read_text(encoding="utf-8").splitlines():
        try:
            item = json.loads(line)
        except ValueError:
            continue
        latest[item["combo_id"]] = item
    return latest


def split_combo_id(combo_id: str) -> tuple[str, str]:
    detector, column = combo_id.split("__", 1)
    return detector, column


def result_rows(combo_ids: Sequence[str], results: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    done: list[dict[str, Any]] = []
    others: list[dict[str, Any]] = []
    for combo_id in combo_ids:
        detector, column = split_combo_id(combo_id)
        base = {"combo_id": combo_id, "detector": detector, "column": column, "hota": None, "deta": None, "assa": None,
                "idf1": None, "idsw": None, "per_class": {}, "elapsed_s": None, "error": None}
        item = results.get(combo_id)
        if item is None:
            others.append({**base, "status": "not_run"})
        elif item["status"] != "done":
            others.append({**base, "status": "failed", "elapsed_s": item.get("elapsed_s"), "error": item.get("error")})
        else:
            overall = item["scores"]["overall"]
            done.append({**base, "status": "done", "hota": overall["HOTA"], "deta": overall["DetA"], "assa": overall["AssA"],
                         "idf1": overall["IDF1"], "idsw": overall["IDSW"], "per_class": item["scores"]["per_class"],
                         "elapsed_s": item.get("elapsed_s")})
    done.sort(key=lambda row: row["hota"], reverse=True)
    others.sort(key=lambda row: (row["status"] != "failed", row["combo_id"]))
    return done + others


def _number(value: float | None, digits: int = 2) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def _status_cell(row: Mapping[str, Any]) -> str:
    return "失敗" if row["status"] == "failed" else "未執行"


def _main_table(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    lines = ["| 排名 | 組合 | HOTA | DetA | AssA | IDF1 | IDSW | 耗時（秒） |", "|---|---|---|---|---|---|---|---|"]
    rank = 0
    for row in rows:
        if row["status"] == "done":
            rank += 1
            lines.append(f"| {rank} | {row['combo_id']} | {_number(row['hota'])} | {_number(row['deta'])} | {_number(row['assa'])} "
                         f"| {_number(row['idf1'])} | {row['idsw']} | {_number(row['elapsed_s'], 1)} |")
        else:
            note = f"{_status_cell(row)}：{row['error']}" if row["status"] == "failed" and row["error"] else _status_cell(row)
            lines.append(f"| — | {row['combo_id']} | {note} | — | — | — | — | {_number(row['elapsed_s'], 1)} |")
    return lines


def _per_class_table(rows: Sequence[Mapping[str, Any]]) -> tuple[list[str], dict[str, int]]:
    top = [row for row in rows if row["status"] == "done"][:TOP_COMBOS_PER_CLASS_TABLE]
    classes = sorted({name for row in top for name in row["per_class"]})
    gt_counts: dict[str, int] = {}
    for row in top:
        for name, values in row["per_class"].items():
            gt_counts.setdefault(name, values.get("GT_Dets"))
    header = "| 組合 | " + " | ".join(f"{name}（GT {gt_counts.get(name, '—')}）" for name in classes) + " |"
    lines = [header, "|---|" + "---|" * len(classes)]
    for row in top:
        cells = [_number(row["per_class"].get(name, {}).get("HOTA")) for name in classes]
        lines.append(f"| {row['combo_id']} | " + " | ".join(cells) + " |")
    return lines, gt_counts


def render_markdown(
    *,
    run_id: str,
    report_date: str,
    rows: Sequence[Mapping[str, Any]],
    parity: Mapping[str, Any] | None,
    s2_trials: Sequence[Mapping[str, Any]],
    detector_facts: Mapping[str, Mapping[str, Any]],
    map_scores: Mapping[str, float | None],
) -> str:
    done = [row for row in rows if row["status"] == "done"]
    failed = [row for row in rows if row["status"] == "failed"]
    not_run = [row for row in rows if row["status"] == "not_run"]
    per_class_lines, gt_counts = _per_class_table(rows)
    versions = sorted({str(facts.get("ultralytics")) for facts in detector_facts.values()})

    out = [
        f"# 偵測器 × Re-ID × 追蹤器矩陣報告（{report_date}）",
        "",
        f"執行編號：`{run_id}`。共 {len(rows)} 組：完成 {len(done)}、失敗 {len(failed)}、未執行 {len(not_run)}。"
        "所有分數使用 0–100 尺度，評估範圍是 C000025 的全部 6 段序列，合併分數依 GT 框數對類別與序列加權（IDSW 為加總）。",
        "",
        "## 一致性關卡",
        "",
    ]
    if parity is None:
        out.append("一致性關卡紀錄不存在（NOT RUN）。")
    else:
        combined = parity.get("combined", {})
        verdict = "通過" if parity.get("passed") else "未通過"
        out.append(f"即時推論與偵測快取的合併 HOTA 差距必須不超過 {parity.get('threshold')}（0–100 尺度）。偵測器 `{parity.get('detector')}`："
                   f"即時 {_number(combined.get('live'), 4)}、快取 {_number(combined.get('cache'), 4)}、差距 {_number(combined.get('gap'), 4)}，結果：{verdict}。")
    out += ["", "## 主表（依合併 HOTA 排序）", ""] + _main_table(rows)
    out += ["", f"## 前 {TOP_COMBOS_PER_CLASS_TABLE} 名的逐類 HOTA", ""] + per_class_lines
    out += ["", "## 偵測模型與環境", "", "| 偵測器 | ultralytics | 環境 | fair_val mAP50-95 |", "|---|---|---|---|"]
    for detector in sorted(detector_facts):
        facts = detector_facts[detector]
        map_value = map_scores.get(detector)
        out.append(f"| {detector} | {facts.get('ultralytics')} | {facts.get('environment')} | {_number(None if map_value is None else map_value * 100)} |")
    without_map = [detector for detector in sorted(detector_facts) if map_scores.get(detector) is None]
    if without_map:
        out += ["", f"沒有 fair_val mAP50-95 的偵測器：{', '.join(without_map)}（找不到 8.3.x 驗證分數檔），不畫在散布圖上。"]
    out += ["", "## 策略組 S2（重調參數）", ""]
    if not s2_trials:
        out.append("S2 尚未執行（NOT RUN）。")
    else:
        tuned = sorted({str(trial["combo_id"]) for trial in s2_trials})
        out += [
            f"S2 只對上表出現的組合執行（{', '.join(tuned)}），其餘組合未執行。每次嘗試調一個類別，只搜尋門檻類參數；"
            "接受條件是合併 HOTA 至少 +0.5、每類 HOTA 下降不超過 0.5、IDSW 不增加，三項都以該組合調參前的結果為基準。",
            "",
            "| 組合 | 嘗試 | 類別 | 網格最佳參數 | 合併 HOTA 增益 | IDSW 變動 | 結果 | 未通過的條件 |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for trial in s2_trials:
            verdict = "接受" if trial.get("accepted") else "未接受"
            params = trial.get("params")
            params_text = ", ".join(f"{name}={value}" for name, value in params.items()) if params else "—"
            gain = trial.get("combined_gain")
            idsw_delta = trial.get("idsw_delta")
            out.append(
                f"| {trial['combo_id']} | {trial.get('attempt')} | {trial.get('target_class')} | {params_text} "
                f"| {'—' if gain is None else f'{gain:+.4f}'} | {'—' if idsw_delta is None else f'{idsw_delta:+d}'} "
                f"| {verdict} | {', '.join(trial.get('failed_conditions', [])) or '—'} |")
    out += [
        "", "## 圖", "",
        f"![HOTA 熱力圖]({report_date}-detector-reid-tracking-matrix-heatmap.svg)",
        "",
        f"![mAP 與 HOTA 散布圖]({report_date}-detector-reid-tracking-matrix-scatter.svg)",
        "", "## 限制", "",
        "- 只在單一鏡頭（C000025，6 段各約 72 幀）評估，結果不能外推到其他鏡頭或更長的序列。",
        "- S2 的分數是同資料調參後的上限：調參與評估用同一批序列，沒有獨立的保留資料。",
        f"- 偵測模型分別在 {len(versions)} 個 ultralytics 版本下推論（{', '.join(versions)}），版本差異可能影響偵測框與信心值，與模型本身的差異無法分開。",
        f"- bus 的 GT 框只有 {gt_counts.get('bus', '—')} 個，逐類 HOTA 在 bus 的小幅差異不具統計意義。",
        "- 差異很小的組合（例如同一偵測器的不同 Re-ID 水準）沒有重複實驗與信賴區間，不能宣稱有顯著差別。",
        "",
    ]
    return "\n".join(out)


def _save_svg(figure: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, format="svg", dpi=SVG_DPI, bbox_inches="tight")
    plt.close(figure)


def render_heatmap_svg(rows: Sequence[Mapping[str, Any]], detectors: Sequence[str], path: Path) -> None:
    plt.rcParams["svg.fonttype"] = "none"
    by_cell = {(row["detector"], row["column"]): row for row in rows}
    grid = np.full((len(detectors), len(COLUMNS)), np.nan)
    for i, detector in enumerate(detectors):
        for j, column in enumerate(COLUMNS):
            row = by_cell.get((detector, column))
            if row is not None and row["status"] == "done":
                grid[i, j] = row["hota"]

    figure, axis = plt.subplots(figsize=(8, 0.7 * len(detectors) + 2.2))
    image = axis.imshow(np.ma.masked_invalid(grid), cmap="viridis", aspect="auto")
    axis.set_xticks(range(len(COLUMNS)), [COLUMN_LABELS[c] for c in COLUMNS])
    axis.set_yticks(range(len(detectors)), list(detectors))
    for i, detector in enumerate(detectors):
        for j, column in enumerate(COLUMNS):
            row = by_cell.get((detector, column))
            if row is None or row["status"] != "done":
                label = "failed" if row is not None and row["status"] == "failed" else "not run"
                axis.text(j, i, label, ha="center", va="center", color="#444444", fontsize=9)
            else:
                axis.text(j, i, f"{row['hota']:.2f}", ha="center", va="center", color="white" if row["hota"] < np.nanmean(grid) else "black", fontsize=9)
    axis.set_title("Combined HOTA per detector and tracker (0–100, n = 6 sequences)")
    figure.colorbar(image, ax=axis, label="HOTA (0–100, higher is better)")
    _save_svg(figure, path)


def render_scatter_svg(points: Sequence[tuple[str, float | None, float]], path: Path) -> list[str]:
    plt.rcParams["svg.fonttype"] = "none"
    omitted = [name for name, map_value, _ in points if map_value is None]
    plotted = [(name, map_value, hota) for name, map_value, hota in points if map_value is not None]
    figure, axis = plt.subplots(figsize=(7, 5))
    for name, map_value, hota in plotted:
        axis.scatter(map_value, hota, s=60, color="#1f77b4")
        axis.annotate(name, (map_value, hota), textcoords="offset points", xytext=(6, 4), fontsize=9)
    axis.set_xlabel("Detection fair_val mAP50-95 (0–100, higher is better)")
    axis.set_ylabel("Best combined HOTA of the detector (0–100, higher is better)")
    axis.set_title("Detection accuracy versus tracking accuracy (n = 6 sequences)")
    axis.grid(alpha=0.3)
    _save_svg(figure, path)
    return omitted
