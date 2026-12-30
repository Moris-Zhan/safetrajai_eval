"""Build the detection evaluation report (markdown and html) from the JSON outputs of the refinement and benchmark steps.

Only JSON files are read; nothing is evaluated here and no image is embedded.

Usage (conda env track_eval):
    python document/detection/scripts/train/build_eval_report.py
        [--root runs/detection/finetune] [--out-md models/detection/<report>.md] [--out-html <index.html>]
"""
import argparse
import html
import json
from datetime import date
from pathlib import Path
from typing import Mapping, Optional, Sequence

from safetrajai.paths import PROJECT_ROOT

FINETUNE_ROOT = PROJECT_ROOT / "runs" / "detection" / "finetune"
DEFAULT_MARKDOWN = PROJECT_ROOT / "models" / "detection" / "評測報告_標籤精煉與多架構比較.md"
DEFAULT_HTML = FINETUNE_ROOT / "refine" / "report" / "index.html"

SETS = ("tune", "refine_val", "fair_val")
IMAGE_SIZE = "640"
UNAVAILABLE = "—"
CROSSCHECK = "bench/crosscheck"

DISPLAY_NAMES = {
    "yolo11x_base": "yolo11x_base（參考）",
    "r2_t2": "r2_t2（微調）",
    "yolo11x_coco": "YOLO11x（COCO）",
    "yolov13x": "YOLOv13x",
    "yolo12x": "YOLO12x",
    "rtdetr_x": "RT-DETR-x",
    "yolo26x": "YOLO26x",
    "seed 0": "r2_t2 seed 0",
    "seed 1": "r2_t2 seed 1",
}
BENCH_MODELS = ("yolo11x_coco", "yolov13x", "yolo12x", "rtdetr_x", "yolo26x")

# Validator 8.3.x: track_eval (ultralytics 8.3.141); yolov13x was evaluated in det_bench_v13 (8.3.63).
SCORE_FILES_83 = {
    "yolo11x_base": f"{CROSSCHECK}/yolo11x_base_in_track_eval.json",
    "r2_t2": "refine/r2_t2/eval.json",
    "yolo11x_coco": f"{CROSSCHECK}/yolo11x_coco_in_track_eval.json",
    "yolov13x": "bench/yolov13x/eval.json",
    "yolo12x": f"{CROSSCHECK}/yolo12x_in_track_eval.json",
    "rtdetr_x": f"{CROSSCHECK}/rtdetr_x_in_track_eval.json",
    "yolo26x": f"{CROSSCHECK}/yolo26x_in_track_eval.json",
}
# Validator 8.4.253: det_bench.
SCORE_FILES_84 = {
    "r2_t2": f"{CROSSCHECK}/r2_t2_in_det_bench.json",
    "yolo11x_coco": "bench/yolo11x_coco/eval.json",
    "yolov13x": "bench/yolov13x/eval_in_det_bench.json",
    "yolo12x": "bench/yolo12x/eval.json",
    "rtdetr_x": "bench/rtdetr_x/eval.json",
    "yolo26x": "bench/yolo26x/eval.json",
}
TRACK_FILES = (
    ("yolo11x_base（參考）", "refine/track/reference/track_eval.json"),
    ("r2_t2（微調）", "refine/track/r2_t2/track_eval.json"),
    ("YOLO11x（COCO）", "refine/track/bench_yolo11x_coco/track_eval.json"),
)
SCENARIOS = (("bytetrack", "ByteTrack"), ("botsort_noreid", "BoTSORT 無 Re-ID"), ("botsort_reid", "BoTSORT 有 Re-ID"))
R2_T2_MEASURE_FILE = f"{CROSSCHECK}/r2_t2_measure_det_bench.json"
R2_T2_HASH_FILE = f"{CROSSCHECK}/r2_t2_weights_sha256.json"
SEARCH_DESCRIPTION = ("Evaluation report in Traditional Chinese comparing a fine-tuned object detector with five other detector "
                      "architectures. It is made of plain tables: mAP scores on three evaluation sets, tracking HOTA and ID switches, "
                      "parameter counts, latency and weight hashes. A model benchmark report with no charts or images.")


def _read_json(path: Path) -> Optional[dict]:
    if not path.exists():
        return None
    text = path.read_text(encoding="utf-8")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        payload_lines = [line for line in text.splitlines() if line.startswith("{")]
        if not payload_lines:
            raise
        return json.loads(payload_lines[-1])


def load_eval_scores(path: Path) -> Optional[dict]:
    payload = _read_json(path)
    if not payload:
        return None
    entry = next(iter(payload.values()))
    sets = entry["sizes"][IMAGE_SIZE]
    return {name: {"map50_95": sets[name]["all"]["map50_95"], "map50": sets[name]["all"]["map50"]} for name in SETS}


def load_track_overall(path: Path) -> Optional[dict]:
    payload = _read_json(path)
    if not payload:
        return None
    return {scenario: _unit_scale(payload["tune"][scenario]["overall"]) for scenario, _ in SCENARIOS if scenario in payload["tune"]}


def _unit_scale(overall: Mapping) -> dict:
    # Some older track_eval.json files store the HOTA family as percentages.
    return {key: (value / 100 if key in ("HOTA", "DetA", "AssA") and value > 1 else value) for key, value in overall.items()}


def _bench_facts(root: Path, name: str) -> Optional[dict]:
    record = _read_json(root / "bench" / name / "bench_record.json")
    if not record:
        return None
    return {"environment": record["environment"], "ultralytics": record["packages"]["ultralytics"],
            "parameters": record["parameters"], "latency_ms": record["latency_ms"]["total"],
            "start_source": record["weights"]["source"], "start_sha256": record["weights"]["sha256"],
            "trained_sha256": record["weights"]["trained_sha256"], "epochs": record["epochs"]}


def _refined_facts(root: Path) -> Optional[dict]:
    measure, hashes = _read_json(root / R2_T2_MEASURE_FILE), _read_json(root / R2_T2_HASH_FILE)
    if not measure or not hashes:
        return None
    speeds = measure["speeds"]
    mean_total = sum(sum(entry.values()) for entry in speeds) / len(speeds)
    return {"environment": "det_bench", "ultralytics": measure["packages"]["ultralytics"],
            "parameters": measure["parameters"], "latency_ms": mean_total, "start_source": "models/detection/yolo11x_base.pt",
            "start_sha256": hashes["base"], "trained_sha256": hashes["refined"], "epochs": 50}


def load_seed1(root: Path) -> Optional[dict]:
    """Both seeds of the accepted model on the three sets, the refine_val per-class mAP50 against the reference
    detector, and the verdict recorded for the seed 1 run; None when seed 1 was never run."""
    seed1, seed0 = _read_json(root / "refine" / "r2_t2_s1" / "eval.json"), _read_json(root / "refine" / "r2_t2" / "eval.json")
    state = _read_json(root / "refine" / "state.json")
    if not seed1 or not seed0 or not state:
        return None
    trials = (root / "refine" / "r2" / "trials.jsonl").read_text(encoding="utf-8").splitlines()
    verdict = next((json.loads(line) for line in reversed(trials) if line.strip() and json.loads(line).get("trial") == "r2_t2_s1"), None)

    def per_class(payload: Mapping) -> dict:
        return next(iter(payload.values()))["sizes"][IMAGE_SIZE]["refine_val"]["all"]["per_class_ap50"]
    return {"scores": {"seed 0": load_eval_scores(root / "refine" / "r2_t2" / "eval.json"),
                       "seed 1": load_eval_scores(root / "refine" / "r2_t2_s1" / "eval.json")},
            "per_class": {"參考模型": state["reference"]["scores"]["refine_val"]["per_class_map50"],
                          "seed 0": per_class(seed0), "seed 1": per_class(seed1)},
            "verdict": verdict}


def render_seed1(data: Mapping) -> list[str]:
    classes = list(data["per_class"]["seed 0"])
    lines = ["", "## 7. 正式驗收前補跑 seed 1（r2_t2）", "", "同一份訓練清單，只更換訓練 seed；驗證程式 8.3.x，640。", ""]
    lines += _score_table(data["scores"], ("seed 0", "seed 1"))
    lines += ["", "精煉驗證幀逐類 mAP50：", ""]
    lines += _table(["模型"] + classes, [[name] + [f"{values[cls]:.4f}" for cls in classes] for name, values in data["per_class"].items()])
    verdict = data["verdict"]
    if verdict:
        lines += ["", f"seed 1 判定：{'通過' if verdict['accepted'] else '未通過'}"
                      + ("" if verdict["accepted"] else f"（未過條件：{', '.join(verdict['failed'])}），依規格不進行正式驗收。")]
    return lines


def _latest_trial_records(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return {record["trial"]: record for record in records}


def load_round_trials(root: Path, round_number: int) -> list[dict]:
    """Every strategy trial of one refinement round (the last record per trial, seed 1 reruns left out) with its
    refine_val mAP50 and person mAP50; empty when the round was never run."""
    rows = []
    for name, record in _latest_trial_records(root / "refine" / f"r{round_number}" / "trials.jsonl").items():
        if name.endswith("_s1"):
            continue
        payload = _read_json(root / "refine" / name / "eval.json")
        decided_size = str(record.get("decided_at_imgsz", IMAGE_SIZE))
        refine_val = next(iter(payload.values()))["sizes"][decided_size]["refine_val"]["all"] if payload else None
        rows.append({"trial": name, "config": record["config"], "checks": record["checks"], "failed": record["failed"],
                     "accepted": record["accepted"],
                     "refine_val_map50": refine_val["map50"] if refine_val else None,
                     "person_map50": refine_val["per_class_ap50"]["person"] if refine_val else None})
    return rows


def render_round_trials(round_number: int, trials: Sequence[Mapping]) -> list[str]:
    if not trials:
        return []
    rows = []
    for trial in trials:
        config, checks = trial["config"], trial["checks"]
        previous = checks.get("previous_round")
        verdict = "接受" if trial["accepted"] else f"未通過（{', '.join(trial['failed'])}）"
        rows.append([trial["trial"], f"{config['lr0']:g}", str(config["epochs"]), str(config["imgsz"]), str(config["human_repeat"]),
                     f"{config['auto_ratio']:g}",
                     UNAVAILABLE if trial["refine_val_map50"] is None else f"{trial['refine_val_map50']:.4f}",
                     UNAVAILABLE if trial["person_map50"] is None else f"{trial['person_map50']:.4f}",
                     f"{previous['value']:+.4f}" if previous else UNAVAILABLE, verdict])
    return ["", f"## 8. 第 {round_number} 輪策略嘗試", "", "驗證程式 8.3.x；refine_val 以 mAP50 判定，分數取自該嘗試判定時的輸入解析度（imgsz 欄）。", ""] + _table(
        ["嘗試", "lr0", "epochs", "imgsz", "人工幀重複", "自動標籤比例", "refine_val mAP50", "person mAP50", "對上一輪被接受模型的差距", "結果"], rows)


HOLDOUT_LIMIT = 3


def load_acceptance(root: Path) -> Optional[dict]:
    """The last formal acceptance on the holdout sequences, with the seed 1 verdict and the three-set scores of both
    seeds of the accepted model; None when no holdout record exists."""
    path = root / "refine" / "holdout.jsonl"
    if not path.exists():
        return None
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not lines:
        return None
    record = json.loads(lines[-1])
    model = record["model"]
    seed1_verdict = next((trial[f"{model}_s1"] for trial in
                          (_latest_trial_records(p) for p in sorted((root / "refine").glob("r*/trials.jsonl")))
                          if f"{model}_s1" in trial), None)
    seed0_scores = load_eval_scores(root / "refine" / model / "eval.json")
    seed1_scores = load_eval_scores(root / "refine" / f"{model}_s1" / "eval.json")
    return {"record": record, "seed1_verdict": seed1_verdict, "scores": {"seed 0": seed0_scores, "seed 1": seed1_scores},
            "seed1_identical": seed0_scores is not None and seed0_scores == seed1_scores}


def render_acceptance(data: Mapping) -> list[str]:
    record, model = data["record"], data["record"]["model"]
    lines = ["", f"## 9. 正式驗收（{model}）", "",
             f"{model} 是第 1 輪被接受的模型。以下為 seed 1 補跑與 C000025 保留序列（holdout）上的追蹤結果。", ""]
    lines += _table(["模型"] + [f"{data_set} {metric}" for data_set in SETS for metric in ("mAP50-95", "mAP50")],
                    [[f"{model} {seed}"] + _score_cells(data["scores"][seed]) for seed in ("seed 0", "seed 1")])
    verdict = data["seed1_verdict"]
    if verdict:
        lines += ["", f"seed 1 判定：{'通過' if verdict['accepted'] else '未通過'}"]
    if data["seed1_identical"]:
        lines += ["", "兩個 seed 的三個評估集分數完全相同。"]
    rows = []
    for scenario, label in SCENARIOS:
        entry = record["scenarios"].get(scenario) or {}
        candidate, reference = entry.get(model), entry.get("reference")
        candidate_hota = _unit_scale(candidate)["HOTA"] if candidate else None
        reference_hota = _unit_scale(reference)["HOTA"] if reference else None
        gap = candidate_hota - reference_hota if candidate_hota is not None and reference_hota is not None else None
        rows.append([label, UNAVAILABLE if candidate_hota is None else f"{candidate_hota:.4f}",
                     UNAVAILABLE if reference_hota is None else f"{reference_hota:.4f}",
                     UNAVAILABLE if gap is None else f"{gap:+.4f}"])
    lines += ["", "holdout 追蹤整體 HOTA（只有 ByteTrack 用於判定）：", ""]
    lines += _table(["情境", f"{model} HOTA", "參考模型 HOTA", "差距"], rows)
    lines += ["", f"ByteTrack 整體 HOTA 差距 {record['gap']:+.4f}（門檻 {record['threshold']:+.4f}）："
                  f"{'通過' if record['passed'] else '未通過'}；holdout 用量 {record['attempt']}／{HOLDOUT_LIMIT}。"]
    if record.get("note"):
        lines += ["", f"此筆紀錄於重開機中斷 `accept` 後手動寫入；{UNAVAILABLE} 表示該情境沒有跑完。"]
    return lines


def collect_report_data(root: Path) -> dict:
    facts = {"r2_t2": _refined_facts(root)}
    facts.update({name: _bench_facts(root, name) for name in BENCH_MODELS})
    return {
        "scores_83": {name: load_eval_scores(root / relative) for name, relative in SCORE_FILES_83.items()},
        "scores_84": {name: load_eval_scores(root / relative) for name, relative in SCORE_FILES_84.items()},
        "tracking": {label: load_track_overall(root / relative) for label, relative in TRACK_FILES},
        "facts": facts,
        "seed1": load_seed1(root),
        "round3": load_round_trials(root, 3),
        "acceptance": load_acceptance(root),
    }


def _score_cells(scores: Optional[Mapping]) -> list[str]:
    if scores is None:
        return [UNAVAILABLE] * (2 * len(SETS))
    return [f"{scores[name][metric]:.4f}" for name in SETS for metric in ("map50_95", "map50")]


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return lines


def _score_table(scores: Mapping[str, Optional[Mapping]], names: Sequence[str]) -> list[str]:
    header = ["模型"] + [f"{data_set} {metric}" for data_set in SETS for metric in ("mAP50-95", "mAP50")]
    return _table(header, [[DISPLAY_NAMES[name]] + _score_cells(scores.get(name)) for name in names])


def _tracking_rows(tracking: Mapping[str, Optional[Mapping]]) -> list[list[str]]:
    rows = []
    for label, overall in tracking.items():
        cells = [label]
        for scenario, _ in SCENARIOS:
            entry = (overall or {}).get(scenario)
            cells += [f"{entry['HOTA']:.4f}", str(entry["IDSW"])] if entry else [UNAVAILABLE, UNAVAILABLE]
        rows.append(cells)
    return rows


def _fact_rows(facts: Mapping[str, Optional[Mapping]]) -> list[list[str]]:
    rows = []
    for name in ("r2_t2",) + BENCH_MODELS:
        entry = facts.get(name)
        if not entry:
            rows.append([DISPLAY_NAMES[name]] + [UNAVAILABLE] * 7)
            continue
        rows.append([DISPLAY_NAMES[name], entry["environment"], entry["ultralytics"], f"{entry['parameters']:,}",
                     f"{entry['latency_ms']:.2f}", str(entry["epochs"]), f"`{entry['start_sha256']}`", f"`{entry['trained_sha256']}`"])
    return rows


def render_markdown(data: Mapping, generated_on: Optional[str] = None) -> str:
    today = generated_on or date.today().isoformat()
    scores_83, scores_84 = data["scores_83"], data["scores_84"]
    refinement_tracking = {label: value for label, value in data["tracking"].items() if "COCO" not in label}
    lines = ["# 評測報告：標籤精煉與多架構比較", "",
             f"產生日期：{today}（由 `document/detection/scripts/train/build_eval_report.py` 讀取各步驟 JSON 產生）", "",
             "## 1. 基本設定", "",
             "- 訓練資料：匯出版本 `v2.1.0`，訓練清單 `refine/lists/r2_t2.txt`（2,824 張）；驗證集為 `v2.1.0` 的 `images/val`。",
             "- 評估集：`tune`（C000025）、`refine_val`（397 張）、`fair_val`（100 張，C000012 與 C000056，獨立標註）；三個評估鏡頭都不在訓練資料內。",
             "- 指標：mAP50-95 與 mAP50，輸入解析度 640。`tune` 與 `refine_val` 的標準答案是參考模型自己的預測框，只作輔助；`fair_val` 是獨立標註，作為主要比較依據。",
             "- 微調模型 `r2_t2`：起點為 `yolo11x_base`，50 epochs，AdamW、lr0 1e-5，凍結前 10 層並凍結 BatchNorm，人工幀重複 3 次，自動標籤比例 1.0，seed 0。",
             "- 多架構模型：官方 COCO 權重起點，100 epochs，不凍結，imgsz 640，seed 0，batch 16（YOLOv13x 為 8）。",
             "- 驗證程式：**8.3.x**（`track_eval`，Ultralytics 8.3.141；YOLOv13x 在 `det_bench_v13`，8.3.63，兩者對同一權重結果相同）與 **8.4.253**（`det_bench`）。",
             "", "## 2. 精煉結果（參考模型與 r2_t2）", "", "驗證程式 8.3.x：", ""]
    lines += _score_table(scores_83, ("yolo11x_base", "r2_t2"))
    lines += ["", "調參序列（C000025）追蹤驗證，整體 HOTA / IDSW：", ""]
    tracking_rows = _tracking_rows(refinement_tracking)
    lines += _table(["模型"] + [label for _, label in SCENARIOS],
                    [[row[0]] + [f"{row[1 + 2 * index]} / {row[2 + 2 * index]}" for index in range(len(SCENARIOS))]
                     for row in tracking_rows])
    lines += ["", "## 3. 多架構比較", "", "### 3.1 驗證程式 8.3.x", ""]
    lines += _score_table(scores_83, ("r2_t2",) + BENCH_MODELS)
    lines += ["", f"「{UNAVAILABLE}」表示該驗證程式沒有可採用的分數（YOLOv13x 無法在 8.4.253 載入；YOLO26x 在 8.3.141 可載入但輸出解碼不同，分數不採用）。",
              "", "### 3.2 驗證程式 8.4.253", ""]
    lines += _score_table(scores_84, ("r2_t2",) + BENCH_MODELS)
    lines += ["", "同一份權重在兩種驗證程式版本下分數不同，兩個表之間不可直接比較；排名以同一個表內為準。",
              "", "## 4. 追蹤比較（調參序列 C000025）", ""]
    lines += _table(["偵測模型"] + [f"{label} {metric}" for _, label in SCENARIOS for metric in ("HOTA", "IDSW")],
                    _tracking_rows(data["tracking"]))
    lines += ["", "## 5. 模型基本資料", ""]
    lines += _table(["模型", "環境", "Ultralytics", "參數量", "延遲 ms（含前後處理）", "訓練 epochs", "起點權重 sha256", "訓練後權重 sha256"],
                    _fact_rows(data["facts"]))
    lines += ["", "`r2_t2` 的架構是專案自訂的 YOLO11x（深度 1.33、寬度 1.25，25 層），與官方 YOLO11x（深度 1.0、寬度 1.5，24 層）不同，參數量為其 2.56 倍。",
              "訓練後權重只記 sha256，不複製到 `models/`（`r2_t2` 例外，已放在 `models/detection/yolo11x_refined_r2_t2.pt`）。",
              "", "## 6. 未執行的項目", "",
              "- YOLO26x、YOLOv13x：凍結的追蹤程式在 `track_eval`（Ultralytics 8.3.141）無法載入這兩種架構，沒有跑追蹤。",
              "- YOLO26x：8.3.141 可載入並推論，但輸出解碼與 8.4.253 不同（同一張 fair_val 影像為 9 個框對 18 個框），8.3.x 分數不採用，只有 8.4.253 的分數。"
              "YOLOv13x：8.4.253 無法載入，只有 8.3.x 的分數。"]
    if data.get("seed1"):
        lines += render_seed1(data["seed1"])
    lines += render_round_trials(3, data.get("round3") or [])
    if data.get("acceptance"):
        lines += render_acceptance(data["acceptance"])
    return "\n".join(lines) + "\n"


def _inline(text: str) -> str:
    parts = html.escape(text).split("`")
    return "".join(f"<code>{part}</code>" if index % 2 else part for index, part in enumerate(parts))


def render_html(markdown: str) -> str:
    body: list[str] = []
    table: list[str] = []

    def flush_table() -> None:
        if not table:
            return
        cells_by_line = [[cell.strip() for cell in line.strip().strip("|").split("|")] for line in table]
        header, *rows = [cells for cells in cells_by_line if not all(set(cell) <= set("-") for cell in cells)]
        head = "".join(f"<th>{_inline(cell)}</th>" for cell in header)
        rows_html = "".join("<tr>" + "".join(f"<td>{_inline(cell)}</td>" for cell in row) + "</tr>" for row in rows)
        body.append(f"<table><thead><tr>{head}</tr></thead><tbody>{rows_html}</tbody></table>")
        table.clear()

    for line in markdown.splitlines():
        if line.startswith("|"):
            table.append(line)
            continue
        flush_table()
        if line.startswith("### "):
            body.append(f"<h3>{_inline(line[4:])}</h3>")
        elif line.startswith("## "):
            body.append(f"<h2>{_inline(line[3:])}</h2>")
        elif line.startswith("# "):
            body.append(f"<h1>{_inline(line[2:])}</h1>")
        elif line.startswith("- "):
            body.append(f"<p>• {_inline(line[2:])}</p>")
        elif line.strip():
            body.append(f"<p>{_inline(line)}</p>")
    flush_table()
    style = ("body{font-family:sans-serif;max-width:1100px;margin:2em auto;padding:0 1em}"
             "table{border-collapse:collapse;margin:1em 0;font-size:0.9em}"
             "th,td{border:1px solid #bbb;padding:4px 8px;text-align:right}th:first-child,td:first-child{text-align:left}"
             "code{font-size:0.8em;word-break:break-all}")
    return ("<!DOCTYPE html><html lang=\"zh-Hant\"><head><meta charset=\"utf-8\"><title>評測報告：標籤精煉與多架構比較</title>"
            f"<meta name=\"claude:search\" content=\"{SEARCH_DESCRIPTION}\">"
            f"<style>{style}</style></head><body>{''.join(body)}</body></html>")


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=FINETUNE_ROOT)
    parser.add_argument("--out-md", type=Path, default=DEFAULT_MARKDOWN)
    parser.add_argument("--out-html", type=Path, default=DEFAULT_HTML)
    args = parser.parse_args(argv)
    markdown = render_markdown(collect_report_data(args.root))
    for path, content in ((args.out_md, markdown), (args.out_html, render_html(markdown))):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
