#!/usr/bin/env python3
"""
把 dataset/reid 從「依用途分類」遷移成「以資料集版本為核心」的版面（<version>/{bounding_box_train,bounding_box_test,
query,crops,metadata,splits}、dataset.yaml、README.md），不複製、不搬移任何影像。

預設是 dry-run（只讀、只列計畫）。各階段：
  （預設）          列出遷移計畫、每個 CSV 的歸屬證據、原地保留的項目；不寫任何東西
  --apply           複製 splits／歸屬已證實的 CSV（小型文字檔）、產生清單檔與 dataset.yaml／README.md；舊版面原封不動
  --verify          比對遷移前後：張數、身分數、鏡頭、split 分布、Train 與 Test 身分洩漏、抽樣檢查影像存在
  --cleanup         驗證通過後，把舊 splits/、根目錄 CSV、temp/ 以 mv 收進 _workspace/（不刪除）

只讀 manifest 與 CSV 等小型文字檔；--verify 另外對每個版本抽樣檢查裁切檔是否存在（只 stat、不讀內容）。

用法：
    python document/reid/scripts/migrate/migrate_to_versions.py
    python document/reid/scripts/migrate/migrate_to_versions.py --apply
    python document/reid/scripts/migrate/migrate_to_versions.py --verify --report dataset/reid/_workspace/verify_report.json
    python document/reid/scripts/migrate/migrate_to_versions.py --cleanup
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from safetrajai.evaluation.dataset_layout import load_dataset_registry
from safetrajai.reid.migration import apply_migration, cleanup_legacy, plan_migration, verify_migration
from safetrajai.reid.version_paths import REID_ROOT


def eval_cameras() -> set[str]:
    return {cam for entry in load_dataset_registry().values() if entry.get("role") == "eval" for cam in entry.get("cameras", [])}


def print_plan(plan: dict) -> None:
    print(f"[dry-run] 版本：{plan['versions']}")
    for op in plan["ops"]:
        if op["kind"] in {"copy", "move"}:
            print(f"  {op['kind']:8s} {op['src']} -> {op['dst']}   # {op['note']}")
    print(f"  另產生 {sum(op['kind'] == 'generate' for op in plan['ops'])} 個檔案（清單、dataset.yaml、README、provenance）")
    for name, owners in plan["owners"].items():
        print(f"  歸屬 {name}: {owners or '無（原地保留）'}")
    for version, names in plan["unowned_metadata_sources"].items():
        if names:
            print(f"  警告 {version} 宣稱使用但無法證實：{names}")
    for item in plan["kept"]:
        print(f"  保留 {item['path']}：{item['reason']}")
    print("dry-run：未寫入任何檔案（加 --apply 才會執行）")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default=str(REID_ROOT), help="Re-ID 資料集根目錄（預設 dataset/reid）")
    parser.add_argument("--seed", type=int, default=0, help="Query 抽樣種子（與 eval_reid.py 預設相同）")
    parser.add_argument("--sample", type=int, default=3000, help="--verify 每個版本抽樣檢查存在的裁切張數")
    parser.add_argument("--report", default=None, help="--verify 的 JSON 輸出路徑（選用）")
    phase = parser.add_mutually_exclusive_group()
    phase.add_argument("--apply", action="store_true")
    phase.add_argument("--verify", action="store_true")
    phase.add_argument("--cleanup", action="store_true")
    args = parser.parse_args()
    root = Path(args.root)

    if args.apply:
        result = apply_migration(root, args.seed)
        print(json.dumps(result["counts"], ensure_ascii=False, indent=2))
    elif args.verify:
        report = verify_migration(root, eval_cameras(), args.sample)
        text = json.dumps(report, ensure_ascii=False, indent=2)
        if args.report:
            Path(args.report).parent.mkdir(parents=True, exist_ok=True)
            Path(args.report).write_text(text, encoding="utf-8")
        print(json.dumps({v: {"ok": r["ok"], "checks": r["checks"]} for v, r in report["versions"].items()},
                         ensure_ascii=False, indent=2))
        raise SystemExit(0 if report["ok"] else 1)
    elif args.cleanup:
        for op in cleanup_legacy(root, eval_cameras(), args.sample):
            print(f"  moved {op['src']} -> {op['dst']}")
    else:
        print_plan(plan_migration(root))


if __name__ == "__main__":
    main()
