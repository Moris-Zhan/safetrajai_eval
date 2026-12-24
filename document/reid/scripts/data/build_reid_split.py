#!/usr/bin/env python3
"""
由裁切索引產生 Re-ID 資料集版本（manifest），不複製任何影像（spec: reid-dataset）。

輸入：
  - <crop-root>/_index/*.csv       裁切蒐集時寫出的索引（每張裁切一列）
  - <exclusions>                   人工排除清單（class,identity,image,action），可不存在；預設 dataset/reid/_workspace/working/exclusions.csv
  - <auto-exclusions>              自動排除清單（class,identity,image,action,rule），可不存在；兩份清單都套用；
                                   預設 dataset/reid/_workspace/working/auto_exclusions.csv
  - --exclude-cameras              抽查不合格而整支排除的鏡頭（見 CONTEXT.md「抽查」），其所有裁切不進入版本
  - --merges                       碎片合併清單（class,identity,merged_identity,...，build_fragment_merges.py 產生）；
                                   預設不套用。套用時在排除之後、最少張數之前把原始身分改名為合併後的身分
  - config/reid/reid_split.yaml         切分規則（val 的鏡頭與日期、每身分張數上下限）
輸出（dataset/reid/<version>/，版本的 splits/manifest.csv 已存在時報錯）：
  - splits/manifest.csv            crop_path,identity,class,camera,date,split
  - splits/summary.json            各類別／split／鏡頭的身分數與張數、兩份排除清單的筆數、被排除的鏡頭、
                                   合併清單（路徑、被合併的原始身分數、合併後的身分數）
  - splits/split_rules.yaml        本次使用的規則複本
  - metadata/                      本次實際使用的排除清單與合併清單複本（只複製存在的檔案）、provenance.yaml
  - bounding_box_train／bounding_box_test／query/images.csv、crops/LOCATION.yaml、dataset.yaml、README.md
                                   （Train／Gallery／Query 清單，不複製影像；Query 沿用 val 評估規則、種子 0）
  指定舊的 --splits-root 時維持舊行為：只寫 <splits-root>/<version>/ 三個檔案。

用法：
    python document/reid/scripts/data/build_reid_split.py --dataset-version v1        # --version 為舊名稱
    python document/reid/scripts/data/build_reid_split.py --dataset-version v2 --exclude-cameras C000056
    python document/reid/scripts/data/build_reid_split.py --dataset-version v3 --merges dataset/reid/_workspace/working/fragment_merges.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

from safetrajai.evaluation.dataset_layout import load_dataset_registry
from safetrajai.paths import CONFIG_DIR
from safetrajai.reid.dataset_index import read_all_indexes
from safetrajai.reid.manifest import MANIFEST_FIELDS, build_manifest, load_split_rules, summarize
from safetrajai.reid.version_layout import write_derived_files
from safetrajai.reid.version_paths import SPLITS_DIR, add_dataset_args, dataset_dir, metadata_file, working_dir


def read_exclusions(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def eval_cameras() -> set[str]:
    return {cam for entry in load_dataset_registry().values() if entry.get("role") == "eval" for cam in entry.get("cameras", [])}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_dataset_args(parser, version_required=True)
    parser.add_argument("--crop-root", default=None, help="預設 <dataset-root>/crops")
    parser.add_argument("--exclusions", default=None, help="預設 <dataset-root>/_workspace/working/exclusions.csv")
    parser.add_argument("--auto-exclusions", default=None, help="預設 <dataset-root>/_workspace/working/auto_exclusions.csv")
    parser.add_argument("--exclude-cameras", nargs="*", default=[], help="整支排除的鏡頭，例如 C000056")
    parser.add_argument("--merges", default=None, help="碎片合併清單，例如 dataset/reid/_workspace/working/fragment_merges.csv")
    parser.add_argument("--rules", default=str(CONFIG_DIR / "reid" / "reid_split.yaml"))
    parser.add_argument("--no-exclusions", action="store_true", help="明確表示不套用任何排除清單（兩份排除清單都不存在時會停止）")
    args = parser.parse_args()

    version, root = args.dataset_version, Path(args.dataset_root)
    legacy_layout = bool(args.splits_root)
    out_dir = Path(args.splits_root) / version if legacy_layout else dataset_dir(version, root) / SPLITS_DIR
    if (out_dir / "manifest.csv").exists() or (legacy_layout and out_dir.exists()):
        raise SystemExit(f"資料集版本已存在，不覆寫：{out_dir}")
    crop_root = Path(args.crop_root) if args.crop_root else root / "crops"
    exclusions_path = Path(args.exclusions) if args.exclusions else working_dir(root) / "exclusions.csv"
    auto_path = Path(args.auto_exclusions) if args.auto_exclusions else working_dir(root) / "auto_exclusions.csv"
    if not (args.exclusions or args.auto_exclusions) and not exclusions_path.exists() and not auto_path.exists() and not args.no_exclusions:
        raise SystemExit(f"找不到任何排除清單（{exclusions_path}、{auto_path}）；請先備妥清單，或加 --no-exclusions 明確表示不套用排除")

    rules = load_split_rules(Path(args.rules))
    excluded_cameras = sorted(set(args.exclude_cameras))
    index_rows = [r for r in read_all_indexes(crop_root) if r["camera"] not in excluded_cameras]
    manual, auto = ([], []) if args.no_exclusions else (read_exclusions(exclusions_path), read_exclusions(auto_path))
    merge_rows = []
    if args.merges:
        if not Path(args.merges).exists():
            raise SystemExit(f"找不到合併清單：{args.merges}")
        merge_rows = read_exclusions(Path(args.merges))
    merges = {(r["class"], r["identity"]): r["merged_identity"] for r in merge_rows}
    manifest = build_manifest(index_rows, manual + auto, rules, eval_cameras(), merges)

    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(manifest)
    summary = {**summarize(manifest), "exclusions": {"auto": len(auto), "manual": len(manual)},
               "excluded_cameras": excluded_cameras,
               "merges": {"path": args.merges, "merged_identities": len(merges),
                          "merged_into": len({(c, m) for (c, _), m in merges.items()})}}
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    shutil.copyfile(args.rules, out_dir / "split_rules.yaml")
    if not legacy_layout:
        copied = []
        for source, name in ((exclusions_path, "exclusions.csv"), (auto_path, "auto_exclusions.csv"),
                             (Path(args.merges) if args.merges else None, "fragment_merges.csv")):
            if source is not None and source.exists():
                target = metadata_file(name, version, root)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
                copied.append(name)
        provenance = {"built_by": "document/reid/scripts/data/build_reid_split.py",
                      "inputs": {"exclusions": str(exclusions_path), "auto_exclusions": str(auto_path), "merges": args.merges,
                                 "rules": args.rules, "excluded_cameras": excluded_cameras}}
        write_derived_files(root, version, manifest, summary, sorted(copied), 0,
                            "由 `document/reid/scripts/data/build_reid_split.py` 直接產生；Query 沿用 val 評估規則（種子 0）。", provenance)
    print(f"{version}: {summary['identities']} identities, {summary['crops']} crops -> {out_dir}")


if __name__ == "__main__":
    main()
