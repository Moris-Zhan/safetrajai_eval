"""Derived files of a dataset version: Train / Gallery / Query lists, dataset.yaml, crops pointer, provenance, README.

The lists reuse the manifest columns and never copy image bytes; paths stay relative to the shared crop tree.
Gallery and Query follow the existing evaluation protocol (training/evaluate.py: one seeded query per identity,
everything else is gallery), so the split logic of the manifest is unchanged.
"""

from __future__ import annotations

import csv
from collections import Counter
from datetime import date
from pathlib import Path

import numpy as np
import yaml

from safetrajai.reid.manifest import MANIFEST_FIELDS
from safetrajai.reid.training.data import identity_labels
from safetrajai.reid.training.evaluate import split_query_gallery
from safetrajai.reid.version_paths import (
    CROPS_DIR, DATASET_YAML, GALLERY_DIR, IMAGE_LIST, METADATA_DIR, QUERY_DIR, ROLE_DIRS, SPLITS_DIR, TRAIN_DIR,
    dataset_dir,
)


def partition_rows(rows: list[dict], seed: int) -> dict[str, list[dict]]:
    train = [r for r in rows if r["split"] == "train"]
    val = [r for r in rows if r["split"] == "val"]
    labels = identity_labels(val)
    label_array = np.array([labels[(r["class"], r["identity"])] for r in val], dtype=int)
    queries, gallery = split_query_gallery(label_array, seed)
    return {"train": train, "gallery": [val[int(i)] for i in gallery], "query": [val[int(i)] for i in queries]}


def describe_rows(rows: list[dict]) -> dict:
    return {
        "images": len(rows),
        "identities": len({(r["class"], r["identity"]) for r in rows}),
        "cameras": sorted({r["camera"] for r in rows}),
        "images_by_class": dict(sorted(Counter(r["class"] for r in rows).items())),
    }


def write_image_list(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def describe_lineage(summary: dict) -> list[str]:
    lines = []
    exclusions = summary.get("exclusions")
    if exclusions:
        lines.append(f"套用排除清單：自動 {exclusions['auto']} 筆、人工 {exclusions['manual']} 筆")
    else:
        lines.append("未套用任何排除清單（審查前的基準）")
    merges = summary.get("merges")
    if merges:
        lines.append(f"套用碎片合併：{merges['merged_identities']} 個原始身分合併為 {merges['merged_into']} 個身分")
    if summary.get("excluded_cameras"):
        lines.append(f"整支排除的鏡頭：{', '.join(summary['excluded_cameras'])}")
    return lines


def _readme(version: str, parts: dict[str, list[dict]], summary: dict, metadata: list[str], seed: int, origin: str) -> str:
    stats = {role: describe_rows(rows) for role, rows in parts.items()}
    table = "\n".join(f"| {name} | {ROLE_DIRS[role]}/{IMAGE_LIST} | {s['images']} | {s['identities']} | {', '.join(s['cameras'])} |"
                      for (role, s), name in zip(stats.items(), ("Train", "Gallery", "Query")))
    lineage = "\n".join(f"- {line}" for line in describe_lineage(summary))
    meta = "\n".join(f"- `{METADATA_DIR}/{name}`" for name in metadata) or "- （無；本版本沒有套用任何排除或合併清單）"
    return f"""# 資料集版本 {version}

Market-1501 風格的 Re-ID 資料集版本。**不複製任何影像**：三個影像目錄裡放的是清單檔（`{IMAGE_LIST}`，欄位與 manifest 相同），
影像本體在共用的裁切樹（`crops/` 指標檔指向 `dataset/reid/crops/`，`crop_path` 相對於它）。

## 內容

| 角色 | 清單 | 影像數 | 身分數 | 鏡頭 |
|---|---|---|---|---|
{table}

- `{TRAIN_DIR}/`：manifest 中 `split=train` 的列。
- `{GALLERY_DIR}/`：manifest 中 `split=val` 的列，扣除 Query。
- `{QUERY_DIR}/`：沿用既有 val 檢索評估規則（`safetrajai/reid/training/evaluate.py`），每個身分以固定種子（seed={seed}）取 1 張，只有 1 張的身分不當 Query。
- `{CROPS_DIR}/`：共用裁切樹的位置說明（`LOCATION.yaml`）；實體在 `dataset/reid/crops/`，三個版本共用，不屬於任何單一版本。
- `{SPLITS_DIR}/`：`manifest.csv`（權威切分，訓練只讀它）、`split_rules.yaml`、`summary.json`。
- `{METADATA_DIR}/`：本版本的處理紀錄與清單，見下。
- `{DATASET_YAML}`：機器可讀的版本描述（路徑、張數、規則）。

## 來源與處理紀錄

{lineage}
{origin}

版本專屬的清單：
{meta}

`{METADATA_DIR}/provenance.yaml` 記錄每份清單的歸屬證據（行數與 `summary.json` 的紀錄一致）與遷移來源。

## 使用方式

```bash
python document/reid/scripts/train/pack_manifest.py --dataset-version {version}
python document/reid/scripts/train/train_reid.py --dataset-version {version} --output models/reid/class_reid_weights_<run>
python document/reid/scripts/train/eval_reid.py --dataset-version {version} --weights <model.pt>
```

身分（`identity`）、鏡頭（`camera`）與 track id 沿用原值，未重新編號。評估鏡頭不會出現在任何版本。
"""


def write_derived_files(root: Path, version: str, rows: list[dict], summary: dict, metadata: list[str],
                        seed: int, origin: str, provenance: dict) -> dict:
    base = dataset_dir(version, root)
    parts = partition_rows(rows, seed)
    for role, role_rows in parts.items():
        write_image_list(base / ROLE_DIRS[role] / IMAGE_LIST, role_rows)
    crops_dir = base / CROPS_DIR
    crops_dir.mkdir(parents=True, exist_ok=True)
    (crops_dir / "LOCATION.yaml").write_text(yaml.safe_dump(
        {"note": "共用裁切樹，三個版本共用，不複製；crop_path 相對於 crop_root",
         "crop_root": "../../crops"}, allow_unicode=True, sort_keys=False), encoding="utf-8")
    counts = {role: describe_rows(role_rows) for role, role_rows in parts.items()}
    config = {
        "dataset_version": version,
        "layout": "market1501-list (清單檔，不複製影像)",
        "crop_root": "../crops",
        "manifest": f"{SPLITS_DIR}/manifest.csv",
        "lists": {role: f"{ROLE_DIRS[role]}/{IMAGE_LIST}" for role in ROLE_DIRS},
        "query_gallery_protocol": {"source": "safetrajai/reid/training/evaluate.py::split_query_gallery", "seed": seed},
        "counts": counts,
        "metadata": {name: f"{METADATA_DIR}/{name}" for name in metadata},
        "created": date.today().isoformat(),
    }
    (base / DATASET_YAML).write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")
    (base / METADATA_DIR).mkdir(parents=True, exist_ok=True)
    (base / METADATA_DIR / "provenance.yaml").write_text(
        yaml.safe_dump({"dataset_version": version, "lineage": describe_lineage(summary), **provenance},
                       allow_unicode=True, sort_keys=False), encoding="utf-8")
    (base / "README.md").write_text(_readme(version, parts, summary, metadata, seed, origin), encoding="utf-8")
    return counts
