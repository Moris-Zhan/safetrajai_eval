#!/usr/bin/env python3
"""
以資料集版本的 val 評估 Re-ID 權重的整體與各類別 mAP、Rank-1（design D4）。

每個身分以固定種子取 1 張作 query，其餘全部（跨類別）作 gallery。val 身分都在同一序列內，
分數偏樂觀，只作參考，不作為追蹤啟用 Re-ID 的依據。

用法：
    python document/reid/scripts/train/eval_reid.py --weights models/reid/class_reid_weights_dinov2s_v2/model.pt --dataset-version v2   # --version 為舊名稱
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from safetrajai.reid.version_paths import add_dataset_args, manifest_from_args
from safetrajai.reid.training.data import CropPack, default_pack_dir, read_manifest, verify_pack
from safetrajai.reid.training.evaluate import evaluate_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", required=True, help="model.pt（safetrajai-reid-v1 格式）")
    add_dataset_args(parser, version_required=True)
    parser.add_argument("--pack-dir", default=None, help="預設 ~/.cache/safetrajai/reid_packs/<version>/")
    parser.add_argument("--split", default="val", choices=["val", "train"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", default=None, help="結果 JSON 路徑（選用）")
    args = parser.parse_args()

    rows = read_manifest(manifest_from_args(args))
    pack = CropPack(Path(args.pack_dir) if args.pack_dir else default_pack_dir(args.dataset_version))
    verify_pack(pack, rows)
    result = evaluate_checkpoint(Path(args.weights), [r for r in rows if r["split"] == args.split], pack,
                                 args.seed, num_workers=args.workers)
    result.update({"manifest_version": args.dataset_version, "split": args.split, "seed": args.seed})
    text = json.dumps(result, indent=2, ensure_ascii=False)
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
