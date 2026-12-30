"""Write README.md into each dataset/detection/datasets/<version>/ folder, generated from that version's manifest.json.

The text is Traditional Chinese and only states what the manifest, the class list and the training records show; a missing field is
written as "未記錄" instead of being guessed. The training runs listed are the runs/detection/finetune/*/train_record.json whose
"export" field names the version. Dry run by default; an unchanged README is not written again.

    python document/detection/scripts/data/write_version_readme.py                    # dry run: list the README files that would be written
    python document/detection/scripts/data/write_version_readme.py --apply            # write README.md in every version folder
    python document/detection/scripts/data/write_version_readme.py --version v2.1.0 --apply   # one version only
"""

import argparse
import json
from pathlib import Path

from safetrajai.classes import CLASS_NAMES
from safetrajai.detection_layout import DATASETS_ROOT
from safetrajai.paths import PROJECT_ROOT

EVALUATION_CAMERAS = ("C000025", "C000012", "C000056")
NOT_RECORDED = "未記錄"


def number(value: object) -> str:
    return f"{value:,}" if isinstance(value, int) and not isinstance(value, bool) else str(value)


def known_runs(runs_root: Path, version: str) -> list[str]:
    finetune = runs_root / "finetune"
    if not finetune.is_dir():
        return []
    names = []
    for record in sorted(finetune.glob("*/train_record.json")):
        try:
            if json.loads(record.read_text(encoding="utf-8")).get("export") == version:
                names.append(record.parent.name)
        except (OSError, ValueError):
            continue
    return names


def info_table(manifest: dict) -> list[str]:
    base = manifest.get("base")
    legacy = manifest.get("legacy_base")
    parent = NOT_RECORDED if base is None else f"`{base}`" + (f"（舊名稱 `{legacy}`）" if legacy else "")
    rows = [("版本", f"`{manifest['version']}`")]
    if manifest.get("alias"):
        rows.append(("別名", f"`{manifest['alias']}`"))
    rows += [("舊名稱", f"`{manifest['previous_name']}`" if manifest.get("previous_name") else NOT_RECORDED),
             ("建立時間（UTC）", manifest.get("created_at") or NOT_RECORDED), ("父版本", parent)]
    return ["| 項目 | 內容 |", "| --- | --- |"] + [f"| {name} | {value} |" for name, value in rows]


def box_table(manifest: dict) -> list[str]:
    boxes = manifest.get("boxes_per_class")
    if not boxes:
        return ["manifest.json 沒有記錄各類別框數。"]
    lines = ["| 類別 | train | val |", "| --- | --- | --- |"]
    for name in CLASS_NAMES.values():
        lines.append(f"| {name} | {number(boxes.get('train', {}).get(name, 0))} | {number(boxes.get('val', {}).get(name, 0))} |")
    return lines


def source_lines(manifest: dict) -> list[str]:
    lines = []
    if manifest.get("labels"):
        lines.append(f"- 標籤版本：`{manifest['labels']}`" + (f"（切分 `{manifest['split']}`）" if manifest.get("split") else ""))
    for split, count in (manifest.get("human_frames") or {}).items():
        lines.append(f"- 人工標註幀數（{split}）：{number(count)}")
    if "replaced" in manifest:
        lines.append(f"- 被人工標籤取代的幀：{number(manifest['replaced'])}")
    if "removed" in manifest:
        lines.append(f"- 被移除的幀：{number(manifest['removed'])}")
    if manifest.get("ignore"):
        lines.append(f"- 忽略區處理：{manifest['ignore']}")
    if "mask_drop_ratio" in manifest:
        lines.append(f"- 遮罩：框面積落在遮罩內達 {manifest['mask_drop_ratio']} 即丟棄；遮罩鏡頭 {manifest.get('masked_cameras') or '無'}；"
                     f"驗證集遮罩 {manifest.get('val_masks')}")
    if "pseudo_labels" in manifest:
        lines.append(f"- 偽標籤：{manifest['pseudo_labels']}")
    pseudo = manifest.get("pseudo")
    if isinstance(pseudo, dict):
        excluded = pseudo.get("excluded_stems") or []
        lines.append(f"- 偽標籤池：`{pseudo.get('source')}`，加入 {number(pseudo.get('frames_added', 0))} 幀")
        lines.append(f"- 教師權重：`{pseudo.get('weights')}`")
        lines.append(f"- 標註信心門檻 {pseudo.get('label_conf')}、忽略信心門檻 {pseudo.get('ignore_conf')}、"
                     f"遮罩丟棄比例 {pseudo.get('mask_drop_ratio')}、imgsz {pseudo.get('imgsz')}")
        lines.append(f"- 排除 {len(excluded)} 幀（檔名開頭 {'、'.join(pseudo.get('excluded_prefixes') or [])}），清單在 `manifest.json` 的 `pseudo.excluded_stems`")
        boxes = pseudo.get("boxes_per_class") or {}
        if boxes:
            lines.append("- 偽標籤框數：" + "、".join(f"{name} {number(count)}" for name, count in boxes.items()))
    if "person_repeat" in manifest:
        lines.append(f"- person 重複倍數：{manifest['person_repeat']}；tiny person 偽標籤：{manifest.get('tiny_person_pseudo')}")
    mined = manifest.get("mined_person_frames")
    if isinstance(mined, dict) and "frames_used" in mined:
        lines.append(f"- 挖掘的 person 幀：{number(mined['frames_used'])}")
    return lines or ["manifest.json 沒有記錄標籤來源。"]


def build_readme(manifest: dict, runs: list[str]) -> str:
    version = manifest["version"]
    frames = manifest.get("frames") or {}
    classes = "、".join(f"{class_id} {name}" for class_id, name in CLASS_NAMES.items())
    val = "、".join(manifest.get("val") or []) or NOT_RECORDED
    sections = [
        f"# {version}：偵測訓練資料集", "",
        "本資料夾是一份自成一體的 Ultralytics YOLO 偵測資料集（`images/{train,val}/`、`labels/{train,val}/`、`data.yaml`、`manifest.json`）。"
        "欄位的完整內容見 `manifest.json`；這份說明由 `document/detection/scripts/data/write_version_readme.py` 依 manifest 產生。", "",
        "## 版本資訊", "", *info_table(manifest), "",
        "## 影像張數與類別", "", "| 切分 | 影像張數 |", "| --- | --- |",
        *[f"| {split} | {number(frames[split])} |" for split in ("train", "val") if split in frames], "",
        f"類別（YOLO 類別編號）：{classes}。", "",
        "## 各類別框數", "", *box_table(manifest), "",
        "## 標籤來源與處理", "", *source_lines(manifest), "",
        "## 驗證序列與評估鏡頭", "",
        f"- 驗證序列（val）：{val}",
        f"- 評估鏡頭 {'、'.join(EVALUATION_CAMERAS)} 的影像不會出現在 train，由測試 `test_detection_training_images_never_come_from_an_evaluation_camera` 檢查。",
        "",
        "## 已知的訓練紀錄", "",
        *([f"- `runs/detection/finetune/{name}/`" for name in runs] or ["沒有找到以此版本訓練的執行紀錄（`train_record.json` 的 `export` 欄位）。"]), "",
        "## 使用方式", "", "```bash",
        f"python document/detection/scripts/train/train_finetune.py --export {version}   # 訓練",
        f"# Ultralytics：data=dataset/detection/datasets/{version}/data.yaml", "```", "",
        "## 注意事項", "",
        "- 本資料集由 CCTV 影像建立，屬私有、內部使用；未經授權不得公開或散布。",
        "- `data.yaml` 的 `path:` 是本機絕對路徑；搬到別的機器要改。",
        "- 首次訓練時 Ultralytics 會在 `labels/` 旁重建 `labels.cache`。",
    ]
    return "\n".join(sections) + "\n"


def write_all(datasets_root: Path, runs_root: Path, apply: bool, only: tuple[str, ...] = ()) -> dict[str, str]:
    texts: dict[str, str] = {}
    for folder in sorted(path for path in datasets_root.iterdir() if (path / "manifest.json").is_file()):
        if only and folder.name not in only:
            continue
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        texts[folder.name] = build_readme(manifest, known_runs(runs_root, manifest["version"]))
        target = folder / "README.md"
        if apply and not (target.is_file() and target.read_text(encoding="utf-8") == texts[folder.name]):
            target.write_text(texts[folder.name], encoding="utf-8")
    return texts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", action="append", default=[], help="only this version folder (repeatable); default: all")
    parser.add_argument("--apply", action="store_true", help="write README.md (default: dry run)")
    parser.add_argument("--datasets-root", type=Path, default=DATASETS_ROOT, help="dataset/detection/datasets directory")
    parser.add_argument("--runs-root", type=Path, default=PROJECT_ROOT / "runs" / "detection", help="runs/detection directory")
    args = parser.parse_args()
    texts = write_all(args.datasets_root, args.runs_root, args.apply, tuple(args.version))
    print(("WROTE" if args.apply else "DRY RUN") + f": {len(texts)} README.md")
    for version, text in texts.items():
        print(f"  {args.datasets_root / version / 'README.md'}  ({len(text.splitlines())} lines)")


if __name__ == "__main__":
    main()
