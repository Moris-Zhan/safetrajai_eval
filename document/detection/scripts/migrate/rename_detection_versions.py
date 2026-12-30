"""Rename the dataset/detection version folders to semantic versions (run after migrate_detection_layout_v2.py).

    ft_e2 -> v1.0.0    ft_r1 -> v1.1.0    ft_r2_auto -> v2.0.0    ft_r2 -> v2.1.0

Per version it renames datasets/<old> to datasets/<new>, sets "version" (and "base", when the base is also renamed) in
manifest.json and keeps the old values in "previous_name" and "legacy_base", and rewrites the "path:" line of data.yaml. The three
training-run paths named after ft_e2 (ft_e2_s0, ft_e2_s1, check/ft_e2__r1_t4) are renamed too. Nothing is copied and no image or
label is read. Every step goes to sources/rename_versions_v2.json together with the old-to-new name rules that
rewrite_run_paths.py --names-record uses for the text records. The default is a dry run; --revert undoes an applied rename exactly.

    python document/detection/scripts/migrate/rename_detection_versions.py             # dry run, prints every step
    python document/detection/scripts/migrate/rename_detection_versions.py --apply     # rename folders, edit manifests and data.yaml
    python document/detection/scripts/migrate/rename_detection_versions.py --revert    # undo it from the record
"""

import argparse
import hashlib
import json
import os
import re
from pathlib import Path

from safetrajai.detection_layout import DETECTION_ROOT
from safetrajai.paths import PROJECT_ROOT

VERSION_MAP = {"ft_e2": "v1.0.0", "ft_r1": "v1.1.0", "ft_r2_auto": "v2.0.0", "ft_r2": "v2.1.0"}
RUN_ID_MAP = {"ft_e2_s0": "v1.0.0_s0", "ft_e2_s1": "v1.0.0_s1", "ft_e2__r1_t4": "v1.0.0__r1_t4", "ft_e2__yolo11x_base": "v1.0.0__yolo11x_base"}
RECORD = Path("sources") / "rename_versions_v2.json"
REVERTED_RECORD = Path("sources") / "rename_versions_v2.reverted.json"
BACKUP_DIR_NAME = "path_rewrite_backup"
PATH_LINE = re.compile(r"^path:[^\r\n]*", re.MULTILINE)


def sha256_of(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def dump(data: dict, style: tuple[int | None, bool], trailing_newline: bool) -> str:
    indent, ensure_ascii = style
    return json.dumps(data, indent=indent, ensure_ascii=ensure_ascii) + ("\n" if trailing_newline else "")


def find_style(text: str) -> tuple[int | None, bool]:
    """Return the (indent, ensure_ascii) pair with which json.dumps reproduces text exactly, else raise."""
    data = json.loads(text)
    indented = next((line for line in text.splitlines()[1:] if line.startswith(" ")), None)
    indent = len(indented) - len(indented.lstrip(" ")) if indented else None
    for ensure_ascii in (False, True):
        if dump(data, (indent, ensure_ascii), text.endswith("\n")) == text:
            return indent, ensure_ascii
    raise ValueError("manifest does not round-trip through json.dumps; refusing to rewrite it")


def renamed_manifest(data: dict, old: str, new: str, version_map: dict[str, str]) -> tuple[dict, dict, list[str]]:
    if "version" not in data:
        raise ValueError(f"{old}: manifest has no version field")
    edits: dict[str, dict] = {"version": {"before": data["version"], "after": new}}
    added = ["previous_name"]
    result: dict = {}
    for key, value in data.items():
        if key == "version":
            result["version"] = new
            result["previous_name"] = old
        elif key == "base" and value in version_map:
            edits["base"] = {"before": value, "after": version_map[value]}
            result["base"] = version_map[value]
            result["legacy_base"] = value
            added.append("legacy_base")
        else:
            result[key] = value
    return result, edits, added


def restored_manifest(data: dict, edits: dict[str, dict], added: list[str]) -> dict:
    return {key: edits[key]["before"] if key in edits else value for key, value in data.items() if key not in added}


def plan_manifest(folder: Path, old: str, new: str, version_map: dict[str, str]) -> tuple[dict, str]:
    text = folder.joinpath("manifest.json").read_bytes().decode("utf-8")
    style = find_style(text)
    changed, edits, added = renamed_manifest(json.loads(text), old, new, version_map)
    after = dump(changed, style, text.endswith("\n"))
    entry = {"directory": f"datasets/{new}", "old": old, "new": new, "edits": edits, "added": added,
             "sha256_before": sha256_of(text.encode("utf-8")), "sha256_after": sha256_of(after.encode("utf-8"))}
    return entry, after


def renamed_entry(name: str, lookup: dict[str, str]) -> str | None:
    for key in sorted(lookup, key=len, reverse=True):
        if name == key or name.startswith(key + "."):
            return lookup[key] + name[len(key):]
    return None


def plan(detection: Path, runs: Path, version_map: dict[str, str], run_id_map: dict[str, str]) -> dict:
    datasets, manifests, yaml_paths, run_paths = [], [], [], []
    texts: dict[str, str] = {}
    for old, new in sorted(version_map.items()):
        source = detection / "datasets" / old
        if not source.is_dir():
            continue
        if (detection / "datasets" / new).exists():
            raise FileExistsError(f"target already exists: {detection / 'datasets' / new}")
        datasets.append({"old": old, "new": new})
        if source.joinpath("manifest.json").is_file():
            entry, after = plan_manifest(source, old, new, version_map)
            manifests.append(entry)
            texts[new] = after
        for name in sorted(path.name for path in source.glob("data*.yaml")):
            match = PATH_LINE.search(source.joinpath(name).read_bytes().decode("utf-8"))
            after_line = f"path: {detection / 'datasets' / new}"
            if match and match.group(0) != after_line:
                yaml_paths.append({"file": f"datasets/{new}/{name}", "before": match.group(0), "after": after_line})
    if runs.is_dir():
        lookup = {**version_map, **run_id_map}
        for folder, dirs, files in os.walk(runs):
            dirs[:] = sorted(name for name in dirs if name != BACKUP_DIR_NAME)
            for name in sorted(dirs + files):
                new_name = renamed_entry(name, lookup)
                if new_name is None:
                    continue
                source = Path(folder) / name
                target = source.with_name(new_name)
                if target.exists():
                    raise FileExistsError(f"target already exists: {target}")
                run_paths.append({"source": source.relative_to(runs).as_posix(), "target": target.relative_to(runs).as_posix()})
    run_paths.sort(key=lambda entry: entry["source"])
    sources = [entry["source"] for entry in run_paths]
    nested = [entry for entry in sources if any(entry.startswith(other + "/") for other in sources)]
    if nested:
        raise ValueError(f"renamed run paths nested inside other renamed paths: {nested[:3]}")
    return {"datasets": datasets, "manifests": manifests, "yaml_paths": yaml_paths, "run_paths": run_paths,
            "name_rules": {**version_map, **run_id_map}, "_texts": texts}


def write_record(detection: Path, record: dict) -> None:
    (detection / RECORD).parent.mkdir(parents=True, exist_ok=True)
    (detection / RECORD).write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")


def replace_path_line(path: Path, expected: str, replacement: str) -> None:
    text = path.read_bytes().decode("utf-8")
    match = PATH_LINE.search(text)
    if match is None or match.group(0) != expected:
        raise ValueError(f"{path}: expected the line {expected!r}")
    path.write_bytes((text[:match.start()] + replacement + text[match.end():]).encode("utf-8"))


def run(detection: Path, runs: Path, version_map: dict[str, str], run_id_map: dict[str, str], apply: bool) -> dict:
    planned = plan(detection, runs, version_map, run_id_map)
    texts = planned.pop("_texts")
    nothing = not (planned["datasets"] or planned["manifests"] or planned["yaml_paths"] or planned["run_paths"])
    if not apply or nothing:
        return planned
    record = {"datasets": [], "manifests": [], "yaml_paths": [], "run_paths": [], "name_rules": planned["name_rules"]}
    for entry in planned["datasets"]:
        os.rename(detection / "datasets" / entry["old"], detection / "datasets" / entry["new"])
        record["datasets"].append(entry)
        write_record(detection, record)
    for entry in planned["manifests"]:
        path = detection / entry["directory"] / "manifest.json"
        if sha256_of(path.read_bytes()) != entry["sha256_before"]:
            raise ValueError(f"{path} changed since the plan was made")
        path.write_bytes(texts[entry["new"]].encode("utf-8"))
        record["manifests"].append(entry)
        write_record(detection, record)
    for entry in planned["yaml_paths"]:
        replace_path_line(detection / entry["file"], entry["before"], entry["after"])
        record["yaml_paths"].append(entry)
        write_record(detection, record)
    for entry in planned["run_paths"]:
        os.rename(runs / entry["source"], runs / entry["target"])
        record["run_paths"].append(entry)
        write_record(detection, record)
    return planned


def check_revert(detection: Path, runs: Path, record: dict) -> None:
    for entry in record["datasets"]:
        if (detection / "datasets" / entry["old"]).exists():
            raise FileExistsError(f"original name is occupied: {detection / 'datasets' / entry['old']}")
        if not (detection / "datasets" / entry["new"]).is_dir():
            raise FileNotFoundError(f"renamed folder is missing: {detection / 'datasets' / entry['new']}")
    for entry in record["run_paths"]:
        if (runs / entry["source"]).exists():
            raise FileExistsError(f"original run path is occupied: {runs / entry['source']}")
        if not (runs / entry["target"]).exists():
            raise FileNotFoundError(f"renamed run path is missing: {runs / entry['target']}")
    for entry in record["manifests"]:
        path = detection / entry["directory"] / "manifest.json"
        if sha256_of(path.read_bytes()) != entry["sha256_after"]:
            raise ValueError(f"{path} changed after the rename; nothing was restored")
    for entry in record["yaml_paths"]:
        match = PATH_LINE.search((detection / entry["file"]).read_bytes().decode("utf-8"))
        if match is None or match.group(0) != entry["after"]:
            raise ValueError(f"{detection / entry['file']}: the path line no longer matches the record")


def revert(detection: Path, runs: Path) -> dict:
    record_path = detection / RECORD
    if not record_path.is_file():
        raise FileNotFoundError(f"no rename record at {record_path}")
    record = json.loads(record_path.read_text(encoding="utf-8"))
    check_revert(detection, runs, record)
    for entry in reversed(record["run_paths"]):
        os.rename(runs / entry["target"], runs / entry["source"])
    for entry in reversed(record["yaml_paths"]):
        replace_path_line(detection / entry["file"], entry["after"], entry["before"])
    for entry in reversed(record["manifests"]):
        path = detection / entry["directory"] / "manifest.json"
        text = path.read_bytes().decode("utf-8")
        original = dump(restored_manifest(json.loads(text), entry["edits"], entry["added"]), find_style(text), text.endswith("\n"))
        if sha256_of(original.encode("utf-8")) != entry["sha256_before"]:
            raise ValueError(f"{path}: the restored manifest does not match the recorded original")
        path.write_bytes(original.encode("utf-8"))
    for entry in reversed(record["datasets"]):
        os.rename(detection / "datasets" / entry["new"], detection / "datasets" / entry["old"])
    os.replace(record_path, detection / REVERTED_RECORD)
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--apply", action="store_true", help="rename folders, edit manifests and data.yaml (default: dry run)")
    parser.add_argument("--revert", action="store_true", help="undo an applied rename using sources/rename_versions_v2.json")
    parser.add_argument("--detection-root", type=Path, default=DETECTION_ROOT, help="dataset/detection directory")
    parser.add_argument("--runs-root", type=Path, default=PROJECT_ROOT / "runs" / "detection", help="runs/detection directory")
    args = parser.parse_args()
    if args.apply and args.revert:
        parser.error("--apply and --revert cannot be combined")
    if args.revert:
        record = revert(args.detection_root, args.runs_root)
        print(f"REVERTED: {len(record['datasets'])} folders, {len(record['manifests'])} manifests, {len(record['yaml_paths'])} data.yaml, "
              f"{len(record['run_paths'])} run paths")
        return
    result = run(args.detection_root, args.runs_root, VERSION_MAP, RUN_ID_MAP, apply=args.apply)
    print(("APPLIED" if args.apply else "DRY RUN") + f": {len(result['datasets'])} dataset folders, {len(result['manifests'])} manifests, "
          f"{len(result['yaml_paths'])} data.yaml, {len(result['run_paths'])} run paths")
    for entry in result["datasets"]:
        print(f"  datasets/{entry['old']}  =>  datasets/{entry['new']}")
    for entry in result["manifests"]:
        edits = ", ".join(f"{key} {value['before']} => {value['after']}" for key, value in entry["edits"].items())
        print(f"  manifest {entry['directory']}: {edits}; adds {', '.join(entry['added'])}")
    for entry in result["run_paths"]:
        print(f"  runs/detection/{entry['source']}  =>  {entry['target']}")
    if not (result["datasets"] or result["manifests"] or result["yaml_paths"] or result["run_paths"]):
        print("nothing to do (already renamed)")
    elif not args.apply:
        print("re-run with --apply to rename; then run rewrite_run_paths.py --names-record to update the text records")


if __name__ == "__main__":
    main()
