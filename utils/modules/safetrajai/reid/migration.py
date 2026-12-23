"""Migration of dataset/reid from the purpose-based layout to the version-centric layout.

Phases (all but plan are explicit): plan (dry-run, read-only) -> apply (copies small text files, writes derived files,
never touches crops) -> verify -> cleanup (moves legacy items into _workspace/, only after verification passed).
Nothing is deleted. A CSV is copied into a version's metadata/ only when the version's summary.json proves it was used.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
import shutil
from datetime import date
from pathlib import Path

import yaml

from safetrajai.reid.manifest import summarize
from safetrajai.reid.training.data import read_manifest
from safetrajai.reid.version_layout import describe_rows, partition_rows, write_derived_files
from safetrajai.reid.version_paths import (
    CROPS_DIR, DATASET_YAML, IMAGE_LIST, METADATA_DIR, METADATA_FILES, ROLE_DIRS, SPLITS_DIR, WORKSPACE_DIR,
    dataset_dir, resolve_crop_root,
)

SPLIT_FILES = ("manifest.csv", "summary.json", "split_rules.yaml")
VERSION_SUBDIRS = (*ROLE_DIRS.values(), CROPS_DIR, METADATA_DIR, SPLITS_DIR)


def legacy_dir(root: Path) -> Path:
    return Path(root) / WORKSPACE_DIR / "legacy"


def _legacy_splits(root: Path) -> Path:
    current = Path(root) / SPLITS_DIR
    return current if current.is_dir() else legacy_dir(root) / SPLITS_DIR


def _legacy_csv(root: Path, name: str) -> Path:
    current = Path(root) / name
    return current if current.exists() else legacy_dir(root) / "root_csv" / name


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _csv_rows(path: Path) -> int:
    with Path(path).open(newline="", encoding="utf-8") as f:
        return sum(1 for _ in csv.DictReader(f))


def legacy_versions(root: Path) -> list[str]:
    splits = _legacy_splits(root)
    return sorted(p.name for p in splits.iterdir() if (p / "manifest.csv").exists()) if splits.is_dir() else []


def _summary(root: Path, version: str) -> dict:
    return json.loads((_legacy_splits(root) / version / "summary.json").read_text(encoding="utf-8"))


def _claims(summary: dict) -> dict[str, int]:
    exclusions, merges = summary.get("exclusions") or {}, summary.get("merges") or {}
    claims = {}
    if exclusions:
        claims["auto_exclusions.csv"] = int(exclusions["auto"])
        claims["exclusions.csv"] = int(exclusions["manual"])
    if merges and Path(str(merges.get("path", ""))).name == "fragment_merges.csv":
        claims["fragment_merges.csv"] = int(merges["merged_identities"])
    return claims


def owned_metadata(root: Path, version: str) -> dict[str, str]:
    """name -> evidence for every root CSV whose row count equals what the version's summary.json recorded."""
    owned = {}
    for name, expected in _claims(_summary(root, version)).items():
        source = _legacy_csv(root, name)
        if source.exists() and _csv_rows(source) == expected:
            owned[name] = f"summary.json 記錄 {expected} 筆，{name} 有 {expected} 筆"
    return owned


def _op(kind: str, src: str | None, dst: str, note: str) -> dict:
    return {"kind": kind, "src": src, "dst": dst, "note": note}


def plan_migration(root: Path) -> dict:
    root = Path(root)
    versions = legacy_versions(root)
    ops, unowned, kept = [], {}, []
    for version in versions:
        owned = owned_metadata(root, version)
        unowned[version] = sorted(set(_claims(_summary(root, version))) - set(owned))
        ops += [_op("mkdir", None, f"{version}/{sub}", "版本目錄") for sub in VERSION_SUBDIRS]
        ops += [_op("copy", f"splits/{version}/{name}", f"{version}/{SPLITS_DIR}/{name}", "既有切分（原樣複製）")
                for name in SPLIT_FILES]
        ops += [_op("copy", name, f"{version}/{METADATA_DIR}/{name}", owned[name]) for name in sorted(owned)]
        ops += [_op("generate", None, f"{version}/{ROLE_DIRS[r]}/{IMAGE_LIST}", "清單檔（不複製影像）") for r in ROLE_DIRS]
        ops += [_op("generate", None, f"{version}/{name}", "版本描述") for name in (DATASET_YAML, "README.md")]
        ops += [_op("generate", None, f"{version}/{METADATA_DIR}/provenance.yaml", "歸屬證據與處理紀錄"),
                _op("generate", None, f"{version}/{CROPS_DIR}/LOCATION.yaml", "共用裁切樹位置")]
    owners = {n: [v for v in versions if n in owned_metadata(root, v)] for n in METADATA_FILES}
    for name, who in owners.items():
        if not who and (root / name).exists():
            kept.append({"path": name, "reason": "沒有任何版本的 summary.json 能證明歸屬，原地保留"})
    kept.append({"path": CROPS_DIR, "reason": "v1/v2/v3 共用同一棵裁切樹，所有權不屬於單一版本；原地保留、不搬移、不複製"})
    if (root / "temp").is_dir():
        ops.append(_op("move", "temp", f"{WORKSPACE_DIR}/temp", "舊隔離資料（cleanup 階段）"))
    if (root / SPLITS_DIR).is_dir():
        ops.append(_op("move", SPLITS_DIR, f"{WORKSPACE_DIR}/legacy/{SPLITS_DIR}", "舊切分目錄（cleanup 階段）"))
    ops += [_op("move", name, f"{WORKSPACE_DIR}/legacy/root_csv/{name}", "舊根目錄清單（cleanup 階段）")
            for name in METADATA_FILES if owners[name] and (root / name).exists()]
    return {"versions": versions, "ops": ops, "kept": kept, "unowned_metadata_sources": unowned, "owners": owners}


def apply_migration(root: Path, seed: int) -> dict:
    root = Path(root)
    plan = plan_migration(root)
    existing = [v for v in plan["versions"] if dataset_dir(v, root).exists()]
    if existing:
        raise FileExistsError(f"版本目錄已存在，不覆寫：{existing}")
    for op in plan["ops"]:
        if op["kind"] == "mkdir":
            (root / op["dst"]).mkdir(parents=True, exist_ok=True)
        elif op["kind"] == "copy":
            shutil.copyfile(root / op["src"], root / op["dst"])
    counts = {}
    for version in plan["versions"]:
        rows = read_manifest(dataset_dir(version, root) / SPLITS_DIR / "manifest.csv")
        owned = owned_metadata(root, version)
        provenance = {
            "migrated_from": f"splits/{version}/",
            "migrated_on": date.today().isoformat(),
            "metadata_ownership": owned,
            "metadata_claimed_but_unverified": plan["unowned_metadata_sources"][version],
            "shared_crop_tree": "../crops（三個版本共用，未搬移）",
        }
        origin = ("遷移自舊版面 `splits/%s/`；`splits/` 內容原樣複製，Train／Gallery／Query 清單由 manifest 與既有 val 評估規則導出。" % version)
        counts[version] = write_derived_files(root, version, rows, _summary(root, version), sorted(owned), seed, origin, provenance)
    (root / WORKSPACE_DIR).mkdir(exist_ok=True)
    (root / WORKSPACE_DIR / "migration_plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"plan": plan, "counts": counts}


def _split_distribution(rows: list[dict]) -> list[dict]:
    return summarize(rows)["by_class_split_camera"]


def _verify_version(root: Path, version: str, eval_cameras: set[str], sample: int, seed: int) -> dict:
    legacy = _legacy_splits(root) / version
    base = dataset_dir(version, root)
    config = yaml.safe_load((base / DATASET_YAML).read_text(encoding="utf-8"))
    before_rows = read_manifest(legacy / "manifest.csv")
    after_rows = read_manifest(base / SPLITS_DIR / "manifest.csv")
    lists = {role: read_manifest(base / rel) for role, rel in config["lists"].items()}
    train_ids = {(r["class"], r["identity"]) for r in lists["train"]}
    test_ids = {(r["class"], r["identity"]) for r in lists["gallery"] + lists["query"]}
    listed = [r["crop_path"] for rows in lists.values() for r in rows]
    expected = partition_rows(after_rows, config["query_gallery_protocol"]["seed"])
    metadata_ok = all(_sha256(base / rel) == _sha256(_legacy_csv(root, name)) for name, rel in config["metadata"].items())
    crop_root = resolve_crop_root(version, root)
    paths = sorted({r["crop_path"] for r in after_rows})
    picked = random.Random(seed).sample(paths, min(sample, len(paths)))
    missing = [p for p in picked if not (crop_root / p).exists()]
    checks = {
        "split_files_identical": all(_sha256(legacy / n) == _sha256(base / SPLITS_DIR / n) for n in SPLIT_FILES),
        "lists_partition_manifest": sorted(listed) == sorted(r["crop_path"] for r in after_rows),
        "lists_match_protocol": all(lists[k] == expected[k] for k in expected),
        "no_identity_leakage": not (train_ids & test_ids),
        "no_eval_camera": not ({r["camera"] for r in after_rows} & eval_cameras),
        "metadata_identical_and_owned": metadata_ok and set(config["metadata"]) == set(owned_metadata(root, version)),
        "sampled_crops_exist": not missing,
        "before_after_stats_equal": describe_rows(before_rows) == describe_rows(after_rows)
        and _split_distribution(before_rows) == _split_distribution(after_rows),
    }
    return {"ok": all(checks.values()), "checks": checks, "missing_sample": missing[:5], "sampled": len(picked),
            "before": {**describe_rows(before_rows), "split_distribution": _split_distribution(before_rows)},
            "after": {**describe_rows(after_rows), "lists": {k: describe_rows(v) for k, v in lists.items()}}}


def verify_migration(root: Path, eval_cameras: set[str], sample: int, seed: int = 0) -> dict:
    root = Path(root)
    versions = {v: _verify_version(root, v, eval_cameras, sample, seed) for v in legacy_versions(root)}
    return {"ok": bool(versions) and all(r["ok"] for r in versions.values()), "versions": versions}


def _move(root: Path, src: str, dst: str) -> None:
    target = root / dst
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise FileExistsError(f"目的地已存在，不覆寫：{target}")
    shutil.move(str(root / src), str(target))


def cleanup_legacy(root: Path, eval_cameras: set[str], sample: int) -> list[dict]:
    root = Path(root)
    report = verify_migration(root, eval_cameras, sample)
    if not report["ok"]:
        raise RuntimeError("驗證未通過，不清理舊目錄：" + json.dumps(report, ensure_ascii=False)[:2000])
    plan = plan_migration(root)
    moves = [op for op in plan["ops"] if op["kind"] == "move"]
    for op in moves:
        _move(root, op["src"], op["dst"])
    (root / WORKSPACE_DIR / "working").mkdir(parents=True, exist_ok=True)
    notice = root / WORKSPACE_DIR / "temp" / "DO_NOT_USE.md"
    if notice.exists():
        text = notice.read_text(encoding="utf-8").replace("dataset/reid/temp/", "dataset/reid/_workspace/temp/")
        text += f"\n> {date.today().isoformat()}：本目錄由 `dataset/reid/temp/` 搬到 `dataset/reid/_workspace/temp/`（整個目錄 mv，內容未動）；還原指令已改為新路徑。\n"
        notice.write_text(text, encoding="utf-8")
    return moves
