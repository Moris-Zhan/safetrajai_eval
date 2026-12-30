"""Rewrite of old dataset/detection paths in the text records under runs/detection (preview first, backed up, reversible)."""

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

from safetrajai.paths import PROJECT_ROOT

_spec = importlib.util.spec_from_file_location(
    "rewrite_run_paths", PROJECT_ROOT / "document" / "detection" / "scripts" / "migrate" / "rewrite_run_paths.py")
rewrite = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rewrite)

DETECTION = "/data/proj/dataset/detection"
MOVES = [
    {"source": "ft_r2", "target": "datasets/ft_r2"},
    {"source": "ft_r2_auto", "target": "datasets/ft_r2_auto"},
    {"source": "eval/fair_val", "target": "benchmarks/fair_val"},
    {"source": "sources/pseudo", "target": "sources/pseudo_labeled"},
    {"source": "sources/review", "target": "sources/annotated/review"},
]


@pytest.fixture
def rules() -> dict[str, str]:
    return rewrite.build_rules(MOVES, Path(DETECTION))


def write(path: Path, content: bytes | str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content if isinstance(content, bytes) else content.encode("utf-8"))
    return path


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tree(root: Path) -> dict[str, bytes]:
    return {path.relative_to(root).as_posix(): path.read_bytes() for path in sorted(root.rglob("*")) if path.is_file()}


def test_rules_cover_the_absolute_and_the_relative_form_of_every_moved_folder(rules: dict[str, str]) -> None:
    assert rules[f"{DETECTION}/ft_r2"] == f"{DETECTION}/datasets/ft_r2"
    assert rules["dataset/detection/ft_r2"] == "dataset/detection/datasets/ft_r2"
    assert rules["dataset/detection/eval/fair_val"] == "dataset/detection/benchmarks/fair_val"
    assert rules["dataset/detection/sources/review"] == "dataset/detection/sources/annotated/review"


def test_a_prefix_only_matches_at_a_path_boundary(rules: dict[str, str]) -> None:
    text = f'{DETECTION}/ft_r2 {DETECTION}/ft_r2/images "{DETECTION}/ft_r2" {DETECTION}/ft_r2_auto/images {DETECTION}/ft_r2b'
    new_text, count = rewrite.rewrite_text(text, rules)
    assert new_text == (f'{DETECTION}/datasets/ft_r2 {DETECTION}/datasets/ft_r2/images "{DETECTION}/datasets/ft_r2" '
                        f"{DETECTION}/datasets/ft_r2_auto/images {DETECTION}/ft_r2b")
    assert count == 4


def test_absolute_and_relative_paths_are_both_rewritten(rules: dict[str, str]) -> None:
    text = f"{DETECTION}/eval/fair_val/images\ndataset/detection/eval/fair_val/labels\n"
    new_text, count = rewrite.rewrite_text(text, rules)
    assert new_text == f"{DETECTION}/benchmarks/fair_val/images\ndataset/detection/benchmarks/fair_val/labels\n"
    assert count == 2


def test_sources_pseudo_does_not_catch_the_new_pseudo_labeled_name(rules: dict[str, str]) -> None:
    text = "dataset/detection/sources/pseudo/pl1/x dataset/detection/sources/pseudo_labeled/pl1/x"
    new_text, count = rewrite.rewrite_text(text, rules)
    assert new_text == "dataset/detection/sources/pseudo_labeled/pl1/x dataset/detection/sources/pseudo_labeled/pl1/x"
    assert count == 1


def test_rewriting_twice_changes_nothing_the_second_time(rules: dict[str, str]) -> None:
    once, _ = rewrite.rewrite_text(f"{DETECTION}/ft_r2/images dataset/detection/sources/pseudo/a", rules)
    twice, count = rewrite.rewrite_text(once, rules)
    assert twice == once and count == 0


def test_the_line_count_never_changes(rules: dict[str, str]) -> None:
    text = f"{DETECTION}/ft_r2/a.jpg\n{DETECTION}/ft_r2/b.jpg\r\n\n{DETECTION}/ft_r2/c.jpg"
    new_text, _ = rewrite.rewrite_text(text, rules)
    assert new_text.count("\n") == text.count("\n")
    assert new_text.splitlines() == [line.replace("/ft_r2/", "/datasets/ft_r2/") for line in text.splitlines()]


def test_only_text_records_are_scanned_and_logs_caches_and_binaries_are_left_alone(tmp_path: Path, rules: dict[str, str]) -> None:
    runs = tmp_path / "runs"
    body = f"{DETECTION}/ft_r2/images"
    for name in ("a.json", "b.yaml", "c.yml", "d.txt", "e.csv"):
        write(runs / "x" / name, body)
    for name in ("train.log", "labels.cache", "weights.pt", "frame.jpg"):
        write(runs / "x" / name, body)
    changes = rewrite.scan(runs, rules)
    assert sorted(change["file"] for change in changes) == ["x/a.json", "x/b.yaml", "x/c.yml", "x/d.txt", "x/e.csv"]


def test_a_text_file_that_is_not_utf8_is_reported_and_skipped(tmp_path: Path, rules: dict[str, str]) -> None:
    runs = tmp_path / "runs"
    write(runs / "bad.json", b"\xff\xfe\x00 not utf-8")
    write(runs / "good.json", f"{DETECTION}/ft_r2")
    plan = rewrite.plan(runs, rules)
    assert [change["file"] for change in plan["changes"]] == ["good.json"]
    assert plan["skipped"] == ["bad.json"]


def test_the_backup_folder_inside_runs_is_never_scanned(tmp_path: Path, rules: dict[str, str]) -> None:
    runs = tmp_path / "runs"
    write(runs / rewrite.BACKUP_DIR_NAME / "20260101T000000Z" / "old.json", f"{DETECTION}/ft_r2")
    assert rewrite.scan(runs, rules) == []


def test_preview_writes_nothing(tmp_path: Path, rules: dict[str, str]) -> None:
    runs = tmp_path / "runs"
    write(runs / "a.json", f"{DETECTION}/ft_r2/x")
    before = tree(tmp_path)
    result = rewrite.run(runs, rules, apply=False, stamp="20261230T000000Z")
    assert tree(tmp_path) == before
    assert result["changes"][0]["replacements"] == 1


def test_apply_backs_up_each_file_and_records_counts_and_hashes(tmp_path: Path, rules: dict[str, str]) -> None:
    runs = tmp_path / "runs"
    target = write(runs / "r" / "train_record.json", json.dumps({"export": f"{DETECTION}/ft_r2", "again": f"{DETECTION}/ft_r2/images"}))
    untouched = write(runs / "r" / "other.json", '{"nothing": 1}')
    before_hash, original = sha256(target), target.read_bytes()
    result = rewrite.run(runs, rules, apply=True, stamp="20261230T000000Z")
    backup = runs / rewrite.BACKUP_DIR_NAME / "20261230T000000Z"
    assert (backup / "r" / "train_record.json").read_bytes() == original
    assert not (backup / "r" / "other.json").exists()
    assert untouched.read_text(encoding="utf-8") == '{"nothing": 1}'
    assert json.loads(target.read_text(encoding="utf-8")) == {"export": f"{DETECTION}/datasets/ft_r2", "again": f"{DETECTION}/datasets/ft_r2/images"}
    record = json.loads((backup / rewrite.RECORD_NAME).read_text(encoding="utf-8"))
    entry = record["files"][0]
    assert entry["file"] == "r/train_record.json" and entry["replacements"] == 2
    assert entry["sha256_before"] == before_hash and entry["sha256_after"] == sha256(target)
    assert result["backup"] == backup


def test_a_second_apply_finds_nothing_and_leaves_no_backup(tmp_path: Path, rules: dict[str, str]) -> None:
    runs = tmp_path / "runs"
    write(runs / "a.json", f"{DETECTION}/ft_r2")
    rewrite.run(runs, rules, apply=True, stamp="20261230T000000Z")
    again = rewrite.run(runs, rules, apply=True, stamp="20261230T000100Z")
    assert again["changes"] == [] and again["backup"] is None
    assert sorted(path.name for path in (runs / rewrite.BACKUP_DIR_NAME).iterdir()) == ["20261230T000000Z"]


def test_revert_puts_every_file_back_byte_for_byte(tmp_path: Path, rules: dict[str, str]) -> None:
    runs = tmp_path / "runs"
    write(runs / "a.json", f"{DETECTION}/ft_r2/x\n")
    write(runs / "sub" / "b.txt", f"dataset/detection/sources/pseudo/a\r\n{DETECTION}/eval/fair_val")
    write(runs / "keep.log", f"{DETECTION}/ft_r2")
    before = tree(runs)
    result = rewrite.run(runs, rules, apply=True, stamp="20261230T000000Z")
    assert tree(runs) != before
    restored = rewrite.revert(result["backup"], runs)
    assert restored == 2
    after = {name: data for name, data in tree(runs).items() if not name.startswith(rewrite.BACKUP_DIR_NAME)}
    assert after == before


def test_revert_refuses_when_a_file_was_edited_after_the_rewrite(tmp_path: Path, rules: dict[str, str]) -> None:
    runs = tmp_path / "runs"
    target = write(runs / "a.json", f"{DETECTION}/ft_r2/x")
    result = rewrite.run(runs, rules, apply=True, stamp="20261230T000000Z")
    target.write_text("edited later", encoding="utf-8")
    with pytest.raises(ValueError):
        rewrite.revert(result["backup"], runs)
    assert target.read_text(encoding="utf-8") == "edited later"


def test_revert_without_a_record_fails_clearly(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        rewrite.revert(tmp_path / "missing", tmp_path)


NAME_RULES = {"ft_r2": "v2.1.0", "ft_r2_auto": "v2.0.0", "ft_e2": "v1.0.0", "ft_e2_s0": "v1.0.0_s0", "ft_e2__r1_t4": "v1.0.0__r1_t4"}


def test_name_rules_replace_whole_words_and_keep_longer_names_apart() -> None:
    text = "ft_r2 `ft_r2` ft_r2_auto ft_r2_s1 ft_r2b /datasets/ft_r2/images (ft_r2). ft_e2_s0.log ft_e2__r1_t4 ft_e2"
    new_text, count = rewrite.rewrite_text(text, NAME_RULES, names=True)
    assert new_text == "v2.1.0 `v2.1.0` v2.0.0 ft_r2_s1 ft_r2b /datasets/v2.1.0/images (v2.1.0). v1.0.0_s0.log v1.0.0__r1_t4 v1.0.0"
    assert count == 8


def test_name_rules_do_not_touch_a_name_inside_a_longer_word() -> None:
    text = "soft_r2 ft_r2x my_ft_r2 ft_r22 ft_r2-extra"
    new_text, count = rewrite.rewrite_text(text, NAME_RULES, names=True)
    assert new_text == "soft_r2 ft_r2x my_ft_r2 ft_r22 v2.1.0-extra" and count == 1


def test_name_mode_rewriting_twice_changes_nothing_the_second_time() -> None:
    once, _ = rewrite.rewrite_text("ft_r2 ft_r2_auto", NAME_RULES, names=True)
    twice, count = rewrite.rewrite_text(once, NAME_RULES, names=True)
    assert twice == once and count == 0


def make_name_tree(tmp_path: Path) -> Path:
    for relative, text in {
        "runs/a.json": "ft_r2", "runs/b.jsonl": "ft_e2\nft_e2\n", "runs/c.log": "ft_r2", "runs/w.pt": "ft_r2",
        "runs/skip/d.json": "ft_r2", "docs/e.md": "uses ft_r2_auto", "src/f.py": 'default="ft_e2"', "other/g.json": "ft_r2",
        f"runs/{rewrite.BACKUP_DIR_NAME}/old/h.json": "ft_r2",
    }.items():
        write(tmp_path / relative, text)
    return tmp_path


def test_name_mode_scans_only_the_included_roots_and_skips_excluded_and_binary_files(tmp_path: Path) -> None:
    root = make_name_tree(tmp_path)
    changes = rewrite.scan(root, NAME_RULES, names=True, include=("runs", "docs", "src"), exclude=("runs/skip",))
    assert sorted(change["file"] for change in changes) == ["docs/e.md", "runs/a.json", "runs/b.jsonl", "src/f.py"]


def test_name_mode_apply_backs_up_outside_the_scanned_tree_and_revert_restores_it(tmp_path: Path) -> None:
    root = make_name_tree(tmp_path)
    before = tree(root)
    parent = root / "runs" / rewrite.BACKUP_DIR_NAME
    result = rewrite.run(root, NAME_RULES, apply=True, stamp="20261230T010000Z", names=True, include=("runs", "docs", "src"),
                         exclude=("runs/skip",), backup_parent=parent)
    assert (root / "runs" / "a.json").read_text(encoding="utf-8") == "v2.1.0"
    assert (root / "src" / "f.py").read_text(encoding="utf-8") == 'default="v1.0.0"'
    assert (root / "other" / "g.json").read_text(encoding="utf-8") == "ft_r2"
    record = json.loads((parent / "20261230T010000Z" / rewrite.RECORD_NAME).read_text(encoding="utf-8"))
    assert record["root"] == str(root) and len(record["files"]) == 4 and result["backup"] == parent / "20261230T010000Z"
    assert rewrite.revert(result["backup"], root) == 4
    assert {name: data for name, data in tree(root).items() if "20261230T010000Z" not in name} == before


def test_name_mode_second_apply_finds_nothing(tmp_path: Path) -> None:
    root = make_name_tree(tmp_path)
    kwargs = {"names": True, "include": ("runs", "docs", "src"), "exclude": ("runs/skip",), "backup_parent": root / "runs" / rewrite.BACKUP_DIR_NAME}
    rewrite.run(root, NAME_RULES, apply=True, stamp="20261230T010000Z", **kwargs)
    again = rewrite.run(root, NAME_RULES, apply=True, stamp="20261230T010100Z", **kwargs)
    assert again["changes"] == [] and again["backup"] is None


def test_name_mode_revert_uses_the_root_stored_in_the_record(tmp_path: Path) -> None:
    root = make_name_tree(tmp_path)
    parent = root / "runs" / rewrite.BACKUP_DIR_NAME
    result = rewrite.run(root, NAME_RULES, apply=True, stamp="20261230T010000Z", names=True, include=("docs",), backup_parent=parent)
    assert rewrite.revert(result["backup"], tmp_path / "somewhere_else") == 1
    assert (root / "docs" / "e.md").read_text(encoding="utf-8") == "uses ft_r2_auto"
