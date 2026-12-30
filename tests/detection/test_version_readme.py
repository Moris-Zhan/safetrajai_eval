"""README.md of a detection dataset version, generated from its manifest.json (Traditional Chinese, no invented facts)."""

import importlib.util
import json
from pathlib import Path

from safetrajai.paths import PROJECT_ROOT

_spec = importlib.util.spec_from_file_location(
    "write_version_readme", PROJECT_ROOT / "document" / "detection" / "scripts" / "data" / "write_version_readme.py")
readme = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(readme)

HUMAN_MANIFEST = {
    "version": "v2.1.0", "previous_name": "ft_r2", "base": "v2.0.0", "legacy_base": "ft_r2_auto", "labels": "hl_v1", "split": "train",
    "human_frames": {"train": 530}, "created_at": "2026-12-21T09:27:47+00:00", "frames": {"train": 1764, "val": 816}, "replaced": 530,
    "removed": 1105, "ignore": "painted gray (114), no label", "val": ["C000012", "C000056"], "replaced_stems": ["a", "b"],
}
AUTO_MANIFEST = {
    "version": "v2.0.0", "previous_name": "ft_r2_auto", "frames": {"train": 2869, "val": 816}, "val": ["C000012", "C000056"],
    "boxes_per_class": {"train": {"car": 10, "person": 2}, "val": {"car": 7}}, "mask_drop_ratio": 0.5, "masked_cameras": [], "val_masks": False,
    "pseudo_labels": False, "person_repeat": 1,
}


def test_the_title_and_the_name_table_show_the_new_and_the_old_name() -> None:
    text = readme.build_readme(HUMAN_MANIFEST, [])
    assert text.startswith("# v2.1.0：偵測訓練資料集")
    assert "| 舊名稱 | `ft_r2`" in text and "| 版本 | `v2.1.0`" in text


def test_the_lineage_names_the_parent_with_its_old_name() -> None:
    text = readme.build_readme(HUMAN_MANIFEST, [])
    assert "| 父版本 | `v2.0.0`（舊名稱 `ft_r2_auto`）" in text


def test_a_version_without_a_base_says_it_is_not_recorded_instead_of_guessing() -> None:
    text = readme.build_readme(AUTO_MANIFEST, [])
    assert "| 父版本 | 未記錄" in text and "| 建立時間（UTC） | 未記錄" in text


def test_image_counts_and_the_class_order_come_from_the_manifest_and_the_class_list() -> None:
    text = readme.build_readme(HUMAN_MANIFEST, [])
    assert "| train | 1,764 |" in text and "| val | 816 |" in text
    assert "0 person" in text and "5 truck" in text


def test_box_counts_per_class_are_listed_when_recorded_and_flagged_when_not() -> None:
    assert "| car | 10 | 7 |" in readme.build_readme(AUTO_MANIFEST, [])
    assert "manifest.json 沒有記錄各類別框數" in readme.build_readme(HUMAN_MANIFEST, [])


def test_label_sources_report_the_human_frames_and_the_replaced_and_removed_counts() -> None:
    text = readme.build_readme(HUMAN_MANIFEST, [])
    assert "人工標註幀數（train）：530" in text and "被人工標籤取代的幀：530" in text and "被移除的幀：1,105" in text
    assert "標籤版本：`hl_v1`" in text


STACKED_MANIFEST = {
    **HUMAN_MANIFEST, "version": "v3.0.0", "alias": "new_base_line", "base": "v2.1.0", "frames": {"train": 5013, "val": 816},
    "pseudo": {
        "source": "pl1", "weights": "models/detection/yolo11x_base.pt", "label_conf": 0.5, "ignore_conf": 0.25, "mask_drop_ratio": 0.5,
        "imgsz": 640, "frames_added": 3249, "boxes_per_class": {"car": 22491, "person": 351}, "excluded_prefixes": ["C000025"],
        "excluded_stems": ["C000025_x_000001", "C000025_x_000002"],
    },
}


def test_a_stacked_version_describes_its_pseudo_label_pool() -> None:
    text = readme.build_readme(STACKED_MANIFEST, [])
    assert "偽標籤池：`pl1`，加入 3,249 幀" in text and "教師權重：`models/detection/yolo11x_base.pt`" in text
    assert "標註信心門檻 0.5、忽略信心門檻 0.25、遮罩丟棄比例 0.5、imgsz 640" in text
    assert "排除 2 幀（檔名開頭 C000025）" in text and "car 22,491" in text and "person 351" in text


def test_the_validation_sequences_and_the_evaluation_cameras_are_stated() -> None:
    text = readme.build_readme(HUMAN_MANIFEST, [])
    assert "C000012、C000056" in text and "C000025" in text


def test_known_training_runs_are_listed_or_reported_as_none() -> None:
    assert "- `runs/detection/finetune/v2.1.0_s0/`" in readme.build_readme(HUMAN_MANIFEST, ["v2.1.0_s0"])
    assert "沒有找到" in readme.build_readme(HUMAN_MANIFEST, [])


def test_the_usage_section_has_the_paths_and_the_privacy_notice() -> None:
    text = readme.build_readme(HUMAN_MANIFEST, [])
    assert "dataset/detection/datasets/v2.1.0/data.yaml" in text and "--export v2.1.0" in text
    assert "私有" in text and "不得公開" in text


def test_an_alias_in_the_manifest_is_shown() -> None:
    text = readme.build_readme({**HUMAN_MANIFEST, "alias": "new_base_line"}, [])
    assert "| 別名 | `new_base_line`" in text


def test_known_runs_matches_the_export_field_of_the_train_records(tmp_path: Path) -> None:
    for name, export in (("v2.1.0_s0", "v2.1.0"), ("other_run", "v1.0.0"), ("v2.1.0_s1", "v2.1.0")):
        record = tmp_path / "finetune" / name / "train_record.json"
        record.parent.mkdir(parents=True)
        record.write_text(json.dumps({"export": export}), encoding="utf-8")
    assert readme.known_runs(tmp_path, "v2.1.0") == ["v2.1.0_s0", "v2.1.0_s1"]
    assert readme.known_runs(tmp_path / "missing", "v2.1.0") == []


def test_write_all_writes_one_readme_per_version_and_never_a_second_time_without_apply(tmp_path: Path) -> None:
    datasets, runs = tmp_path / "datasets", tmp_path / "runs"
    for manifest in (HUMAN_MANIFEST, AUTO_MANIFEST):
        folder = datasets / manifest["version"]
        folder.mkdir(parents=True)
        (folder / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    assert sorted(readme.write_all(datasets, runs, apply=False)) == ["v2.0.0", "v2.1.0"]
    assert not (datasets / "v2.1.0" / "README.md").exists()
    readme.write_all(datasets, runs, apply=True)
    assert (datasets / "v2.1.0" / "README.md").read_text(encoding="utf-8").startswith("# v2.1.0：偵測訓練資料集")
    before = (datasets / "v2.0.0" / "README.md").read_bytes()
    readme.write_all(datasets, runs, apply=True)
    assert (datasets / "v2.0.0" / "README.md").read_bytes() == before
