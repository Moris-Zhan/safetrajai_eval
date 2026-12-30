import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from safetrajai.paths import PROJECT_ROOT

_spec = importlib.util.spec_from_file_location(
    "eval_finetune", PROJECT_ROOT / "document" / "detection" / "scripts" / "train" / "eval_finetune.py")
evaluate = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(evaluate)

NAMES = {0: "person", 1: "car", 2: "scooter", 3: "small_truck", 4: "bus", 5: "truck"}


def _metrics(base: float, classes: tuple[int, ...] = (0, 1, 2, 3, 4, 5)) -> SimpleNamespace:
    all_ap = np.array([[base + 0.1 - 0.01 * i] * 10 for i in range(len(classes))])
    all_ap[:, 0] += 0.1
    box = SimpleNamespace(map=float(all_ap.mean()), map50=float(all_ap[:, 0].mean()), ap=all_ap.mean(1),
                          ap50=all_ap[:, 0], ap_class_index=np.array(classes))
    return SimpleNamespace(box=box, names=NAMES)


def test_summarize_reports_both_metrics_per_class() -> None:
    result = evaluate.summarize_metrics(_metrics(0.5))
    assert set(result) == {"map50_95", "map50", "per_class_ap50_95", "per_class_ap50"}
    assert list(result["per_class_ap50_95"]) == list(NAMES.values())
    assert result["per_class_ap50_95"]["person"] == pytest.approx(0.61)
    assert result["per_class_ap50"]["person"] == pytest.approx(0.7)
    assert result["map50"] > result["map50_95"]


def test_summarize_marks_classes_without_ground_truth_as_none() -> None:
    result = evaluate.summarize_metrics(_metrics(0.5, classes=(0, 1, 2, 4)))
    assert result["per_class_ap50_95"]["small_truck"] is None and result["per_class_ap50"]["truck"] is None
    assert result["per_class_ap50_95"]["bus"] is not None


def test_set_data_files_for_fair_val_splits_by_camera(tmp_path: Path) -> None:
    images = tmp_path / "images"
    images.mkdir()
    for name in ("C000012_x_f000001.jpg", "C000012_x_f000002.jpg", "C000056_y_f000001.jpg"):
        (images / name).write_bytes(b"")
    files = evaluate.set_data_files("fair_val", tmp_path / "work", fair_val_root=tmp_path)
    assert list(files) == ["all", "C000012", "C000056"]
    listing = Path(yaml.safe_load(files["C000012"].read_text(encoding="utf-8"))["val"])
    assert [Path(line).name for line in listing.read_text(encoding="utf-8").split()] == [
        "C000012_x_f000001.jpg", "C000012_x_f000002.jpg"]


def test_set_data_files_for_refine_val_lists_every_sequence(tmp_path: Path) -> None:
    root = tmp_path / "refine_val"
    root.mkdir()
    for stem in ("data", "data_C000011_20250512065725", "data_C000043_20250514071352"):
        (root / f"{stem}.yaml").write_text("names: {}\n", encoding="utf-8")
    files = evaluate.set_data_files("refine_val", tmp_path / "work", refine_val_root=root)
    assert list(files) == ["all", "C000011_20250512065725", "C000043_20250514071352"]
    assert files["all"] == root / "data.yaml"


def test_evaluate_weights_runs_every_set_and_image_size() -> None:
    calls: list[tuple[str, int]] = []

    def run_val(data: Path, imgsz: int) -> SimpleNamespace:
        calls.append((data.name, imgsz))
        return _metrics(0.5 if imgsz == 640 else 0.6)

    sets = {"tune": {"all": Path("t.yaml")}, "refine_val": {"all": Path("r.yaml"), "seq_a": Path("a.yaml")}}
    result = evaluate.evaluate_weights(run_val, sets, [640, 960])
    assert set(result) == {"640", "960"}
    assert set(result["640"]) == {"tune", "refine_val"}
    assert set(result["640"]["refine_val"]) == {"all", "seq_a"}
    assert result["960"]["tune"]["all"]["map50_95"] > result["640"]["tune"]["all"]["map50_95"]
    assert len(calls) == 6


def test_weights_entry_records_the_ultralytics_version_next_to_the_old_keys(tmp_path: Path) -> None:
    sizes = {"640": {"fair_val": {"all": {"map50_95": 0.5}}}}
    entry = evaluate.weights_entry(tmp_path / "last.pt", "8.4.253", sizes)
    assert entry == {"weights": str(tmp_path / "last.pt"), "ultralytics": "8.4.253", "sizes": sizes}


def test_parse_args_keeps_the_old_interface() -> None:
    args = evaluate.parse_args(["--export", "ft_v3", "--out", "o", "base=a.pt", "v3=b.pt"])
    assert args.sets is None and args.export == "ft_v3" and args.weights == ["base=a.pt", "v3=b.pt"]
    assert args.imgsz == [640]


def test_parse_args_for_the_three_sets() -> None:
    args = evaluate.parse_args(["--sets", "tune", "refine_val", "fair_val", "--imgsz", "640", "960",
                                "--out", "result.json", "base=a.pt"])
    assert args.sets == ["tune", "refine_val", "fair_val"] and args.imgsz == [640, 960]


def test_parse_args_requires_an_export_in_the_old_mode() -> None:
    with pytest.raises(SystemExit):
        evaluate.parse_args(["--out", "o", "base=a.pt"])


def test_parse_args_rejects_unknown_sets() -> None:
    with pytest.raises(SystemExit):
        evaluate.parse_args(["--sets", "holdout", "--out", "o.json", "base=a.pt"])
