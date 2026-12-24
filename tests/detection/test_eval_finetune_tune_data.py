import importlib.util
from pathlib import Path

import yaml

from safetrajai.paths import PROJECT_ROOT

_spec = importlib.util.spec_from_file_location(
    "eval_finetune", PROJECT_ROOT / "document" / "detection" / "scripts" / "train" / "eval_finetune.py")
eval_finetune = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(eval_finetune)


def test_tune_data_lists_the_tune_sequences_of_the_track_dataset(tmp_path: Path) -> None:
    dataset = tmp_path / "track"
    (dataset / "splits").mkdir(parents=True)
    (dataset / "splits" / "tune.txt").write_text("seq_a\nseq_b\n", encoding="utf-8")
    out = eval_finetune.write_tune_data(tmp_path / "tune.yaml", dataset)
    data = yaml.safe_load(out.read_text(encoding="utf-8"))
    assert data["val"] == [str(dataset / "sources" / "annotations" / seq / "images") for seq in ("seq_a", "seq_b")]
    assert len(data["names"]) == 6


def test_tune_data_of_the_real_dataset_points_at_existing_folders(tmp_path: Path) -> None:
    out = eval_finetune.write_tune_data(tmp_path / "tune.yaml")
    assert all(Path(path).is_dir() for path in yaml.safe_load(out.read_text(encoding="utf-8"))["val"])
