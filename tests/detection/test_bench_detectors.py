import hashlib
import importlib.util
import sys
from pathlib import Path

import pytest

from safetrajai.paths import PROJECT_ROOT

_spec = importlib.util.spec_from_file_location(
    "bench_detectors", PROJECT_ROOT / "document" / "detection" / "scripts" / "train" / "bench_detectors.py")
bench = importlib.util.module_from_spec(_spec)
sys.modules["bench_detectors"] = bench
_spec.loader.exec_module(bench)


def test_every_model_runs_in_a_known_environment_and_never_in_track_eval():
    assert bench.BENCH_MODELS
    for model in bench.BENCH_MODELS.values():
        assert model.env in bench.ENVIRONMENTS
        assert model.env != "track_eval"


def test_yolov13_has_its_own_environment_and_the_rest_share_det_bench():
    assert bench.BENCH_MODELS["yolov13x"].env == "det_bench_v13"
    for name in ("yolo11x_coco", "yolo12x", "yolo26x", "rtdetr_x", "yolo12n_smoke"):
        assert bench.BENCH_MODELS[name].env == "det_bench"


def test_coco_models_train_100_epochs_without_freezing_and_the_smoke_model_one_epoch():
    for name in ("yolo11x_coco", "yolo12x", "yolo26x", "rtdetr_x", "yolov13x"):
        assert bench.BENCH_MODELS[name].epochs == 100
        assert bench.BENCH_MODELS[name].freeze is None
    assert bench.BENCH_MODELS["yolo12n_smoke"].epochs == 1


def test_environment_python_lives_under_the_conda_envs_folder():
    path = bench.environment_python("det_bench")
    assert path.name == "python" and path.parent.parent.name == "det_bench"


def test_unknown_environment_is_refused():
    with pytest.raises(KeyError):
        bench.environment_python("track_eval_copy")


def test_train_command_uses_the_shared_training_script_and_the_models_environment(tmp_path: Path):
    model = bench.BENCH_MODELS["yolo12n_smoke"]
    command = bench.train_command(model, export="v2.1.0", train_list=tmp_path / "list.txt", imgsz=640,
                                  weights=tmp_path / "yolo12n.pt")
    assert command[0] == str(bench.environment_python("det_bench"))
    assert command[1].endswith("document/detection/scripts/train/train_finetune.py")
    assert command[command.index("--export") + 1] == "v2.1.0"
    assert command[command.index("--name") + 1] == "bench/yolo12n_smoke"
    assert command[command.index("--epochs") + 1] == "1"
    assert command[command.index("--train-list") + 1] == str(tmp_path / "list.txt")
    assert command[command.index("--weights") + 1] == str(tmp_path / "yolo12n.pt")
    assert command[command.index("--patience") + 1] == "0"
    assert "--freeze" not in command and "--freeze-bn" not in command


def test_eval_command_runs_the_three_sets_in_the_models_environment(tmp_path: Path):
    model = bench.BENCH_MODELS["yolov13x"]
    command = bench.eval_command(model, weights=tmp_path / "last.pt", out=tmp_path / "eval.json", imgsz=640)
    assert command[0] == str(bench.environment_python("det_bench_v13"))
    assert command[1].endswith("document/detection/scripts/train/eval_finetune.py")
    sets_at = command.index("--sets")
    assert command[sets_at + 1:sets_at + 4] == ["tune", "refine_val", "fair_val"]
    assert command[command.index("--imgsz") + 1] == "640"
    assert command[-1] == f"yolov13x={tmp_path / 'last.pt'}"


def test_sha256_is_the_hash_of_the_file_itself(tmp_path: Path):
    weights = tmp_path / "w.pt"
    weights.write_bytes(b"weights")
    assert bench.sha256_of(weights) == hashlib.sha256(b"weights").hexdigest()


def test_mean_latency_adds_preprocess_inference_and_nms_per_image():
    speeds = [{"preprocess": 1.0, "inference": 10.0, "postprocess": 2.0},
              {"preprocess": 3.0, "inference": 14.0, "postprocess": 4.0}]
    result = bench.mean_latency_ms(speeds)
    assert result == {"preprocess": 2.0, "inference": 12.0, "postprocess": 3.0, "total": 17.0}


def test_mean_latency_needs_measurements():
    with pytest.raises(ValueError):
        bench.mean_latency_ms([])


def test_record_keeps_versions_source_and_measurements_together(tmp_path: Path):
    model = bench.BENCH_MODELS["yolo12n_smoke"]
    record = bench.build_record(model, packages={"ultralytics": "8.4.253", "torch": "2.7.1+cu128"},
                                weights_source="https://example.invalid/yolo12n.pt", weights_sha256="ab",
                                trained_weights_sha256="cd", parameters=2_600_000,
                                latency_ms={"total": 9.0}, eval_json=tmp_path / "eval.json", export="v2.1.0")
    assert record["model"] == "yolo12n_smoke" and record["environment"] == "det_bench"
    assert record["packages"]["ultralytics"] == "8.4.253"
    assert record["weights"] == {"source": "https://example.invalid/yolo12n.pt", "sha256": "ab",
                                 "trained_sha256": "cd"}
    assert record["parameters"] == 2_600_000 and record["latency_ms"] == {"total": 9.0}
    assert record["epochs"] == 1 and record["export"] == "v2.1.0"


def test_no_model_starts_from_a_project_checkpoint():
    for model in bench.BENCH_MODELS.values():
        assert not hasattr(model, "local_weights")


def test_a_start_checkpoint_must_have_the_80_coco_classes(tmp_path: Path):
    bench.require_coco_classes(80, tmp_path / "yolo12x.pt")
    with pytest.raises(ValueError, match="6"):
        bench.require_coco_classes(6, tmp_path / "yolo11x.pt")
