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


def test_without_a_run_id_the_run_folder_and_name_are_the_old_ones():
    model = bench.BENCH_MODELS["yolo12n_smoke"]
    assert bench.run_folder(model) == "yolo12n_smoke"
    assert bench.run_name(model) == "bench/yolo12n_smoke"


def test_a_run_id_is_appended_to_the_model_name_in_folder_and_name():
    model = bench.BENCH_MODELS["yolo12n_smoke"]
    assert bench.run_folder(model, "v3_s0") == "yolo12n_smoke__v3_s0"
    assert bench.run_name(model, "v3_s0") == "bench/yolo12n_smoke__v3_s0"


def test_train_command_uses_the_run_id_in_the_ultralytics_name(tmp_path: Path):
    model = bench.BENCH_MODELS["yolo12n_smoke"]
    command = bench.train_command(model, export="v3.0.0", train_list=tmp_path / "list.txt", imgsz=640,
                                  weights=tmp_path / "yolo12n.pt", run_id="v3_s0")
    assert command[command.index("--name") + 1] == "bench/yolo12n_smoke__v3_s0"


@pytest.mark.parametrize("run_id", ["", "a/b", "../x", " x", "x y", ".hidden", "x\n"])
def test_unsafe_run_ids_are_refused(run_id: str):
    with pytest.raises(ValueError, match="run id"):
        bench.run_folder(bench.BENCH_MODELS["yolo12n_smoke"], run_id)


def test_a_run_folder_with_a_finished_record_is_refused(tmp_path: Path):
    (tmp_path / "bench_record.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="already"):
        bench.refuse_finished_run(tmp_path)


def test_an_unfinished_or_missing_run_folder_is_not_refused(tmp_path: Path):
    bench.refuse_finished_run(tmp_path / "missing")
    (tmp_path / "interrupted").mkdir()
    (tmp_path / "interrupted" / "train_record.json").write_text("{}", encoding="utf-8")
    bench.refuse_finished_run(tmp_path / "interrupted")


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


def test_train_seconds_add_the_last_time_of_every_launch_of_a_resumed_run():
    csv_text = "epoch,time,loss\n1,10.0,1\n2,20.0,1\n3,30.0,1\n4,5.0,1\n5,15.0,1\n"
    assert bench.train_seconds_from_results(csv_text) == pytest.approx(45.0)


def test_train_seconds_tolerate_padded_headers_and_one_launch():
    assert bench.train_seconds_from_results("     epoch,      time\n1,12.5\n2,25.0\n") == pytest.approx(25.0)


@pytest.mark.parametrize("csv_text", ["", "epoch,time\n", "epoch,loss\n1,0.5\n"])
def test_train_seconds_are_none_when_the_time_cannot_be_read(csv_text: str):
    assert bench.train_seconds_from_results(csv_text) is None


def test_gpu_name_is_the_first_line_of_nvidia_smi_and_unknown_when_it_fails(monkeypatch: pytest.MonkeyPatch):
    class Done:
        stdout = "NVIDIA GeForce RTX 5090\n"

    monkeypatch.setattr(bench.subprocess, "run", lambda *a, **k: Done())
    assert bench.gpu_name() == "NVIDIA GeForce RTX 5090"

    def fail(*a, **k):
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(bench.subprocess, "run", fail)
    assert bench.gpu_name() == "unknown"


def test_run_fields_mark_every_missing_value_as_unknown():
    fields = bench.run_fields(run_id="v3_s0", export="v3.0.0", train_list_sha256="ab", seed=0, imgsz=640, batch=16,
                              gpu="unknown", train_seconds=None, launches=None)
    assert fields == {"run_id": "v3_s0", "export": "v3.0.0", "train_list_sha256": "ab", "seed": 0, "imgsz": 640,
                      "batch": 16, "gpu": "unknown", "train_seconds": "unknown", "launches": "unknown",
                      "restarts_from_scratch": "unknown"}


def test_run_fields_keep_the_launch_counts_of_the_training_loop():
    fields = bench.run_fields(run_id=None, export="v3.0.0", train_list_sha256="ab", seed=1, imgsz=640, batch=8,
                              gpu="g", train_seconds=100.0,
                              launches={"launches": 3, "restarts_from_scratch": 1, "recovered": False})
    assert fields["run_id"] is None
    assert fields["launches"] == 3 and fields["restarts_from_scratch"] == 1 and fields["train_seconds"] == 100.0


def test_the_record_gets_a_run_block_only_when_one_is_given(tmp_path: Path):
    model = bench.BENCH_MODELS["yolo12n_smoke"]
    common = dict(packages={"ultralytics": "8.4.253"}, weights_source="s", weights_sha256="ab",
                  trained_weights_sha256="cd", parameters=1, latency_ms={"total": 1.0}, eval_json=tmp_path / "e.json",
                  export="v2.1.0")
    assert "run" not in bench.build_record(model, **common)
    assert bench.build_record(model, **common, run={"seed": 0})["run"] == {"seed": 0}


def test_run_model_writes_the_run_block_in_the_run_id_folder_and_refuses_a_second_run(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import argparse
    import json
    from types import SimpleNamespace

    weights = tmp_path / "start.pt"
    weights.write_bytes(b"start")
    train_list = tmp_path / "list.txt"
    train_list.write_text("a.jpg\nb.jpg\n", encoding="utf-8")
    runs = tmp_path / "bench"

    def train_until_done(launch, run_dir, epochs, discard):
        (run_dir / "weights").mkdir(parents=True)
        (run_dir / "weights" / "last.pt").write_bytes(b"trained")
        (run_dir / "results.csv").write_text("epoch,time\n1,10\n2,20\n3,5\n", encoding="utf-8")
        return {"launches": 2, "restarts_from_scratch": 0, "recovered": False}

    fake_refine = SimpleNamespace(wait_for_gpu=lambda: None, train_until_done=train_until_done)
    measurement = {"packages": {"ultralytics": "8.4.253"}, "parameters": 7,
                   "speeds": [{"preprocess": 1.0, "inference": 2.0, "postprocess": 3.0}]}

    def fake_run(command, **kwargs):
        return SimpleNamespace(stdout=json.dumps(measurement) + "\n") if "measure" in command else None

    monkeypatch.setattr(bench, "BENCH_RUNS", runs)
    monkeypatch.setattr(bench, "load_refine_round", lambda: fake_refine)
    monkeypatch.setattr(bench, "fetch_weights", lambda model: (weights, "src"))
    monkeypatch.setattr(bench, "check_start_weights", lambda model, path: None)
    monkeypatch.setattr(bench, "version_root", lambda export: tmp_path / export)
    monkeypatch.setattr(bench, "gpu_name", lambda: "Test GPU")
    monkeypatch.setattr(bench.subprocess, "run", fake_run)
    args = argparse.Namespace(model="yolo12n_smoke", export="v3.0.0", train_list=train_list, imgsz=640, batch=16,
                              seed=0, run_id="t1")

    bench.run_model(args)

    record = json.loads((runs / "yolo12n_smoke__t1" / "bench_record.json").read_text(encoding="utf-8"))
    assert record["run"] == {"run_id": "t1", "export": "v3.0.0", "train_list_sha256": bench.sha256_of(train_list),
                             "seed": 0, "imgsz": 640, "batch": 16, "gpu": "Test GPU", "train_seconds": 25.0,
                             "launches": 2, "restarts_from_scratch": 0}
    assert not (runs / "yolo12n_smoke").exists()
    with pytest.raises(SystemExit, match="already"):
        bench.run_model(args)


def _export_with_frames(root: Path, human: list[str], automatic: list[str]) -> Path:
    import json

    (root / "images" / "train").mkdir(parents=True)
    for stem in human + automatic:
        (root / "images" / "train" / f"{stem}.jpg").write_bytes(b"x")
    (root / "manifest.json").write_text(json.dumps({"replaced_stems": human}), encoding="utf-8")
    return root


def test_the_train_list_repeats_human_frames_and_keeps_every_other_frame(tmp_path: Path):
    export = _export_with_frames(tmp_path / "v", human=["h1", "h2"], automatic=["a1", "a2", "a3"])
    out = tmp_path / "lists" / "list.txt"
    summary = bench.write_train_list(export, out, human_repeat=3, auto_ratio=1.0, seed=0)
    lines = out.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2 * 3 + 3 == summary["lines"]
    assert lines.count(str((export / "images" / "train" / "h1.jpg").resolve())) == 3
    assert summary["sha256"] == bench.sha256_of(out) and summary["unique_images"] == 5


def test_a_train_list_with_an_evaluation_camera_frame_is_refused_and_not_written(tmp_path: Path):
    export = _export_with_frames(tmp_path / "v", human=["h1"], automatic=["C000025_20251209_0001", "a1"])
    out = tmp_path / "list.txt"
    with pytest.raises(ValueError, match="evaluation camera"):
        bench.write_train_list(export, out, human_repeat=3, auto_ratio=1.0, seed=0)
    assert not out.exists()


def test_an_existing_train_list_is_never_overwritten(tmp_path: Path):
    export = _export_with_frames(tmp_path / "v", human=["h1"], automatic=["a1"])
    out = tmp_path / "list.txt"
    out.write_text("keep\n", encoding="utf-8")
    with pytest.raises(FileExistsError):
        bench.write_train_list(export, out, human_repeat=3, auto_ratio=1.0, seed=0)
    assert out.read_text(encoding="utf-8") == "keep\n"


def test_the_train_list_command_defaults_match_the_agreed_training_recipe(tmp_path: Path):
    args = bench.build_parser().parse_args(["train-list", "--export", "v3.0.0", "--out", str(tmp_path / "l.txt")])
    assert (args.human_repeat, args.auto_ratio, args.seed) == (3, 1.0, 0)


def test_no_model_starts_from_a_project_checkpoint():
    for model in bench.BENCH_MODELS.values():
        assert not hasattr(model, "local_weights")


def test_a_start_checkpoint_must_have_the_80_coco_classes(tmp_path: Path):
    bench.require_coco_classes(80, tmp_path / "yolo12x.pt")
    with pytest.raises(ValueError, match="6"):
        bench.require_coco_classes(6, tmp_path / "yolo11x.pt")
