import json
import math
import os
import sys
import time

import pytest

from export_fixture import build_export, local_files
from model import training
from model.earlystop import watch
from model.args import parse_args

DATA = ["--binary_data_file=b", "--tabular_data_file=t", "--sequences_file=s", "--model_output_directory=o",
        "--arm=follower-arm", "--cameras=cam"]
TINY_ACT = ("--policy.device=cpu --policy.pretrained_backbone_weights=null --policy.dim_model=64 "
            "--policy.n_encoder_layers=1 --policy.chunk_size=10 --policy.n_action_steps=10 --num_workers=0")


def checkpoint(tmp_path, **config):
    (tmp_path / "config.json").write_text(json.dumps(config))
    return str(tmp_path)


def test_launch_cmd():
    assert training.launch_cmd(1) == [sys.executable, "-m", "model.launch"]
    assert training.launch_cmd(2) == ["accelerate", "launch", "--num_processes=2", "-m", "model.launch"]


def test_check_checkpoint_rejects_type_mismatch(tmp_path):
    args = parse_args([*DATA, "--policy=smolvla", f"--pretrained={checkpoint(tmp_path, type='pi0', chunk_size=50)}"])
    with pytest.raises(SystemExit, match="pi0 checkpoint"):
        training.check_checkpoint(args)


def test_check_checkpoint_rejects_oversized_n_action_steps(tmp_path):
    args = parse_args([*DATA, "--policy=smolvla", f"--pretrained={checkpoint(tmp_path, type='smolvla', chunk_size=50)}",
                       "--extra=--policy.n_action_steps=60"])
    with pytest.raises(SystemExit, match="exceeds"):
        training.check_checkpoint(args)


def test_check_checkpoint_accepts_matching_base(tmp_path):
    args = parse_args([*DATA, "--policy=smolvla", f"--pretrained={checkpoint(tmp_path, type='smolvla', chunk_size=50)}",
                       "--extra=--policy.n_action_steps=50"])
    training.check_checkpoint(args)


def test_check_checkpoint_honors_extra_chunk_size(tmp_path):
    args = parse_args([*DATA, "--policy=smolvla", f"--pretrained={checkpoint(tmp_path, type='smolvla', chunk_size=50)}",
                       "--extra=--policy.chunk_size=100 --policy.n_action_steps=100"])
    training.check_checkpoint(args)


def test_check_checkpoint_without_base_is_a_noop():
    training.check_checkpoint(parse_args([*DATA, "--policy=act"]))  # would raise if it tried to read a base


def test_gripper_normalization_matches_vla_controller():
    f = training.gripper_normalizer(open_value=100.0, closed_value=0.0)
    assert f(100.0) == 0.0 and f(0.0) == 1.0 and f(25.0) == 0.75
    g = training.gripper_normalizer(open_value=0.7, closed_value=31.1)  # arbitrary endpoints
    assert g(0.7) == 0.0 and abs(g(31.1) - 1.0) < 1e-12
    assert f(120.0) == 0.0 and f(-5.0) == 1.0  # clamped like the controller


def test_install_gripper_normalizer_wraps_the_converter_global(monkeypatch):
    import sys, types
    conv = types.ModuleType("viam_sequence_to_lerobot.convert")
    conv.gripper_value = lambda payload, key: payload[key]
    monkeypatch.setitem(sys.modules, "viam_sequence_to_lerobot", types.ModuleType("viam_sequence_to_lerobot"))
    monkeypatch.setitem(sys.modules, "viam_sequence_to_lerobot.convert", conv)
    sys.modules["viam_sequence_to_lerobot"].convert = conv
    training.install_gripper_normalizer(100.0, 0.0)
    assert conv.gripper_value({"position": 25.0}, "position") == 0.75


def test_no_convertible_episodes_hint(monkeypatch, tmp_path):
    export = build_export(tmp_path, ["cam"], n_sequences=1)
    monkeypatch.setattr(training, "convert", lambda *a: (_ for _ in ()).throw(ValueError("No convertible episodes found ...")))
    monkeypatch.setattr(training.cloud, "gpu_count_and_diagnostics", lambda: 0)
    files = [f"--{k}={v}" for k, v in local_files(export).items() if k != "model_output_directory"]
    with pytest.raises(SystemExit, match="binary_data/"):
        training.main([*files, f"--model_output_directory={tmp_path / 'out'}", "--arm=follower-arm", "--cameras=cam"])


FAKE_TRAIN = """
import json, os, sys, time
sc = json.loads(os.environ["FAKE_SCENARIO"])
run = next(a.split("=", 1)[1] for a in sys.argv if a.startswith("--output_dir="))
ck = os.path.join(run, "checkpoints"); os.makedirs(ck)
for step, loss in sc["evals"]:  # eval first, then save, as lerobot does
    with open(os.environ["VIAM_METRICS_PATH"], "a") as f:
        f.write(json.dumps({"step": step, "mode": "eval", "eval_loss": loss}) + "\\n")
    if step in sc["saves"]:
        d = os.path.join(ck, "%06d" % step)
        os.makedirs(d + "/pretrained_model"); os.makedirs(d + "/training_state")
        open(d + "/pretrained_model/model.safetensors", "w").write(str(step))
        os.symlink("%06d" % step, ck + "/last.tmp"); os.replace(ck + "/last.tmp", ck + "/last")
    time.sleep(0.2)
if sc["hang"]:
    time.sleep(60)
"""


def run_fake_train(monkeypatch, tmp_path, scenario, *flags):
    from types import SimpleNamespace

    def fake_convert(args, export_dir, dataset_root):
        (dataset_root / "meta").mkdir(parents=True)
        (dataset_root / "meta" / "info.json").write_text("{}")
        return SimpleNamespace(episodes_written=1, frames_written=1, skipped=[], tasks_written={"t"})

    monkeypatch.setenv("FAKE_SCENARIO", json.dumps(scenario))
    monkeypatch.setattr(training, "convert", fake_convert)
    monkeypatch.setattr(training, "launch_cmd", lambda gpus: [sys.executable, "-c", FAKE_TRAIN])
    monkeypatch.setattr(training, "watch", lambda *a, **k: watch(*a, **{**k, "poll": 0.05, "grace": 5}))
    monkeypatch.setattr(training, "versions", lambda: {})
    monkeypatch.setattr(training.cloud, "gpu_count_and_diagnostics", lambda: 0)
    monkeypatch.setattr(training.cloud, "check_components", lambda a: None)
    monkeypatch.setattr(training.cloud, "resolve_export_dir", lambda a, w: w)
    out = tmp_path / "out"
    training.main([*DATA[:3], f"--model_output_directory={out}", "--arm=follower-arm", "--cameras=cam", *flags])
    return out, json.loads((out / "train_metadata.json").read_text())


def test_main_stops_early_and_falls_back_when_the_best_step_has_no_save(monkeypatch, tmp_path):
    # best eval is step 30 but only steps 20 and 40 were saved: package 40, the lowest loss with a save
    out, meta = run_fake_train(
        monkeypatch, tmp_path,
        {"evals": [[10, 1.0], [20, 0.9], [30, 0.5], [40, 0.8], [50, 0.9]], "saves": [20, 40], "hang": True},
        "--early_stop_patience=2")
    assert (out / "model.safetensors").read_text() == "40"
    assert (meta["checkpoint"], meta["packaged_step"], meta["best_eval_step"]) == ("best", 40, 30)
    assert (meta["stopped_early"], meta["stop_step"], meta["early_stop_patience"]) == (True, 50, 2)
    assert "step 30" in meta["checkpoint_note"]


def test_main_packages_the_best_checkpoint_of_a_finished_run(monkeypatch, tmp_path):
    out, meta = run_fake_train(
        monkeypatch, tmp_path,
        {"evals": [[10, 1.0], [20, 0.5], [30, 0.7]], "saves": [10, 20, 30], "hang": False})
    assert (out / "model.safetensors").read_text() == "20"
    assert (meta["packaged_step"], meta["best_eval_step"], meta["stopped_early"], meta["stop_step"]) == (20, 20, False, None)
    assert meta["checkpoint_note"] is None


def test_main_checkpoint_last_packages_the_final_step(monkeypatch, tmp_path):
    out, meta = run_fake_train(
        monkeypatch, tmp_path,
        {"evals": [[10, 0.5], [20, 0.7]], "saves": [10, 20], "hang": False}, "--checkpoint=last")
    assert (out / "model.safetensors").read_text() == "20"
    assert (meta["checkpoint"], meta["packaged_step"], meta["best_eval_step"]) == ("last", 20, 10)


def test_main_without_a_finite_eval_loss_packages_last_and_says_so(monkeypatch, tmp_path):
    out, meta = run_fake_train(
        monkeypatch, tmp_path,
        {"evals": [[10, float("nan")], [20, float("nan")]], "saves": [10, 20], "hang": False})
    assert (out / "model.safetensors").read_text() == "20"
    assert (meta["checkpoint"], meta["best_eval_step"]) == ("last", None)
    assert "no finite eval_loss" in meta["checkpoint_note"]


@pytest.mark.lerobot
def test_gripper_normalization_reaches_the_real_converter(monkeypatch, tmp_path):
    """Guards the wrap: a converter bump that inlines or re-imports gripper_value would train raw values silently."""
    import numpy as np
    import pyarrow.parquet as pq
    import viam_sequence_to_lerobot.convert as conv
    from model import cloud

    monkeypatch.setattr(conv, "gripper_value", conv.gripper_value)  # undo the wrap after the test
    export = build_export(tmp_path, ["cam"], n_sequences=2, gripper="g")
    files = [f"--{k}={v}" for k, v in local_files(export).items()]
    args = parse_args([*files, "--model_output_directory=o", "--arm=follower-arm", "--cameras=cam", "--grippers=g",
                       "--gripper_open=100", "--gripper_closed=0", "--image_size=64", "--workers=1"])
    args.vcodec = cloud.choose_vcodec("auto")
    training.convert(args, export, tmp_path / "ds")
    table = pq.read_table(next((tmp_path / "ds" / "data").rglob("*.parquet")))
    for column in ("observation.state", "action"):
        rows = np.array(table.column(column).to_pylist())
        # The fixture's raw gripper reading equals joint_0 (the tick), so normalized = 1 - joint_0/100.
        np.testing.assert_allclose(rows[:, -1], 1 - rows[:, 0] / 100, atol=1e-6, err_msg=column)


@pytest.mark.lerobot
def test_end_to_end_act(tmp_path):
    export = build_export(tmp_path, ["cam"], n_sequences=5)
    out = tmp_path / "out"
    files = [f"--{k}={v}" for k, v in local_files(export).items()]
    t0 = time.monotonic()
    training.main([*files, f"--model_output_directory={out}", "--arm=follower-arm", "--cameras=cam",
                   "--policy=act", "--steps=4", "--batch_size=2", "--image_size=64",
                   f"--extra='{TINY_ACT} --eval_steps=2 --log_freq=1'"])
    print(f"smoke runtime: {time.monotonic() - t0:.1f}s")
    for name in ("config.json", "model.safetensors", "meta/info.json", "model_metrics.json"):
        assert (out / name).is_file(), name
    metrics = json.loads((out / "model_metrics.json").read_text())
    assert "loss" in metrics and all(isinstance(v, list) and v for v in metrics.values())
    meta = json.loads((out / "train_metadata.json").read_text())
    assert math.isfinite(meta["final_loss"])
    assert meta["episodes"] == 5 and meta["policy"] == "act"
    assert meta["checkpoint"] == "best" and meta["packaged_step"] == meta["best_eval_step"] in (2, 4)
    assert meta["stopped_early"] is False and meta["stop_step"] is None and meta["early_stop_patience"] == 0
    assert "02655292c" in meta["versions"]["lerobot"]
    assert not any(p.is_symlink() for p in out.rglob("*"))
    assert not any("training_state" in p.parts for p in out.rglob("*"))


@pytest.mark.gpu
@pytest.mark.parametrize("policy, env", [("smolvla", "LEROBOT_TEST_SMOLVLA"), ("cosmos3_edge", "LEROBOT_TEST_COSMOS3"),
                                         ("pi05", "LEROBOT_TEST_PI05")])
def test_vla_smoke_on_gpu(tmp_path, policy, env):
    if not os.environ.get(env):
        pytest.skip(f"set {env}=1 (needs a CUDA GPU and a large checkpoint download)")
    export = build_export(tmp_path, ["cam"], n_sequences=5, tasks=["open the box"] * 5)
    out = tmp_path / "out"
    files = [f"--{k}={v}" for k, v in local_files(export).items()]
    training.main([*files, f"--model_output_directory={out}", "--arm=follower-arm", "--cameras=cam",
                   f"--policy={policy}", "--steps=2", "--batch_size=1", "--image_size=224",
                   "--extra='--policy.device=cuda --eval_steps=2 --log_freq=1 --save_freq=2 --num_workers=0'"])
    assert (out / "model.safetensors").is_file()
    if policy in ("pi05", "cosmos3_edge"):  # LoRA: the merged package keeps the tokenizer and is bf16
        assert (out / "tokenizer").is_dir() and not (out / "adapter_config.json").exists()
        assert json.loads((out / "config.json").read_text())["dtype"] == "bfloat16"
    assert math.isfinite(json.loads((out / "train_metadata.json").read_text())["final_loss"])


def test_main_records_conversion_counts_without_the_cache_off_gcs(monkeypatch, tmp_path):
    _, meta = run_fake_train(monkeypatch, tmp_path, {"evals": [[1, 1.0]], "saves": [1], "hang": False},
                             "--checkpoint=last")
    assert meta["dataset_cache"] == "off"
    assert (meta["episodes"], meta["frames"], meta["skipped_sequences"], meta["tasks"]) == (1, 1, 0, ["t"])


def cached_run(monkeypatch, tmp_path, *flags):
    """converted_dataset() for a /gcs output dir, with the bucket stubbed out; returns the cache prefix used."""
    from types import SimpleNamespace

    export = build_export(tmp_path, ["cam"], n_sequences=1)
    files = [f"--{k}={v}" for k, v in local_files(export).items()]
    args = parse_args([*files, "--model_output_directory=/gcs/viam-custom-training-org/org/m/v1/ts",
                       "--arm=follower-arm", "--cameras=cam", *flags])
    seen = {}

    def fake_fetch(bucket, prefix, dest, build, **kw):
        seen.update(bucket=bucket, prefix=prefix)
        dest.mkdir()  # as fetch_or_build does
        build(dest)
        return "built"

    def fake_build(a, work, dest):
        (dest / "dataset").mkdir()
        (dest / "conversion.json").write_text('{"episodes": 1}')

    monkeypatch.setattr(training.cache, "fetch_or_build", fake_fetch)
    monkeypatch.setattr(training.gcs, "client", lambda: SimpleNamespace(bucket=lambda name: name))
    monkeypatch.setattr(training, "build_dataset", fake_build)
    work = tmp_path / "work"
    work.mkdir()
    root, conversion, outcome = training.converted_dataset(args, work, {"viam-sequence-to-lerobot": "1"})
    assert root == work / "converted" / "dataset" and conversion == {"episodes": 1}
    return outcome, seen


def test_gcs_output_uses_the_org_bucket_cache_keyed_on_conversion_settings(monkeypatch, tmp_path):
    outcome, seen = cached_run(monkeypatch, tmp_path / "a")
    assert outcome == "built" and seen["bucket"] == "viam-custom-training-org"
    assert seen["prefix"].startswith("_cache/lerobot/")
    _, same = cached_run(monkeypatch, tmp_path / "b", "--workers=8")  # speed only
    _, other = cached_run(monkeypatch, tmp_path / "c", "--fps=5")
    assert same["prefix"] == seen["prefix"] != other["prefix"]


def test_no_dataset_cache_converts_in_the_job(monkeypatch, tmp_path):
    outcome, seen = cached_run(monkeypatch, tmp_path, "--no_dataset_cache=true")
    assert outcome == "off" and seen == {}
