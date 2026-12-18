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
def test_two_arms_reach_the_real_converter(monkeypatch, tmp_path):
    """--arms/--grippers end to end: per arm its joints then its normalized grip, in --arms order."""
    import json

    import numpy as np
    import pyarrow.parquet as pq
    import viam_sequence_to_lerobot.convert as conv
    from model import cloud

    monkeypatch.setattr(conv, "gripper_value", conv.gripper_value)  # undo the wrap after the test
    export = build_export(tmp_path, ["cam"], n_sequences=2, gripper=["g1", "g2"], leader=True)
    files = [f"--{k}={v}" for k, v in local_files(export).items()]
    args = parse_args([*files, "--model_output_directory=o", "--arms='follower-arm leader-arm'", "--cameras=cam",
                       "--grippers='g1 g2'", "--gripper_open=100", "--gripper_closed=0", "--image_size=64",
                       "--workers=1"])
    args.vcodec = cloud.choose_vcodec("auto")
    training.convert(args, export, tmp_path / "ds")
    info = json.loads((tmp_path / "ds" / "meta" / "info.json").read_text())
    names = info["features"]["observation.state"]["names"]
    assert names == ([f"follower-arm.joint_{j}" for j in range(6)] + ["g1.position"]
                     + [f"leader-arm.joint_{j}" for j in range(6)] + ["g2.position"])
    table = pq.read_table(next((tmp_path / "ds" / "data").rglob("*.parquet")))
    for column in ("observation.state", "action"):
        rows = np.array(table.column(column).to_pylist())
        assert rows.shape[1] == 14, column
        # Both grips read the tick, normalized to 1 - tick/100; the follower's joint_0 is the tick.
        for grip in (6, 13):
            np.testing.assert_allclose(rows[:, grip], 1 - rows[:, 0] / 100, atol=1e-6, err_msg=column)


def test_convert_passes_every_arm(monkeypatch, tmp_path):
    import viam_sequence_to_lerobot.convert as conv

    seen = []
    monkeypatch.setattr(conv, "convert", seen.append)
    args = parse_args(["--binary_data_file=b", "--tabular_data_file=t", "--sequences_file=s",
                       "--model_output_directory=o", "--arms='l r'", "--cameras=c"])
    training.convert(args, tmp_path / "export", tmp_path / "ds")
    assert seen[0].arm_components == ("l", "r")


@pytest.mark.parametrize("extra, expected", [
    ([], {"image_size": None, "image_pad": False}),
    (["--policy=groot"], {"image_size": 224, "image_pad": True}),
    (["--policy=groot", "--image_size=256"], {"image_size": 256, "image_pad": True}),
    (["--policy=xvla"], {"image_size": None, "image_pad": False}),  # X-VLA pads inside the model
])
def test_groot_pads_every_camera_to_one_square(monkeypatch, tmp_path, extra, expected):
    import viam_sequence_to_lerobot.convert as conv

    seen = []
    monkeypatch.setattr(conv, "convert", seen.append)
    args = parse_args(["--binary_data_file=b", "--tabular_data_file=t", "--sequences_file=s",
                       "--model_output_directory=o", "--arms=a", "--cameras=c", *extra])
    training.convert(args, tmp_path / "export", tmp_path / "ds")
    assert {k: getattr(seen[0], k) for k in expected} == expected


@pytest.mark.parametrize("policy, offline", [("act", False), ("groot", True)])
def test_only_the_groot_child_runs_hugging_face_offline(policy, offline):
    assert (training.child_env(policy).get("HF_HUB_OFFLINE") == "1") is offline


def test_groot_fetches_a_hub_base_before_the_offline_child(monkeypatch, tmp_path):
    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda repo: f"/cache/{repo}")
    assert training.local_base("me/my-groot", "groot") == "/cache/me/my-groot"
    assert training.local_base(str(tmp_path), "groot") == str(tmp_path), "a local base stays"
    assert training.local_base("me/my-act", "act") == "me/my-act", "online children fetch their own"
    assert training.local_base(None, "groot") is None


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
                                         ("pi05", "LEROBOT_TEST_PI05"), ("groot", "LEROBOT_TEST_GROOT")])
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


@pytest.mark.lerobot
def test_groot_prefetches_raw_weights_before_offline_launch(monkeypatch, tmp_path):
    import huggingface_hub

    fetched = []
    monkeypatch.setattr(huggingface_hub, "snapshot_download", fetched.append)
    base = [*DATA, "--policy=groot"]
    training.check_checkpoint(parse_args(base))
    training.check_checkpoint(parse_args([*base, "--extra=--policy.base_model_path=org/custom"]))
    training.check_checkpoint(parse_args([*base, f"--extra=--policy.base_model_path={tmp_path}"]))
    assert fetched == ["nvidia/GR00T-N1.7-3B", "org/custom"]


@pytest.mark.lerobot
@pytest.mark.parametrize("target", ["velocity", "relative_pose"])
def test_g2_delegates_layout_and_padding_to_converter(monkeypatch, tmp_path, target):
    import viam_sequence_to_lerobot.convert as conv

    seen = []
    monkeypatch.setattr(conv, "convert", seen.append)
    args = parse_args([*DATA, "--input_layout=g2", "--arms=left right", "--grippers=L R", "--cameras=mouth lw rw",
                       "--policy=pi05", f"--base_target={target}"])
    training.convert(args, tmp_path / "export", tmp_path / "ds")
    layout = seen[0].layout
    assert layout.cameras == {"head": "mouth", "left_wrist": "lw", "right_wrist": "rw"}
    assert len(layout.names("observation.state")) == 26
    assert layout.names("observation.state")[7:9] == ["left_gripper.pos", "right_arm.joint1"]
    if target == "relative_pose":
        assert layout.names("action")[24:] == ["base.dx", "base.dy", "base.dyaw"]
        assert layout.names("base_origin") == ["x", "y", "yaw"]
    else:
        assert layout.names("action") == layout.names("observation.state")
        assert not layout.extra
    assert seen[0].tolerance_s == .15
    assert seen[0].image_size == 224 and seen[0].image_pad


@pytest.mark.lerobot
def test_g2_preset_maps_simulator_readings_to_controller_units():
    from types import SimpleNamespace

    from model.g2 import capture_layout

    args = parse_args([*DATA, "--input_layout=g2", "--arms=left right", "--grippers=L R",
                       "--cameras=mouth lw rw", "--policy=pi05", "--base_target=relative_pose"])
    layout = capture_layout(args)

    def read(field, payload):
        return field.read([SimpleNamespace(payload=payload)])[0].tolist()

    assert read(layout.state[0], {"positions": {"values": [180] * 7}}) == pytest.approx([math.pi] * 7)
    assert read(layout.state[1], {"meta": {"jaw": -.45, "closed": -.9}}) == [.5]
    assert read(layout.state[3], {"meta": {"jaw": -1, "closed": -.9}}) == [1.]
    assert read(layout.state[-2], {"linear_velocity": {"y": .2}}) == [.2]
    assert read(layout.state[-1], {"angular_velocity": {"z": 90}}) == pytest.approx([math.pi / 2])
    pose = {"docommand_output": {"pose": {"x": -200, "y": 500, "theta": -90}}}
    for fields in (layout.action[-3:], layout.extra["base_origin"]):
        assert [read(f, pose)[0] for f in fields] == pytest.approx([.5, .2, -math.pi / 2])
