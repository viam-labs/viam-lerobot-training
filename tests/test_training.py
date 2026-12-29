import json
import math
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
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


LABEL_ARGS = ["--labels=viam:org/blocks-labels@1", "--label_mode=language"]
NO_FIELD = "the installed converter lacks ConversionSummary.episode_frames"
def recorded(*lengths):
    """Episodes a, b, ... of these many frames, 0.1 s apart, as ConversionSummary.episode_frames records them."""
    return [(f"seq-{n}", (f"episode:{n}",), [1000.0 + i * 60 + t / 10 for t in range(length)])
            for i, (n, length) in enumerate(zip("abcdefgh", lengths))]


EPISODE_FRAMES = recorded(20, 20)


def label_package(root, episode_frames, *, paraphrases=True, skip=(), command_tasks=None, cut=2):
    """A labels package covering each episode with two subtasks, the second from frame `cut`.
    paraphrases: True, False (no file), "empty" (a file without rows) or (task, text) rows."""
    import pandas as pd

    spans = []
    for _, tags, ticks in episode_frames:
        [name] = [t for t in tags if t.startswith("episode:")]
        if name not in skip:
            spans += [(name, "subtask", "reach", ticks[0], ticks[cut]),
                      (name, "subtask", "grasp", ticks[cut], ticks[-1])]
    spans = pd.DataFrame(spans, columns=["episode", "kind", "text", "start_time", "end_time"]).assign(camera=None)
    for col in ("start_time", "end_time"):
        spans[col] = pd.to_datetime(spans[col], unit="s", utc=True).dt.round("us")
    root.mkdir(parents=True)
    if command_tasks is not None:
        (root / "command_tasks.json").write_text(json.dumps(command_tasks))
    spans.to_parquet(root / "sequence_annotations.parquet")
    if paraphrases:
        rows = {True: [("pick", "grab"), ("pick", "lift")], "empty": []}.get(paraphrases, paraphrases)
        pd.DataFrame(rows, columns=["task", "text"], dtype=str).to_parquet(root / "task_paraphrases.parquet")
    return root


def write_episode_meta(dataset_root, tasks, lengths):
    """The part of a LeRobot v3 dataset's episode metadata that the job reads."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = dataset_root / "meta" / "episodes" / "chunk-000" / "file-000.parquet"
    path.parent.mkdir(parents=True)
    pq.write_table(pa.table({"episode_index": list(range(len(lengths))), "tasks": [[t] for t in tasks[:len(lengths)]],
                             "length": lengths}), path)


def run_labelled(monkeypatch, tmp_path, *flags, events=None, skip=(), episode_frames=None, paraphrases=True,
                 tasks=("pick", "pick"), command_tasks=None, cut=2):
    """main() with a stubbed converter, registry and trainer; returns what each of them was asked to do."""
    import subprocess

    seen = {"events": [] if events is None else events}
    episode_frames = episode_frames or EPISODE_FRAMES

    def convert_stub(args, export_dir, dataset_root):
        seen["events"].append("convert")
        (dataset_root / "meta").mkdir(parents=True)
        (dataset_root / "meta" / "info.json").write_text("{}")
        write_episode_meta(dataset_root, tasks, [len(ticks) for _, _, ticks in episode_frames])
        return SimpleNamespace(episodes_written=2, frames_written=8, skipped=[], tasks_written=set(tasks),
                               episode_frames=episode_frames)

    def download(ref, dest):
        seen["events"].append(f"download {ref}")
        return label_package(dest / "pkg", episode_frames, skip=skip, paraphrases=paraphrases,
                             command_tasks=command_tasks, cut=cut)

    popen = subprocess.Popen

    def spy(cmd, **kw):
        seen["events"].append("train")
        seen["cmd"], seen["env"] = cmd, kw["env"]
        path = kw["env"].get("VIAM_PARAPHRASES")
        if path:  # the file only lasts as long as the run
            seen["paraphrases"] = path, json.loads(open(path).read())
        path = kw["env"].get("VIAM_COMMANDS")
        if path:
            seen["commands"] = dict(np.load(path))
        return popen(cmd, **kw)

    monkeypatch.delenv("VIAM_PARAPHRASES", raising=False)
    monkeypatch.delenv("VIAM_COMMANDS", raising=False)
    monkeypatch.setattr(training.subprocess, "Popen", spy)
    monkeypatch.setattr(training, "ensure_converter", lambda: seen["events"].append("ensure_converter"))
    monkeypatch.setattr(training, "download_package", download)
    monkeypatch.setenv("FAKE_SCENARIO", json.dumps({"evals": [[10, 1.0]], "saves": [10], "hang": False}))
    monkeypatch.setattr(training, "convert", convert_stub)
    monkeypatch.setattr(training, "launch_cmd", lambda gpus: [sys.executable, "-c", FAKE_TRAIN])
    monkeypatch.setattr(training, "watch", lambda *a, **k: watch(*a, **{**k, "poll": 0.05, "grace": 5}))
    monkeypatch.setattr(training, "versions", lambda: seen["events"].append("versions") or {})
    monkeypatch.setattr(training, "check_checkpoint", lambda a: None)  # would read the base from the Hub
    monkeypatch.setattr(training.cloud, "gpu_count_and_diagnostics", lambda: 0)
    monkeypatch.setattr(training.cloud, "check_components", lambda a: None)
    monkeypatch.setattr(training.cloud, "resolve_export_dir", lambda a, w: w)
    out = tmp_path / "out"
    training.main([*DATA[:3], f"--model_output_directory={out}", "--arm=follower-arm", "--cameras=cam", *flags])
    seen["meta"] = json.loads((out / "train_metadata.json").read_text())
    return seen


@pytest.mark.parametrize("flags", [["--state_noise_std=0.2"], ["--state_dropout=0.25"], []])
def test_state_perturbation_warns_that_it_does_nothing(monkeypatch, tmp_path, caplog, flags):
    run_labelled(monkeypatch, tmp_path, "--policy=act", *flags)
    warnings = [r.getMessage() for r in caplog.records
                if r.levelname == "WARNING" and "no effect" in r.getMessage()]
    assert len(warnings) == bool(flags)
    assert all("--state_noise_std" in w and "--state_dropout" in w for w in warnings)


def test_pi05_gets_the_paraphrase_swap(monkeypatch, tmp_path):
    seen = run_labelled(monkeypatch, tmp_path, "--policy=pi05", *LABEL_ARGS)
    path, words = seen["paraphrases"]
    assert os.path.isabs(path) and words == {"pick": ["pick", "grab", "lift"]}
    assert seen["meta"]["labels"] == {"package": "viam:org/blocks-labels@1", "paraphrases": {"pick": 2}}
    assert seen["events"] == ["ensure_converter", "versions", "download viam:org/blocks-labels@1", "convert",
                              "train"]


def test_without_labels_the_trainer_is_started_as_before(monkeypatch, tmp_path):
    seen = run_labelled(monkeypatch, tmp_path, "--policy=pi05")
    assert seen["events"] == ["versions", "convert", "train"]
    env = seen["env"]
    added = {"VIAM_METRICS_PATH", "PYTHONPATH", "VIAM_STATE_NOISE_STD", "VIAM_STATE_DROPOUT"}
    assert set(env) == set(os.environ) | added
    assert all(env[k] == os.environ[k] for k in set(os.environ) - added)
    flags = seen["cmd"][3:]
    run_dir = next(f.split("=", 1)[1] for f in flags if f.startswith("--output_dir="))
    args = parse_args([*DATA, "--policy=pi05"])
    assert flags == training.train_flags(args, dataset_root=os.path.join(os.path.dirname(run_dir), "dataset"),
                                         output_dir=run_dir) + training.cloud.shm_workers()
    assert seen["meta"]["labels"] is None


@pytest.mark.parametrize("policy", ["pi05", "pi0", "smolvla"])
def test_a_label_error_stops_before_the_trainer(monkeypatch, tmp_path, policy):
    events = []
    with pytest.raises(SystemExit, match="episode:b .*no labels"):
        run_labelled(monkeypatch, tmp_path, f"--policy={policy}", *LABEL_ARGS, events=events, skip=("episode:b",))
    assert events[-1] == "convert", "no trainer"


@pytest.mark.parametrize("policy", ["pi05", "pi0", "smolvla"])
@pytest.mark.parametrize("paraphrases", [False, "empty", (("pick", "pick"), ("place", "place"))],
                         ids=["no file", "no rows", "only the tasks"])
def test_labels_without_wordings_stop_the_job(monkeypatch, tmp_path, policy, paraphrases):
    events = []
    with pytest.raises(SystemExit, match="task_paraphrases.parquet has no rewording"):
        run_labelled(monkeypatch, tmp_path, f"--policy={policy}", *LABEL_ARGS, events=events, paraphrases=paraphrases)
    assert events[-1].startswith("download"), "no conversion"


def test_one_task_without_a_rewording_is_fine(monkeypatch, tmp_path):
    rows = (("pick", "pick"), ("place", "put it down"))
    seen = run_labelled(monkeypatch, tmp_path, "--policy=pi05", *LABEL_ARGS, paraphrases=rows)
    assert seen["events"][-1] == "train"


def test_the_applied_labels_are_logged(monkeypatch, tmp_path, caplog):
    caplog.set_level("INFO", logger="lerobot-training")
    run_labelled(monkeypatch, tmp_path, "--policy=pi05", *LABEL_ARGS)
    assert "labels: paraphrases per task {'pick': 2}" in caplog.messages


def test_bad_episode_tags_are_logged_before_conversion_and_do_not_stop(monkeypatch, tmp_path):
    import logging

    import pyarrow as pa
    import pyarrow.parquet as pq

    sequences = tmp_path / "sequences.parquet"
    pq.write_table(pa.table({"sequence_id": ["seq-a", "seq-x"], "tags": [["episode:a"], ["cmd:pick"]]}), sequences)
    events = []

    class Record(logging.Handler):
        def emit(self, record):
            if record.levelno == logging.WARNING and "episode:" in record.getMessage():
                events.append(record.getMessage())

    handler = Record()
    training.logger.addHandler(handler)
    try:
        run_labelled(monkeypatch, tmp_path, "--policy=pi05", *LABEL_ARGS, f"--sequences_file={sequences}",
                     events=events)
    finally:
        training.logger.removeHandler(handler)
    [warning] = [e for e in events if "seq-x" in e]
    assert events.index(warning) < events.index("convert") and events[-1] == "train"


def test_a_broken_package_stops_before_conversion(monkeypatch, tmp_path):
    def empty(ref, dest):
        dest.mkdir(exist_ok=True)
        return dest

    converted = []
    monkeypatch.setattr(training, "ensure_converter", lambda: None)
    monkeypatch.setattr(training, "versions", lambda: {})
    monkeypatch.setattr(training, "download_package", empty)
    monkeypatch.setattr(training, "check_checkpoint", lambda a: None)
    monkeypatch.setattr(training, "convert", lambda *a: converted.append(a))
    monkeypatch.setattr(training.cloud, "gpu_count_and_diagnostics", lambda: 0)
    monkeypatch.setattr(training.cloud, "check_components", lambda a: None)
    with pytest.raises(SystemExit, match="sequence_annotations.parquet"):
        training.main([*DATA[:3], f"--model_output_directory={tmp_path / 'out'}", "--arm=follower-arm",
                       "--cameras=cam", "--policy=pi05", *LABEL_ARGS])
    assert not converted


def test_the_preflight_reads_the_pinned_revision(monkeypatch):
    seen = []
    monkeypatch.setattr(training, "checkpoint_config", lambda *a: seen.append(a) or {"type": "smolvla"})
    training.check_checkpoint(parse_args([*DATA, "--policy=smolvla", "--extra=--policy.pretrained_revision=abc"]))
    assert seen == [("lerobot/smolvla_base", "abc")]


@pytest.mark.parametrize("has_field", [True, False])
def test_converter_is_installed_only_without_the_field(monkeypatch, has_field):
    calls, invalidated = [], []

    def run(cmd, **kw):
        calls.append(cmd)
        return SimpleNamespace(returncode=0, stdout=f"some import noise\n{has_field}\n", stderr="")

    monkeypatch.setattr(training.subprocess, "run", run)
    monkeypatch.setattr(training.importlib, "invalidate_caches", lambda: invalidated.append(True))
    training.ensure_converter()
    pip = [c for c in calls if "pip" in c]
    assert len(pip) == len(invalidated) == (0 if has_field else 1)
    if pip:
        assert pip[0][:5] == [sys.executable, "-m", "pip", "install", "--no-deps"]
        assert "viam-labs/viam-sequence-to-lerobot@fcb96ff" in pip[0][5]


@pytest.mark.parametrize("failing, msg", [("-c", "cannot import"), ("pip", "cannot install")])
def test_converter_install_failures_stop_the_job(monkeypatch, failing, msg):
    monkeypatch.setattr(training.subprocess, "run", lambda cmd, **kw: SimpleNamespace(
        returncode=int(failing in cmd), stdout="False\n", stderr="boom"))
    with pytest.raises(SystemExit, match=msg):
        training.ensure_converter()


@pytest.mark.lerobot
def test_converter_check_reads_the_real_class(monkeypatch):
    """On either converter; only pip is stubbed, so nothing is installed."""
    import subprocess

    from viam_sequence_to_lerobot.convert import ConversionSummary

    real, installs = subprocess.run, []

    def run(cmd, **kw):
        if "pip" in cmd:
            installs.append(cmd)
            return SimpleNamespace(returncode=0)
        return real(cmd, **kw)

    monkeypatch.setattr(training.subprocess, "run", run)
    training.ensure_converter()
    assert bool(installs) is ("episode_frames" not in ConversionSummary.__dataclass_fields__)


@pytest.mark.lerobot
def test_labels_reach_a_really_converted_dataset(monkeypatch, tmp_path):
    """The real converter and join; only the registry and the trainer are stubbed."""
    import subprocess

    from viam_sequence_to_lerobot.convert import ConversionSummary

    if "episode_frames" not in ConversionSummary.__dataclass_fields__:
        pytest.skip(NO_FIELD)
    export = build_export(tmp_path, ["cam"], tasks=["pick", "pick"], extra_tags=[["episode:a"], ["episode:b"]])
    from model import labels

    seen, popen, load = {}, subprocess.Popen, labels.load_package
    # The registry hands out the package before conversion; its ticks only exist afterwards, so swap the spans in.
    real_convert = training.convert

    def convert_then_label(args, export_dir, dataset_root):
        summary = real_convert(args, export_dir, dataset_root)
        spans.append(load(label_package(tmp_path / "labels", summary.episode_frames))[0])
        return summary

    spans, real_join = [], labels.join

    def spy(cmd, **kw):
        if any(str(f).startswith("--dataset.root=") for f in cmd):
            seen["env"] = kw["env"]
        return popen(cmd, **kw)

    monkeypatch.delenv("VIAM_PARAPHRASES", raising=False)
    monkeypatch.setattr(training.subprocess, "Popen", spy)
    monkeypatch.setattr(training, "ensure_converter", lambda: None)
    monkeypatch.setattr(training, "download_package",
                        lambda ref, dest: label_package(dest / "pkg", EPISODE_FRAMES))
    monkeypatch.setattr(labels, "join", lambda _, episode_frames: real_join(spans[0], episode_frames))
    monkeypatch.setattr(training, "convert", convert_then_label)
    monkeypatch.setenv("FAKE_SCENARIO", json.dumps({"evals": [[10, 1.0]], "saves": [10], "hang": False}))
    monkeypatch.setattr(training, "launch_cmd", lambda gpus: [sys.executable, "-c", FAKE_TRAIN])
    monkeypatch.setattr(training, "check_checkpoint", lambda a: None)
    monkeypatch.setattr(training.cloud, "gpu_count_and_diagnostics", lambda: 0)
    files = [f"--{k}={v}" for k, v in local_files(export).items()]
    out = tmp_path / "out"
    training.main([*files, f"--model_output_directory={out}", "--arm=follower-arm", "--cameras=cam",
                   "--workers=1", "--policy=pi05", *LABEL_ARGS,
                   "--extra='--policy.chunk_size=10 --policy.n_action_steps=10'"])
    meta = json.loads((out / "train_metadata.json").read_text())
    assert "VIAM_PARAPHRASES" in seen["env"]
    assert meta["labels"]["paraphrases"] == {"pick": 2}


def test_main_replaces_action_stats_after_conversion_and_before_the_trainer(monkeypatch, tmp_path):
    events = []
    monkeypatch.setattr(training.relative, "write_action_stats",
                        lambda root, flags: events.append("relative_stats") or seen_flags.extend(flags))
    seen_flags = []
    seen = run_labelled(monkeypatch, tmp_path, "--policy=pi05", *LABEL_ARGS, "--relative_actions=true",
                        events=events)
    assert events[-3:] == ["convert", "relative_stats", "train"]
    assert "--policy.use_relative_actions=true" in seen_flags and "--policy.chunk_size=20" in seen_flags
    assert seen["meta"]["relative_actions"] is True


def test_main_leaves_the_stats_alone_without_relative_actions(monkeypatch, tmp_path):
    monkeypatch.setattr(training.relative, "write_action_stats", lambda *a: pytest.fail("called"))
    seen = run_labelled(monkeypatch, tmp_path, "--policy=pi05", *LABEL_ARGS)
    assert seen["meta"]["relative_actions"] is False


def relative_base(tmp_path, enabled, policy="pi05"):
    """A base checkpoint whose saved preprocessor has the relative step on or off, or (None) no preprocessor."""
    base = tmp_path / "base"
    base.mkdir()
    checkpoint(base, type=policy, chunk_size=50)
    if enabled is not None:
        steps = [{"registry_name": "to_batch_processor", "config": {}},
                 {"registry_name": "relative_actions_processor", "config": {"enabled": enabled}}]
        (base / "policy_preprocessor.json").write_text(json.dumps({"steps": steps}))
    return str(base)


def named_by(how, base):
    return f"--pretrained={base}" if how == "pretrained" else f"--extra=--policy.pretrained_path={base}"


@pytest.mark.parametrize("how", ["pretrained", "extra"])
@pytest.mark.parametrize("policy", ["pi0", "pi05"])
def test_a_relative_base_needs_relative_actions(tmp_path, policy, how):
    base = relative_base(tmp_path, True, policy)
    args = parse_args([*DATA, f"--policy={policy}", named_by(how, base)])
    with pytest.raises(SystemExit, match="--relative_actions=true"):
        training.check_checkpoint(args)
    training.check_checkpoint(parse_args([*DATA, f"--policy={policy}", named_by(how, base), "--relative_actions=true"]))


@pytest.mark.parametrize("enabled", [False, None], ids=["step disabled", "no preprocessor"])
@pytest.mark.parametrize("relative", ["false", "true"])
def test_an_absolute_base_is_accepted(tmp_path, enabled, relative):
    base = relative_base(tmp_path, enabled)
    training.check_checkpoint(
        parse_args([*DATA, "--policy=pi05", f"--pretrained={base}", f"--relative_actions={relative}"]))


def test_a_relative_base_stops_the_job_before_conversion(monkeypatch, tmp_path):
    export = build_export(tmp_path, ["cam"], n_sequences=1)
    monkeypatch.setattr(training, "convert", lambda *a: pytest.fail("converted"))
    monkeypatch.setattr(training, "versions", lambda: {})
    monkeypatch.setattr(training.cloud, "gpu_count_and_diagnostics", lambda: 0)
    files = [f"--{k}={v}" for k, v in local_files(export).items()]
    with pytest.raises(SystemExit, match="--relative_actions=true"):
        training.main([*files, f"--model_output_directory={tmp_path / 'out'}", "--arm=follower-arm", "--cameras=cam",
                       "--policy=pi05", f"--pretrained={relative_base(tmp_path, True)}"])


@pytest.mark.parametrize("missing", [False, True])
def test_a_hub_bases_preprocessor_is_read_at_the_pinned_revision(monkeypatch, tmp_path, missing):
    import huggingface_hub
    from huggingface_hub.errors import RemoteEntryNotFoundError

    local = Path(relative_base(tmp_path, True))
    asked = []

    def download(repo, filename, revision=None):
        asked.append((repo, filename, revision))
        if missing and filename == "policy_preprocessor.json":
            raise RemoteEntryNotFoundError.__new__(RemoteEntryNotFoundError)
        return str(local / filename)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    args = parse_args([*DATA, "--policy=pi05", "--pretrained=me/ckpt", "--extra=--policy.pretrained_revision=abc"])
    if missing:
        training.check_checkpoint(args)
    else:
        with pytest.raises(SystemExit, match="--relative_actions=true"):
            training.check_checkpoint(args)
    assert asked[-1] == ("me/ckpt", "policy_preprocessor.json", "abc")


def test_a_hub_that_cannot_say_stops_the_job(monkeypatch, tmp_path):
    """Offline or failing is not "the base has no preprocessor"."""
    import huggingface_hub
    from huggingface_hub.errors import LocalEntryNotFoundError

    local = Path(relative_base(tmp_path, True))

    def download(repo, filename, revision=None):
        if filename == "policy_preprocessor.json":
            raise LocalEntryNotFoundError("no connection")
        return str(local / filename)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    with pytest.raises(SystemExit, match="policy_preprocessor.json"):
        training.check_checkpoint(parse_args([*DATA, "--policy=pi05", "--pretrained=me/ckpt"]))
