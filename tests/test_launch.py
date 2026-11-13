import os
import subprocess
import sys
from pathlib import Path

import pytest

from export_fixture import build_export
from model import cloud
from model.metrics import read_rows

pytestmark = pytest.mark.lerobot
REPO = Path(__file__).resolve().parents[1]


def convert(tmp_path, n=5):
    from viam_sequence_to_lerobot.convert import ConversionConfig, convert as run
    export = build_export(tmp_path, ["cam"], n_sequences=n)
    run(ConversionConfig(export_dir=export, output_root=tmp_path / "ds", repo_id="viam/dataset",
                         task="t", camera_components=("cam",), arm_components=("follower-arm",),
                         fps=10, image_size=64, vcodec=cloud.choose_vcodec("auto"), workers=1))
    return tmp_path / "ds"


def env_for(metrics):
    return {**os.environ, "VIAM_METRICS_PATH": str(metrics), "PYTHONPATH": str(REPO / "lerobot-training")}


def launch(flags, metrics, cwd=REPO):
    return subprocess.run([sys.executable, "-m", "model.launch", *flags], env=env_for(metrics), cwd=cwd,
                          capture_output=True, text=True)


def test_viam_logger_captures_train_and_eval_rows(tmp_path):
    ds = convert(tmp_path)
    metrics = tmp_path / "m.jsonl"
    r = launch(["--policy.type=act", "--policy.push_to_hub=false", "--policy.device=cpu",
                "--policy.pretrained_backbone_weights=null", "--policy.dim_model=64",
                "--policy.n_encoder_layers=1", "--policy.chunk_size=10", "--policy.n_action_steps=10",
                "--dataset.repo_id=viam/dataset", f"--dataset.root={ds}",
                f"--output_dir={tmp_path / 'out'}", "--trackio.enable=true", "--steps=4",
                "--batch_size=2", "--log_freq=1", "--eval_steps=2", "--dataset.eval_split=0.2",
                "--num_workers=0", "--save_freq=4"], metrics)
    assert r.returncode == 0, r.stderr[-4000:]
    rows = read_rows(metrics)
    assert any(r["mode"] == "train" and "loss" in r for r in rows)
    assert any(r["mode"] == "eval" and "eval_loss" in r for r in rows)
    assert (tmp_path / "out" / "checkpoints" / "last" / "pretrained_model" / "config.json").exists()


def test_launch_fails_loudly_when_trackio_logger_is_gone(tmp_path):
    code = ("import lerobot.scripts.lerobot_train as t; del t.TrackioLogger; "
            "import runpy; runpy.run_module('model.launch', run_name='not_main')")
    r = subprocess.run([sys.executable, "-c", code], env=env_for(tmp_path / "m.jsonl"), cwd=REPO,
                       capture_output=True, text=True)
    assert r.returncode != 0
    assert "TrackioLogger is gone" in r.stderr
