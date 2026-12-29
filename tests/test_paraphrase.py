"""Task wordings swapped into samples for policies without language columns."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from export_fixture import build_export
from model import paraphrase, state_aug

REPO = Path(__file__).resolve().parents[1]
TASK = "pick the cube"
WORDS = [TASK, *(f"wording {i}" for i in range(10))]


def expected(index):
    return paraphrase.pick(WORDS, index)


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    from viam_sequence_to_lerobot.convert import ConversionConfig, convert

    from model import cloud

    tmp = tmp_path_factory.mktemp("paraphrase")
    export = build_export(tmp, ["cam"], n_sequences=2)
    convert(ConversionConfig(export_dir=export, output_root=tmp / "ds", repo_id="viam/dataset", task=TASK,
                             camera_components=("cam",), arm_components=("follower-arm",), fps=10, image_size=64,
                             vcodec=cloud.choose_vcodec("auto"), workers=1))
    return tmp / "ds"


@pytest.fixture
def dataset_class(monkeypatch):
    """LeRobotDataset, with whatever install() wraps put back afterwards."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    for name in ("__getitem__", "__getitems__"):
        monkeypatch.setattr(LeRobotDataset, name, getattr(LeRobotDataset, name))
    for name in (paraphrase.ENV, state_aug.NOISE_ENV, state_aug.DROPOUT_ENV):
        monkeypatch.delenv(name, raising=False)
    return LeRobotDataset


def write_words(tmp_path):
    path = tmp_path / "words.json"
    path.write_text(json.dumps({TASK: WORDS}))
    return path


def open_dataset(dataset_class, root):
    return dataset_class("viam/dataset", root=root)


@pytest.mark.lerobot
def test_pick_matches_lerobots_rotation():
    from lerobot.datasets.language_render import _resolve_task

    rows = [{"role": "user", "style": "task_aug", "content": w} for w in WORDS]
    for index in range(200):
        assert paraphrase.pick(WORDS, index) == _resolve_task(None, None, persistent=rows, sample_idx=index)


def test_every_wording_appears():
    assert {paraphrase.pick(WORDS, index) for index in range(1000)} == set(WORDS)


def test_unknown_task_fails():
    with pytest.raises(KeyError, match="open the box"):
        paraphrase.swap({"task": "open the box", "index": torch.tensor(0)}, {TASK: WORDS})


@pytest.mark.lerobot
def test_install_is_a_noop_without_the_env(dataset_class):
    before = dataset_class.__getitem__, dataset_class.__getitems__
    paraphrase.install()
    assert (dataset_class.__getitem__, dataset_class.__getitems__) == before


@pytest.mark.lerobot
def test_install_swaps_only_the_task(dataset_class, root, tmp_path, monkeypatch):
    dataset = open_dataset(dataset_class, root)
    plain = [dataset[3], dataset.__getitems__([3])[0]]
    monkeypatch.setenv(paraphrase.ENV, str(write_words(tmp_path)))
    paraphrase.install()
    for before, after in zip(plain, [dataset[3], dataset.__getitems__([3])[0]]):
        assert after["task"] == expected(3) != TASK
        assert after.keys() == before.keys()
        for key in before.keys() - {"task"}:
            assert torch.equal(after[key], before[key]), key


@pytest.mark.lerobot
def test_dataloader_batches_are_swapped(dataset_class, root, tmp_path, monkeypatch):
    monkeypatch.setenv(paraphrase.ENV, str(write_words(tmp_path)))
    paraphrase.install()
    dataset = open_dataset(dataset_class, root)
    # A subset's positions differ from the frames' indices; the rotation follows the frame.
    for data, indices in ((dataset, range(len(dataset))),
                          (torch.utils.data.Subset(dataset, range(5, 15)), range(5, 15))):
        seen = []
        for batch in torch.utils.data.DataLoader(data, batch_size=2):
            assert batch["task"] == [expected(int(i)) for i in batch["index"]]
            seen += zip(batch["index"].tolist(), batch["task"])
        assert [index for index, _ in seen] == list(indices)
        assert len({task for _, task in seen}) > 1


@pytest.mark.lerobot
def test_slices_swap_once(dataset_class, root, tmp_path, monkeypatch):
    monkeypatch.setenv(paraphrase.ENV, str(write_words(tmp_path)))
    # As launch.py does it: paraphrase wraps what state_aug already wrapped.
    monkeypatch.setenv(state_aug.DROPOUT_ENV, "1")
    state_aug.install()
    paraphrase.install()
    dataset = open_dataset(dataset_class, root)
    sliced = dataset[0:3]
    assert [item["task"] for item in sliced] == [dataset[i]["task"] for i in range(3)]
    assert [item["task"] for item in sliced] == [expected(i) for i in range(3)]
    mean = torch.as_tensor(dataset.meta.stats["observation.state"]["mean"])
    assert torch.equal(sliced[0]["observation.state"], mean.to(sliced[0]["observation.state"].dtype))


@pytest.mark.lerobot
def test_launch_swaps_in_spawned_workers(root, tmp_path):
    # LeRobot spawns its DataLoader workers, which don't inherit the parent's patches: they only get them by
    # re-importing model.launch as the main module, as under `python -m model.launch`.
    script = tmp_path / "trainer.py"
    script.write_text(f"""
import json, runpy
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.scripts import lerobot_train

def main():
    loader = torch.utils.data.DataLoader(LeRobotDataset("viam/dataset", root={str(root)!r}), batch_size=4,
                                         num_workers=1, multiprocessing_context="spawn")
    batch = next(iter(loader))
    print(json.dumps([batch["index"].tolist(), batch["task"]]))

lerobot_train.main = main
runpy.run_module("model.launch", run_name="__main__", alter_sys=True)
""")
    env = {**os.environ, paraphrase.ENV: str(write_words(tmp_path)),
           "PYTHONPATH": str(REPO / "lerobot-training")}
    r = subprocess.run([sys.executable, str(script)], env=env, cwd=REPO, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-4000:]
    indices, tasks = json.loads(r.stdout.splitlines()[-1])
    assert tasks == [expected(i) for i in indices]
