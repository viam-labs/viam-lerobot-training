"""The frame's current command used as the instruction, for policies that read a plain `task` string."""

import hashlib
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from export_fixture import ARM, TICKS, build_export
from model import commands, labels, paraphrase, state_aug, training
from model.args import parse_args
from model.labels import Row
from test_training import LABEL_ARGS, recorded, run_labelled, write_episode_meta

REPO = Path(__file__).resolve().parents[1]
PLACEHOLDER = "do what you are told"  # any text: the job reads it from command_tasks.json
TASKS = ["pick the cube", PLACEHOLDER]
FRAMES = TICKS - 1
# Episode 0 sorts, episode 1 is command-only; the second span of each starts at frame 8 and 12.
ROWS = {
    0: [Row("subtask", 0, "reach"), Row("motion", 3, "left"), Row("subtask", 8, "grasp")],
    1: [Row("subtask", 0, "move up"), Row("subtask", 12, "hold still")],
}
WORDS = {TASKS[0]: [TASKS[0], "grab the cube", "lift the cube"], PLACEHOLDER: [PLACEHOLDER]}
STARTS = {0: "reach", 8: "grasp", FRAMES: "move up", FRAMES + 12: "hold still"}
CHUNK = 20


def small_table():
    return commands.table(ROWS, recorded(FRAMES, FRAMES), {PLACEHOLDER}, TASKS)


def expected(index, fraction, policy="pi05"):
    """(task, steps of the action chunk that are real) for dataset frame `index` of the converted fixture."""
    episode_end = FRAMES if index < FRAMES else 2 * FRAMES
    start = max(s for s in STARTS if s <= index)
    end = min([s for s in STARTS if s > index], default=episode_end)
    if commands.use(index, index >= FRAMES, fraction):
        return STARTS[start], min(end - index, CHUNK)
    # smolvla masks its own loss, so it keeps LeRobot's padding past the episode's end; pi0 and pi05 never did.
    real = min(episode_end - index, CHUNK) if policy == "smolvla" else CHUNK
    return paraphrase.pick(WORDS[TASKS[0]], index), real


def check(item, fraction=0.5, policy="pi05"):
    task, real = expected(int(item["index"]), fraction, policy)
    assert item["task"] == task, int(item["index"])
    assert item["action_is_pad"].tolist() == [False] * real + [True] * (CHUNK - real), int(item["index"])


# --- the choice and the table ---------------------------------------------------------------------------------

def test_the_choice_is_fixed_per_frame_and_follows_the_fraction():
    used = [commands.use(i, False, 0.5) for i in range(10_000)]
    assert 4800 <= sum(used) <= 5200
    assert used == [commands.use(i, False, 0.5) for i in range(10_000)]
    assert not any(commands.use(i, False, 0.0) for i in range(1000))
    assert all(commands.use(i, False, 1.0) for i in range(1000))
    assert all(commands.use(i, True, f) for i in range(1000) for f in (0.0, 0.5))
    for i in range(100):  # hashed like paraphrase.pick, with its own prefix
        digest = hashlib.blake2b(f"command:{i}".encode(), digest_size=8).digest()
        assert commands.use(i, False, 0.25) == (int.from_bytes(digest, "big") < 2 ** 62)


def test_table_covers_every_frame_with_its_subtask():
    t = small_table()
    assert [len(t[k]) for k in ("text", "left", "only")] == [2 * FRAMES] * 3
    texts = [t["texts"][i] for i in t["text"]]
    assert texts == ["reach"] * 8 + ["grasp"] * 11 + ["move up"] * 12 + ["hold still"] * 7
    assert "left" not in t["texts"], "motion labels aren't used"
    for first, last in ((0, 7), (8, 18), (19, 30), (31, 37)):
        assert (t["left"][first], t["left"][last]) == (last - first + 1, 1)
    assert t["only"].tolist() == [False] * FRAMES + [True] * FRAMES


def test_a_command_task_no_episode_has_stops():
    with pytest.raises(SystemExit, match="command_tasks.json.*'fly home'.*no episode"):
        commands.table(ROWS, recorded(FRAMES, FRAMES), {PLACEHOLDER, "fly home"}, TASKS)


@pytest.mark.parametrize("episode", [0, 1])
def test_a_placeholder_as_a_command_stops(episode):
    rows = {**ROWS, episode: [Row("subtask", 0, PLACEHOLDER)]}
    with pytest.raises(SystemExit, match="seq-" + "ab"[episode] + ".*placeholder"):
        commands.table(rows, recorded(FRAMES, FRAMES), {PLACEHOLDER}, TASKS)


def counted(texts_per_frame, only):
    texts = sorted(set(texts_per_frame))
    n = len(texts_per_frame)
    return {"texts": texts, "text": np.array([texts.index(t) for t in texts_per_frame]),
            "left": np.ones(n, dtype=int), "only": np.full(n, only)}


def every(table):
    return np.ones(len(table["text"]), bool)


def test_points_colours_and_bins_are_counted_together():
    forms = ["put the red block in the grey bin", "put the blue block in the yellow bin at [112, 87]",
             "put the green block at [3, 240] in the grey bin", "pick up the red block at [1,2]",
             "pick up the blue block", "move left"]
    table = counted([forms[0]] * 200 + [forms[1]] * 200 + [forms[2]] * 100 + [forms[3]] * 250 + [forms[4]] * 250
                    + [forms[5]] * 500, only=True)
    assert commands.counts(table, 0.0, every(table)) == {"move left": 500, "pick up the <colour> block": 500,
                                           "put the <colour> block in the <bin> bin": 500}


def test_a_command_with_too_few_frames_stops():
    table = counted(["pick up the red block"] * 250 + ["pick up the blue block at [5, 6]"] * 249
                    + ["move up"] * 500 + ["move down"] * 3, only=True)
    with pytest.raises(SystemExit) as stopped:
        commands.counts(table, 0.5, every(table))
    message = str(stopped.value)
    assert "'pick up the <colour> block' (499)" in message and "'move down' (3)" in message and "500" in message
    assert "move up" not in message


def test_the_advice_fits_why_a_command_is_short():
    """Raising the fraction only helps a command that has enough full-task frames to move over."""
    texts = ["move up"] * 900 + ["move down"] * 100
    table = counted(texts, only=False)
    with pytest.raises(SystemExit) as stopped:
        commands.counts(table, 0.5, every(table))
    raise_it, record = str(stopped.value).split("; ", 1)[1].split("; ")
    assert "raise --label_command_fraction" in raise_it and "'move up'" in raise_it and "move down" not in raise_it
    assert "record more" in record and "'move down'" in record and "move up" not in record


@pytest.mark.parametrize("only, fraction", [(True, 0.5), (False, 1.0)])
def test_no_advice_to_raise_the_fraction_where_it_cannot_help(only, fraction):
    table = counted(["move up"] * 400, only=only)
    with pytest.raises(SystemExit) as stopped:
        commands.counts(table, fraction, every(table))
    assert "record more" in str(stopped.value) and "raise" not in str(stopped.value)


def test_only_frames_that_train_on_the_command_are_counted():
    table = counted(["move up"] * 900, only=False)  # half of them: under 500
    used = sum(commands.use(i, False, 0.5) for i in range(900))
    with pytest.raises(SystemExit, match=rf"'move up' \({used}\)"):
        commands.counts(table, 0.5, every(table))
    assert commands.counts(table, 1.0, every(table)) == {"move up": 900}


def test_episode_tasks_come_from_the_dataset_metadata(tmp_path):
    write_episode_meta(tmp_path, ["a", "b"], [3, 4])
    assert commands.episode_tasks(tmp_path, recorded(3, 4)) == ["a", "b"]
    with pytest.raises(SystemExit, match="2 episodes.*1"):
        commands.episode_tasks(tmp_path, recorded(3))
    with pytest.raises(SystemExit, match=r"episode:b \(episode 1\).*4 frames.*5"):
        commands.episode_tasks(tmp_path, recorded(3, 5))


# Seven episodes, two tasks: LeRobot holds out the last ceil(eval_split) of each task's.
SHARED = [PLACEHOLDER, "pick", PLACEHOLDER, PLACEHOLDER, "pick", PLACEHOLDER, "pick"]


@pytest.fixture(scope="module")
def shared(tmp_path_factory):
    from viam_sequence_to_lerobot.convert import ConversionConfig, convert

    tmp = tmp_path_factory.mktemp("shared")
    export = build_export(tmp, ["cam"], n_sequences=len(SHARED), tasks=SHARED)
    convert(ConversionConfig(export_dir=export, output_root=tmp / "dataset", repo_id="viam/dataset",
                             camera_components=("cam",), arm_components=(ARM,), vcodec="h264", image_size=64))
    return tmp


@pytest.mark.lerobot
@pytest.mark.parametrize("eval_split", [0.0, 0.1, 0.5])
def test_the_counted_frames_are_the_ones_lerobot_trains_on(shared, monkeypatch, eval_split):
    import pandas as pd
    from lerobot.configs.default import DatasetConfig
    from lerobot.configs.train import TrainPipelineConfig
    from lerobot.datasets.factory import make_train_eval_datasets
    from lerobot.policies.act.configuration_act import ACTConfig

    episode_frames = [(f"seq-{i}", (f"episode:{i}",), [1000.0 + i * 60 + t / 10 for t in range(FRAMES)])
                      for i in range(len(SHARED))]
    spans = pd.DataFrame([(f"episode:{i}", "subtask", f"command {i}", ticks[0], ticks[-1] + 0.1)
                          for i, (_, _, ticks) in enumerate(episode_frames)],
                         columns=["episode", "kind", "text", "start_time", "end_time"]).assign(camera=None)
    for col in ("start_time", "end_time"):
        spans[col] = pd.to_datetime(spans[col], unit="s", utc=True).dt.round("us")
    monkeypatch.setattr(commands, "MIN_FRAMES", 0)
    args = SimpleNamespace(policy="pi05", labels="viam:org/l@1", label_command_fraction=1.0)
    meta, _ = training.apply_labels(args, SimpleNamespace(episode_frames=episode_frames, tasks_written=set(SHARED)),
                                    shared, spans, {"pick": ["grab"]}, {PLACEHOLDER}, eval_split)
    config = TrainPipelineConfig(dataset=DatasetConfig(repo_id="viam/dataset", root=str(shared / "dataset"),
                                                       eval_split=eval_split), policy=ACTConfig(device="cpu"))
    train = make_train_eval_datasets(config)[0]
    trained = Counter(f"command {int(e)}" for e in train.hf_dataset["episode_index"])
    assert meta["command_frames"] == {f"command {i}": trained[f"command {i}"] for i in range(len(SHARED))}
    assert meta["command_share"] == 1.0
    assert (len(trained) == len(SHARED)) == (eval_split == 0.0)


def test_a_command_only_in_held_out_episodes_stops():
    table = counted(["move up"] * 600 + ["move down"] * 600, only=True)
    held_out = commands.trained(recorded(600, 600), [PLACEHOLDER, PLACEHOLDER], 0.1)
    with pytest.raises(SystemExit, match=r"'move down' \(0\)"):
        commands.counts(table, 1.0, held_out)


def test_left_stops_at_the_labelled_end():
    rows = {0: [Row("subtask", 0, "reach", end=5), Row("subtask", 8, "grasp", end=15)],
            1: [Row("subtask", 0, "move up", end=13), Row("subtask", 12, "hold still", end=19)]}
    left = commands.table(rows, recorded(FRAMES, FRAMES), {PLACEHOLDER}, TASKS)["left"].tolist()
    assert left[:8] == [5, 4, 3, 2, 1, 1, 1, 1], "the gap after `reach` keeps the current step only"
    assert left[8:19] == [7, 6, 5, 4, 3, 2, 1, 1, 1, 1, 1]
    assert left[19:31] == list(range(12, 0, -1)), "a span overlapping the next still ends where that one starts"
    assert left[31:] == list(range(7, 0, -1))


def test_join_records_the_first_frame_past_each_span():
    import pandas as pd

    ticks = recorded(20)[0][2]
    spans = pd.DataFrame([("episode:a", "subtask", "reach", ticks[0], ticks[4] + 0.05),
                          ("episode:a", "subtask", "grasp", ticks[8], ticks[12]),
                          ("episode:a", "subtask", "lift", ticks[12], ticks[-1] + 1)],
                         columns=["episode", "kind", "text", "start_time", "end_time"]).assign(camera=None)
    for col in ("start_time", "end_time"):
        spans[col] = pd.to_datetime(spans[col], unit="s", utc=True).dt.round("us")
    assert [r.end for r in labels.join(spans, recorded(20))[0]] == [5, 12, 20]


# --- the package and the arguments -----------------------------------------------------------------------------

def test_command_tasks_file(tmp_path):
    assert labels.load_command_tasks(tmp_path) == set()
    (tmp_path / "sub").mkdir()
    path = tmp_path / "sub" / "command_tasks.json"
    path.write_text(json.dumps([PLACEHOLDER]))
    assert labels.load_command_tasks(tmp_path) == {PLACEHOLDER}


@pytest.mark.parametrize("content", ["not json", '"a task"', '{"a": 1}', "[1]", '[" "]'])
def test_a_bad_command_tasks_file_stops(tmp_path, content):
    (tmp_path / "command_tasks.json").write_text(content)
    with pytest.raises(SystemExit, match="command_tasks.json"):
        labels.load_command_tasks(tmp_path)


def test_a_command_only_task_needs_no_wordings():
    assert labels.wordings({TASKS[0]: ["grab the cube"], PLACEHOLDER: ["obey"]}, TASKS, {PLACEHOLDER}) == {
        TASKS[0]: [TASKS[0], "grab the cube"], PLACEHOLDER: [PLACEHOLDER]}
    assert labels.wordings({TASKS[0]: ["grab the cube"]}, TASKS, {PLACEHOLDER})[PLACEHOLDER] == [PLACEHOLDER]
    with pytest.raises(SystemExit, match="no paraphrases for task 'pick the cube'"):
        labels.wordings({PLACEHOLDER: ["obey"]}, TASKS, {PLACEHOLDER})
    with pytest.raises(SystemExit, match="placeholder"):
        labels.wordings({TASKS[0]: [PLACEHOLDER]}, TASKS, {PLACEHOLDER})


BASE = ["--binary_data_file=b", "--tabular_data_file=t", "--sequences_file=s", "--model_output_directory=o",
        "--arm=follower-arm", "--cameras=cam"]


@pytest.mark.parametrize("policy", ["pi05", "pi0", "smolvla"])
def test_the_fraction_parses(policy):
    args = [*BASE, f"--policy={policy}", *LABEL_ARGS]
    assert parse_args(args).label_command_fraction == 0.0
    assert parse_args([*args, "--label_command_fraction='0.5'"]).label_command_fraction == 0.5
    assert parse_args([*args, "--label_command_fraction=1"]).label_command_fraction == 1.0


@pytest.mark.parametrize("flags, message", [
    (["--policy=pi05", *LABEL_ARGS, "--label_command_fraction=1.1"], "from 0 to 1"),
    (["--policy=pi05", *LABEL_ARGS, "--label_command_fraction=-0.1"], "from 0 to 1"),
    (["--policy=pi05", *LABEL_ARGS, "--label_command_fraction=nan"], "from 0 to 1"),
    (["--policy=pi05", *LABEL_ARGS, "--label_command_fraction=half"], "from 0 to 1"),
    (["--policy=pi05", "--label_command_fraction=0.5"], "label_mode=language"),
    (["--policy=act", "--label_command_fraction=0.5"], "label_mode=language"),
])
def test_the_fraction_is_refused(flags, message, capsys):
    with pytest.raises(SystemExit) as stopped:
        parse_args([*BASE, *flags])
    assert stopped.value.code == 2 and message in capsys.readouterr().err


# --- the job ----------------------------------------------------------------------------------------------------

# Two episodes per task, so one of each trains and one is held out; both subtasks get enough frames with cut=600.
LONG = recorded(1200, 1200, 1200, 1200)
MIXED = dict(episode_frames=LONG, cut=600, tasks=("pick", "pick", PLACEHOLDER, PLACEHOLDER),
             command_tasks=[PLACEHOLDER],
             paraphrases=(("pick", "grab"),))
HALF = "--label_command_fraction=0.5"


def test_fraction_zero_changes_nothing(monkeypatch, tmp_path):
    seen = run_labelled(monkeypatch, tmp_path, "--policy=pi05", *LABEL_ARGS, "--label_command_fraction=0")
    added = {"VIAM_METRICS_PATH", "PYTHONPATH", "VIAM_STATE_NOISE_STD", "VIAM_STATE_DROPOUT", "VIAM_PARAPHRASES"}
    assert set(seen["env"]) == set(os.environ) | added
    args = parse_args([*BASE, "--policy=pi05"])
    flags = seen["cmd"][3:]
    run_dir = next(f.split("=", 1)[1] for f in flags if f.startswith("--output_dir="))
    assert flags == training.train_flags(args, dataset_root=os.path.join(os.path.dirname(run_dir), "dataset"),
                                         output_dir=run_dir) + training.cloud.shm_workers()
    assert seen["meta"]["labels"] == {"package": "viam:org/blocks-labels@1", "paraphrases": {"pick": 2}}


def test_the_trainer_gets_the_table_and_the_metadata_records_it(monkeypatch, tmp_path, caplog):
    caplog.set_level("INFO", logger="lerobot-training")
    seen = run_labelled(monkeypatch, tmp_path, "--policy=pi05", *LABEL_ARGS, HALF, **MIXED)
    assert seen["paraphrases"][1] == {"pick": ["pick", "grab"], PLACEHOLDER: [PLACEHOLDER]}
    table = seen["commands"]
    assert table["fraction"] == 0.5 and table["texts"].tolist() == ["reach", "grasp"]
    assert table["only"].tolist() == [False] * 2400 + [True] * 2400, "held-out episodes are in the table too"
    # The last span's end_time is the last frame's own time, so that frame is past it.
    assert table["left"][[0, 599, 600, 1198, 1199]].tolist() == [600, 1, 599, 1, 1]
    halved = [sum(commands.use(i, False, 0.5) for i in span) for span in (range(600), range(600, 1200))]
    frames = {"grasp": halved[1] + 600, "reach": halved[0] + 600}
    meta = seen["meta"]["labels"]
    assert meta["command_fraction"] == 0.5 and meta["command_frames"] == frames
    assert meta["command_share"] == pytest.approx(sum(frames.values()) / 2400), "of the 2400 training frames"
    assert meta["paraphrases"] == {"pick": 1, PLACEHOLDER: 0}
    [line] = [m for m in caplog.messages if m.startswith("commands:")]
    used = sum(frames.values())
    assert f"{used} of 2400 training frames" in line and "1200 command-only" in line and f"{2400 - used} the full" in line
    assert "2400 frames held out" in line and str(frames) in line


def test_extra_eval_split_zero_counts_every_episode(monkeypatch, tmp_path):
    seen = run_labelled(monkeypatch, tmp_path, "--policy=pi05", *LABEL_ARGS, "--label_command_fraction=1",
                        "--extra='--dataset.eval_split 0'", **MIXED)
    assert seen["meta"]["labels"]["command_frames"] == {"grasp": 2400, "reach": 2400}


def test_without_command_tasks_the_fraction_still_applies(monkeypatch, tmp_path):
    seen = run_labelled(monkeypatch, tmp_path, "--policy=smolvla", *LABEL_ARGS, HALF, episode_frames=LONG, cut=600,
                        tasks=("pick",) * 4)
    assert not seen["commands"]["only"].any()


@pytest.mark.parametrize("policy", ["pi05", "pi0", "smolvla"])
def test_all_command_only_tasks_need_no_rewordings(monkeypatch, tmp_path, policy):
    seen = run_labelled(monkeypatch, tmp_path, f"--policy={policy}", *LABEL_ARGS, HALF, episode_frames=LONG, cut=600,
                        tasks=(PLACEHOLDER,) * 4, command_tasks=[PLACEHOLDER], paraphrases=False)
    assert seen["events"][-1] == "train"
    assert seen["meta"]["labels"]["command_share"] == 1.0


UNUSED = "sort as you are told"  # a placeholder of the package that this dataset has no episode of
MISSPELT = "do what you are tolled"


def test_an_unused_placeholder_only_warns_when_every_real_task_has_a_rewording(monkeypatch, tmp_path, caplog):
    seen = run_labelled(monkeypatch, tmp_path, "--policy=pi05", *LABEL_ARGS, HALF,
                        **{**MIXED, "command_tasks": [PLACEHOLDER, UNUSED]})
    assert seen["events"][-1] == "train"
    [warning] = [r.getMessage() for r in caplog.records if r.levelname == "WARNING" and UNUSED in r.getMessage()]
    assert "command_tasks.json" in warning and "no episode" in warning
    assert UNUSED not in seen["paraphrases"][1] and UNUSED not in seen["commands"]["texts"].tolist()


def test_an_unused_placeholder_alone_warns_when_every_episode_is_a_real_task(monkeypatch, tmp_path, caplog):
    seen = run_labelled(monkeypatch, tmp_path, "--policy=pi05", *LABEL_ARGS, HALF, episode_frames=LONG, cut=600,
                        tasks=("pick",) * 4, command_tasks=[UNUSED])
    assert seen["events"][-1] == "train" and any(UNUSED in m for m in caplog.messages)


@pytest.mark.parametrize("paraphrases, message", [
    ((("pick", "grab"),), f"no paraphrases for task '{PLACEHOLDER}'"),
    # Its own task string as the only row is no rewording: it does not show the task is a real one.
    ((("pick", "grab"), (PLACEHOLDER, PLACEHOLDER)), f"'{MISSPELT}'.*no episode.*'{PLACEHOLDER}'.*misspelt"),
    (False, "no rewording"),
], ids=["no rows", "only itself", "no file"])
def test_a_misspelt_placeholder_stops_before_the_policy_sees_it(monkeypatch, tmp_path, paraphrases, message):
    events = []
    with pytest.raises(SystemExit, match=message):
        run_labelled(monkeypatch, tmp_path, "--policy=pi05", *LABEL_ARGS, HALF, events=events,
                     **{**MIXED, "command_tasks": [MISSPELT], "paraphrases": paraphrases})
    assert "train" not in events


@pytest.mark.parametrize("policy", ["pi05", "pi0", "smolvla"])
@pytest.mark.parametrize("paraphrases", [False, "empty"], ids=["no file", "no rows"])
def test_with_every_frame_on_its_command_no_rewording_is_needed(monkeypatch, tmp_path, policy, paraphrases):
    if paraphrases == "empty":  # a file must still list every task
        paraphrases = (("pick", "pick"),)
    seen = run_labelled(monkeypatch, tmp_path, f"--policy={policy}", *LABEL_ARGS, "--label_command_fraction=1",
                        episode_frames=LONG, cut=600, tasks=("pick",) * 4, paraphrases=paraphrases)
    assert seen["events"][-1] == "train" and seen["meta"]["labels"]["command_share"] == 1.0


@pytest.mark.parametrize("changed, message", [
    (dict(paraphrases=False), "no rewording"),
    (dict(paraphrases=((PLACEHOLDER, "obey"),)), "no paraphrases for task 'pick'"),
    (dict(paraphrases=(("pick", PLACEHOLDER), ("pick", "grab"))), "placeholder"),
    (dict(cut=2), "fewer than 500 frames"),
])
def test_bad_command_labels_stop_before_the_trainer(monkeypatch, tmp_path, changed, message):
    events = []
    with pytest.raises(SystemExit, match=message):
        run_labelled(monkeypatch, tmp_path, "--policy=pi05", *LABEL_ARGS, HALF, events=events, **{**MIXED, **changed})
    assert "train" not in events


def test_a_command_only_task_without_the_fraction_stops_before_conversion(monkeypatch, tmp_path):
    events = []
    with pytest.raises(SystemExit, match="command-only.*--label_command_fraction"):
        run_labelled(monkeypatch, tmp_path, "--policy=pi05", *LABEL_ARGS, events=events, **MIXED)
    assert "convert" not in events


# --- samples ----------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def root(tmp_path_factory):
    from viam_sequence_to_lerobot.convert import ConversionConfig, convert

    tmp = tmp_path_factory.mktemp("commands")
    export = build_export(tmp, ["cam"], tasks=TASKS, extra_tags=[["episode:a"], ["episode:b"]])
    convert(ConversionConfig(export_dir=export, output_root=tmp / "ds", repo_id="viam/dataset",
                             camera_components=("cam",), arm_components=(ARM,), vcodec="h264", image_size=64))
    return tmp / "ds"


@pytest.fixture
def dataset_class(monkeypatch):
    """LeRobotDataset, with whatever install() wraps put back afterwards."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    for name in ("__getitem__", "__getitems__"):
        monkeypatch.setattr(LeRobotDataset, name, getattr(LeRobotDataset, name))
    for name in (paraphrase.ENV, commands.ENV, state_aug.NOISE_ENV, state_aug.DROPOUT_ENV):
        monkeypatch.delenv(name, raising=False)
    return LeRobotDataset


def write_files(tmp_path, fraction=0.5, policy="pi05"):
    """The environment training.py gives the trainer."""
    words = tmp_path / "words.json"
    words.write_text(json.dumps(WORDS))
    table = tmp_path / "commands.npz"
    commands.save(table, small_table(), fraction, policy)
    return {paraphrase.ENV: str(words), commands.ENV: str(table)}


def install(monkeypatch, env):
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    paraphrase.install()
    commands.install()


def open_dataset(dataset_class, root, **kw):
    return dataset_class("viam/dataset", root=root, delta_timestamps={"action": [i / 10 for i in range(CHUNK)]}, **kw)


@pytest.mark.lerobot
def test_install_is_a_noop_without_the_env(dataset_class):
    before = dataset_class.__getitem__, dataset_class.__getitems__
    commands.install()
    assert (dataset_class.__getitem__, dataset_class.__getitems__) == before


@pytest.mark.lerobot
def test_the_converted_dataset_names_each_episodes_task(root):
    assert commands.episode_tasks(root, recorded(FRAMES, FRAMES)) == TASKS


@pytest.mark.lerobot
@pytest.mark.parametrize("policy", ["pi05", "pi0", "smolvla"])
def test_single_and_batched_loading(dataset_class, root, tmp_path, monkeypatch, policy):
    dataset = open_dataset(dataset_class, root)
    plain = [dataset[i] for i in range(len(dataset))]
    install(monkeypatch, write_files(tmp_path, policy=policy))
    used = [commands.use(i, False, 0.5) for i in range(FRAMES)]
    assert any(not used[i] for i in range(FRAMES - CHUNK, FRAMES)), "a full-task frame near the episode's end"
    assert any(used) and not all(used), "the fixture's sorting episode has both kinds"
    for items in ([dataset[i] for i in range(2 * FRAMES)], dataset.__getitems__(list(range(2 * FRAMES))),
                  dataset[0:2 * FRAMES]):
        for before, item in zip(plain, items, strict=True):
            check(item, policy=policy)
            assert item.keys() == before.keys()
            for key in before.keys() - {"task", "action_is_pad"}:
                assert torch.equal(item[key], before[key]), key


@pytest.mark.lerobot
def test_left_at_a_spans_first_and_last_frame(dataset_class, root, tmp_path, monkeypatch):
    install(monkeypatch, write_files(tmp_path, fraction=1.0))
    dataset = open_dataset(dataset_class, root)
    for index, task, real in ((0, "reach", 8), (7, "reach", 1), (8, "grasp", 11), (18, "grasp", 1),
                              (19, "move up", 12), (30, "move up", 1), (31, "hold still", 7), (37, "hold still", 1)):
        for item in (dataset[index], dataset.__getitems__([index])[0]):
            assert item["task"] == task, index
            assert item["action_is_pad"].tolist() == [False] * real + [True] * (CHUNK - real), index


@pytest.mark.lerobot
def test_dataloader_batches_and_episode_subsets(dataset_class, root, tmp_path, monkeypatch):
    install(monkeypatch, write_files(tmp_path))
    for data, indices in ((open_dataset(dataset_class, root), range(2 * FRAMES)),
                          (open_dataset(dataset_class, root, episodes=[1]), range(FRAMES, 2 * FRAMES))):
        seen = []
        for batch in torch.utils.data.DataLoader(data, batch_size=4):
            for i in range(len(batch["index"])):
                check({key: batch[key][i] for key in ("index", "task", "action_is_pad")})
            seen += batch["index"].tolist()
        assert seen == list(indices)


@pytest.mark.lerobot
def test_launch_uses_commands_in_spawned_workers(root, tmp_path):
    script = tmp_path / "trainer.py"
    script.write_text(f"""
import json, runpy
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.pi05.modeling_pi05 import PI05Policy
from lerobot.scripts import lerobot_train

def main():
    dataset = LeRobotDataset("viam/dataset", root={str(root)!r},
                             delta_timestamps={{"action": [i / 10 for i in range({CHUNK})]}})
    loader = torch.utils.data.DataLoader(dataset, batch_size={2 * FRAMES}, num_workers=1,
                                         multiprocessing_context="spawn")
    batch = next(iter(loader))
    assert hasattr(PI05Policy.forward, "__wrapped__"), "model.command_loss isn't installed"
    print(json.dumps({{k: batch[k] if k == "task" else batch[k].tolist()
                      for k in ("index", "task", "action_is_pad")}}))

lerobot_train.main = main
runpy.run_module("model.launch", run_name="__main__", alter_sys=True)
""")
    env = {**os.environ, **write_files(tmp_path), "PYTHONPATH": str(REPO / "lerobot-training")}
    r = subprocess.run([sys.executable, str(script)], env=env, cwd=REPO, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-4000:]
    batch = json.loads(r.stdout.splitlines()[-1])
    for index, task, pad in zip(batch["index"], batch["task"], batch["action_is_pad"], strict=True):
        check({"index": index, "task": task, "action_is_pad": torch.tensor(pad)})


@pytest.mark.lerobot
def test_the_real_converters_output_reaches_the_samples(dataset_class, tmp_path, monkeypatch):
    from viam_sequence_to_lerobot.convert import ConversionConfig, ConversionSummary, convert

    import pandas as pd

    if "episode_frames" not in ConversionSummary.__dataclass_fields__:
        pytest.skip("the installed converter lacks ConversionSummary.episode_frames")
    export = build_export(tmp_path, ["cam"], tasks=TASKS, extra_tags=[["episode:a"], ["episode:b"]])
    work = tmp_path / "work"
    summary = convert(ConversionConfig(export_dir=export, output_root=work / "dataset", repo_id="viam/dataset",
                                       camera_components=("cam",), arm_components=(ARM,), vcodec="h264",
                                       image_size=64))
    spans = []
    for (_, _, ticks), name in zip(summary.episode_frames, "ab"):
        spans += [(f"episode:{name}", "subtask", "reach", ticks[0], ticks[8]),
                  (f"episode:{name}", "subtask", "grasp", ticks[8], ticks[-1])]
    spans = pd.DataFrame(spans, columns=["episode", "kind", "text", "start_time", "end_time"]).assign(camera=None)
    for col in ("start_time", "end_time"):
        spans[col] = pd.to_datetime(spans[col], unit="s", utc=True).dt.round("us")
    monkeypatch.setattr(commands, "MIN_FRAMES", 1)
    args = SimpleNamespace(policy="pi05", labels="viam:org/l@1", label_command_fraction=1.0)
    meta, env = training.apply_labels(args, summary, work, spans, {TASKS[0]: ["grab it"]}, {PLACEHOLDER}, 0.0)
    assert meta["command_frames"] == {"grasp": 22, "reach": 16}
    install(monkeypatch, env)
    item = open_dataset(dataset_class, work / "dataset")[FRAMES + 7]
    assert item["task"] == "reach" and item["action_is_pad"].tolist() == [False] + [True] * 19
