from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
from PIL import Image

from model import g2
from model.args import parse_args

ARGS = ["--binary_data_file=b", "--tabular_data_file=t", "--sequences_file=s",
        "--model_output_directory=o", "--input_layout=g2", "--arms=left right",
        "--grippers=L R", "--cameras=mouth lw rw"]


def test_layout_and_units():
    def joints(n):
        return {"positions": {"values": [180] * n}}
    state = g2.measured([joints(7), joints(7), joints(5), joints(3),
                         {"meta": {"jaw": -.455, "closed": -.91}},
                         {"meta": {"jaw": -1, "closed": -.91}},
                         {"linear_velocity": {"x": 1, "y": .2}},
                         {"angular_velocity": {"z": 90}}])
    assert state.shape == (len(g2.CHANNELS),) == (26,)
    assert state.dtype == np.float32
    np.testing.assert_allclose(state, [*[np.pi]*7, .5, *[np.pi]*7, 1, *[np.pi]*8, .2, np.pi/2])


def test_nearest_reading_stage_change_and_episode_end():
    args = parse_args(ARGS)
    keys = g2.sensors(args) + [(cam, "GetImages") for cam in args.cameras]
    start = datetime(2026, 12, 16, tzinfo=timezone.utc)
    seq = {"sequence_id": "s", "start_at": start,
           "tags": ["cmd:move", "stage_ms:200:lift: left", "stage_ms:100:close"]}
    streams = {k: [] for k in keys}
    for i in reversed(range(4)):
        for j, k in enumerate(keys):
            t = start + timedelta(milliseconds=i * 100)
            if j < 4:
                value = {"positions": {"values": [i] * [7, 7, 5, 3][j]}}
            elif j < 6:
                value = {"meta": {"jaw": 0, "closed": -.91}}
            elif j == 6:
                value = {"linear_velocity": {"y": .04}}
            elif j == 7:
                value = {"angular_velocity": {"z": 1}}
            else:
                value = str(i)
                if i == 1:
                    t += timedelta(milliseconds=25)
            streams[k].append((t, value))
    frames = list(g2.align(seq, streams, keys, args.fps, None))
    assert [f[2] for f in frames] == ["move", "close", "lift: left"]
    assert frames[1][3] == ["1"] * 3
    np.testing.assert_array_equal(frames[0][1], frames[1][0])
    np.testing.assert_allclose(frames[-1][1][0], np.deg2rad(3))
    del streams[keys[4]]
    with pytest.raises(ValueError, match="IsHoldingSomething"):
        list(g2.align(seq, streams, keys, args.fps, None))


def test_view_padding(tmp_path):
    path = tmp_path / "img.png"
    Image.new("RGB", (40, 20), "red").save(path)
    view = g2.image(path, 20)
    assert view.shape == (20, 20, 3)
    assert not view[:10].any()
    assert (view[10:, :, 0] == 255).all()


@pytest.mark.parametrize("flag", ["--arms=one", "--grippers=L", "--cameras=c", "--action_space=ee",
                                  "--action_source=leader", "--image_size=31", "--fps=0"])
def test_reject_bad_g2_options(flag):
    with pytest.raises(SystemExit):
        parse_args([*ARGS, flag])


def test_relative_target_wrap_and_rotation():
    poses = np.array([[0., 1., -179.], [0., 2., 179.]])
    poses[:, 2] = np.deg2rad(poses[:, 2])
    local = g2.relative(np.array([0, 0, np.deg2rad(179)]), poses)
    np.testing.assert_allclose(local[:, 2], np.deg2rad([2, 0]), atol=1e-6)
    local = g2.relative(np.array([0, 0, np.pi/2]), poses)
    np.testing.assert_allclose(local[:, :2], [[1, 0], [2, 0]], atol=1e-6)


def test_matched_split_groups():
    seqs = [{"sequence_id": f"{group}-{i}", "tags": [f"match:{group}", f"cmd:{task}"]}
            for i, task in enumerate(["Stay still.", "Turn left.", "Turn right.", "Move forward."])
            for group in ("A", "B")]
    with pytest.raises(ValueError, match="Incomplete"):
        g2.matched_starts(seqs[:-1])
    seqs.reverse()
    refs = g2.matched_starts(seqs)
    assert [refs[s["sequence_id"]] for s in seqs] == ["A-0"]*4 + ["B-0"]*4


@pytest.mark.lerobot
@pytest.mark.parametrize("matched", [True, False])
def test_pose_windows(tmp_path, monkeypatch, matched):
    import torch
    from lerobot.datasets.dataset_reader import DatasetReader
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    args = parse_args(ARGS + ["--base_target=relative_pose", "--policy=pi05"])
    assert g2.POSE in g2.sensors(args)
    root = tmp_path / "ds"
    features = {k: {"dtype": "float32", "shape": (n,), "names": [str(i) for i in range(n)]}
                for k, n in (("observation.state", 26), ("action", 27), ("base_origin", 3))}
    if matched:
        features["matched_index"] = {"dtype": "int64", "shape": (1,), "names": ["index"]}
    ds = LeRobotDataset.create(repo_id="viam/dataset", root=root, fps=10, features=features)
    groups = []
    for step in (.1, .5):
        poses = np.array([[5+i*step, 2, 0] for i in range(5)], dtype=np.float32)
        groups.append(poses)
        for i in range(4):
            reference = {"matched_index": np.array([i], dtype=np.int64)} if matched else {}
            ds.add_frame({**reference, "task": f"drive {step}", "action": np.r_[np.ones(24, dtype=np.float32), poses[i+1]],
                          "base_origin": poses[i], "observation.state": np.full(26, step, dtype=np.float32)})
        ds.save_episode()
    ds.finalize()
    g2.pose_stats(root, {"drive": groups}, args)
    monkeypatch.setattr(DatasetReader, "get_items", DatasetReader.get_items)
    g2.install()
    data = LeRobotDataset(repo_id="viam/dataset", root=root, delta_timestamps={"action": [0, .1, .2]})
    assert data.meta.stats["action"]["max"][24] == pytest.approx(.4, abs=1e-6)
    a, b = data.__getitems__([0, 2])
    assert "base_origin" not in a
    np.testing.assert_allclose(a["action"][:, 24], [.1, .2, .3], atol=1e-6)
    np.testing.assert_allclose(b["action"][:, 24], [.1, .2, .2], atol=1e-6)
    assert torch.all(b["action"][:, :24] == 1)
    assert data[4]["action"][2, 24] == pytest.approx(1.5)
    assert data[4]["task"] == "drive 0.5"
    assert "matched_index" not in data[4]
    assert data[4]["observation.state"][0] == pytest.approx(.1 if matched else .5)
    from lerobot.datasets.sampler import EpisodeAwareSampler
    sampled = g2.limit_starts(EpisodeAwareSampler, 2)(
        data.meta.episodes["dataset_from_index"], data.meta.episodes["dataset_to_index"])
    assert list(sampled) == [0, 1, 4, 5]


def test_sim_pose_alignment_and_units():
    args = parse_args(ARGS + ["--base_target=relative_pose", "--policy=groot"])
    keys = g2.sensors(args) + [(camera, "GetImages") for camera in args.cameras]
    start = datetime(2026, 12, 17, tzinfo=timezone.utc)
    streams = {key: [] for key in keys}
    for i in range(3):
        values = [*({"positions": {"values": [0]*n}} for n in (7, 7, 5, 3)),
                  *[{"meta": {"jaw": 0, "closed": 1}}]*2, {"linear_velocity": {"y": .1}},
                  {"angular_velocity": {"z": 0}},
                  {"docommand_output": {"pose": {"x": -100*i, "y": 50, "theta": 90}}},
                  "head", "left", "right"]
        for key, value in zip(keys, values, strict=True):
            streams[key].append((start + timedelta(milliseconds=100*i), value))
    seq = {"sequence_id": "test", "tags": ["cmd:forward"], "start_at": start}
    state, target, _, views, origin = next(g2.align(seq, streams, keys, 10, None))
    assert state.shape == (26,) and target.shape == (27,)
    assert views == ["head", "left", "right"]
    np.testing.assert_allclose(g2.relative(origin, target[24:]), [.1, 0, 0], atol=1e-6)
