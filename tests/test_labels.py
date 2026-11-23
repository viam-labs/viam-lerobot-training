import numpy as np
import pandas as pd
import pytest

from model import labels

EF = [("demo1", ("cmd:x",), [0.0, 0.1, 0.2, 0.3]),
      ("pol1", ("cmd:x", "segment:policy"), [10.0, 10.1, 10.2, 10.3, 10.4]),
      ("corr1", ("cmd:x", "segment:expert"), [20.0, 20.1, 20.2])]
LAB = pd.DataFrame({"sequence_id": ["pol1"] * 3, "time_s": [10.0, 10.2, 10.6], "value": [0.2, 0.4, 0.9],
                    "outcome": [0] * 3, "t_stop": [10.25] * 3})


def test_frame_table():
    f = labels.frame_table(EF)
    assert f["index"].tolist() == list(range(12)) and f["episode_index"].tolist() == [0] * 4 + [1] * 5 + [2] * 3
    assert f.loc[f.policy, "sequence_id"].unique().tolist() == ["pol1"]


def test_progress_interpolates_and_sets_terminal():
    f = labels.progress(labels.frame_table(EF), LAB)
    p = f.loc[f.policy, "p"].round(3).tolist()
    assert p == [0.2, 0.3, 0.4, 0.0, 0.0]  # 10.3 and 10.4 are after t_stop -> outcome 0; the last frame too
    assert f.loc[~f.policy, "p"].isna().all()


def test_unlabelled_policy_segment_fails():
    with pytest.raises(SystemExit, match="pol1"):
        labels.progress(labels.frame_table(EF), LAB.iloc[0:0])


def test_nan_label_fails():
    with pytest.raises(SystemExit, match="value"):
        labels.progress(labels.frame_table(EF), LAB.assign(value=[0.2, np.nan, 0.9]))


def test_inconsistent_outcome_fails():
    with pytest.raises(SystemExit, match="outcome"):
        labels.progress(labels.frame_table(EF), LAB.assign(outcome=[0, 0, 1]))


def test_gap_fails():
    lab = LAB[LAB.time_s != 10.2].assign(t_stop=10.45)  # samples 10.0 and 10.6: frame 10.1 is 0.1 s from one; ok
    labels.progress(labels.frame_table(EF), lab)
    far = pd.DataFrame({"sequence_id": ["pol1"] * 2, "time_s": [9.0, 11.5], "value": [0.1, 0.2], "outcome": [0, 0],
                        "t_stop": [10.45] * 2})
    with pytest.raises(SystemExit, match="0.5 s"):
        labels.progress(labels.frame_table(EF), far)


def test_delta_clamps_to_episode_end():
    f = labels.progress(labels.frame_table(EF), LAB)
    d = labels.deltas(f, chunk=2)
    pol = d[d.policy]
    assert pol["delta"].round(3).tolist() == [0.2, -0.3, -0.4, 0.0, 0.0]  # p[t+2] or the last frame's p, minus p[t]


def test_epsilon_is_the_60th_percentile_of_policy_deltas():
    f = pd.DataFrame({"policy": [True] * 10 + [False] * 3, "delta": list(np.arange(10) / 10) + [5, 5, 5]})
    assert labels.epsilon(f) == pytest.approx(np.percentile(np.arange(10) / 10, 60))


def test_rabc_progress_file(tmp_path):
    f = labels.deltas(labels.progress(labels.frame_table(EF), LAB), chunk=2)
    path, flags, stats = labels.write_rabc(f, tmp_path, chunk=2, eps=0.1)
    df = pd.read_parquet(path)
    assert df.columns.tolist() == ["index", "episode_index", "progress_sparse"] and len(df) == 12
    assert df.progress_sparse[:4].tolist() == [0, 0.5, 1.0, 1.5]  # the demo ramp: frame_index / chunk
    assert df.progress_sparse[4:9].round(3).tolist() == [0.2, 0.3, 0.4, 0.0, 0.0]
    assert path.is_absolute()
    assert flags == ["--sample_weighting.type=rabc", f"--sample_weighting.progress_path={path}",
                     "--sample_weighting.kappa=0.1"]
    # the share of ramped (demo + correction) frames whose chunk delta is <= kappa: only the last frame of each
    assert stats["ramp_frames_below_full_weight"] == pytest.approx(2 / 7)


import json


def _tiny_dataset(root, n=12):
    (root / "meta/episodes/chunk-000").mkdir(parents=True)
    (root / "data/chunk-000").mkdir(parents=True)
    pd.DataFrame({"task_index": [0]}, index=pd.Index(["Pick it"], name="task")).to_parquet(root / "meta/tasks.parquet")
    pd.DataFrame({"index": range(n), "episode_index": [0] * 4 + [1] * 5 + [2] * 3, "task_index": [0] * n}).to_parquet(
        root / "data/chunk-000/file-000.parquet")
    pd.DataFrame({"episode_index": [0, 1, 2], "tasks": [["Pick it"]] * 3, "length": [4, 5, 3]}).to_parquet(
        root / "meta/episodes/chunk-000/file-000.parquet")
    (root / "meta/info.json").write_text(json.dumps({"total_tasks": 1, "total_frames": n}))


def test_recap_rewrite(tmp_path):
    _tiny_dataset(tmp_path)
    f = labels.deltas(labels.progress(labels.frame_table(EF), LAB), chunk=2)
    stats = labels.write_recap(f, tmp_path, eps=0.1, dropout=0.0, seed=0)
    tasks = pd.read_parquet(tmp_path / "meta/tasks.parquet")
    assert tasks["task_index"].to_dict() == {"Pick it": 0, "Pick it Advantage: positive": 1,
                                             "Pick it Advantage: negative": 2}
    ti = pd.read_parquet(tmp_path / "data/chunk-000/file-000.parquet")["task_index"].tolist()
    assert ti == [1] * 4 + [1, 2, 2, 2, 2] + [1] * 3  # demo, policy (delta 0.2 > 0.1, then <= 0.1), correction
    eps_ = pd.read_parquet(tmp_path / "meta/episodes/chunk-000/file-000.parquet")
    assert sorted(eps_.tasks[1]) == ["Pick it Advantage: negative", "Pick it Advantage: positive"]
    assert json.loads((tmp_path / "meta/info.json").read_text())["total_tasks"] == 3
    assert stats["policy_positive_share"] == pytest.approx(0.2)


def test_recap_dropout_rate(tmp_path):
    _tiny_dataset(tmp_path, n=12)
    big = labels.frame_table([("a", (), [0., 1, 2, 3]), ("b", (), [4., 5, 6, 7, 8]), ("c", (), [9., 10, 11])])  # demo frames, 4/5/3 like _tiny_dataset
    big["delta"] = np.nan
    stats = labels.write_recap(big, tmp_path, eps=0.1, dropout=0.3, seed=1)
    ti = pd.read_parquet(tmp_path / "data/chunk-000/file-000.parquet")["task_index"]
    assert set(ti) <= {0, 1} and stats["dropped_share"] == pytest.approx((ti == 0).mean())


def test_apply_rabc(tmp_path):
    (tmp_path / "pkg").mkdir()
    LAB.to_parquet(tmp_path / "pkg/labels.parquet")
    _tiny_dataset(tmp_path)
    flags, stats = labels.apply("rabc", tmp_path / "pkg", EF, dataset_root=tmp_path, out_dir=tmp_path, chunk=2)
    assert flags[0] == "--sample_weighting.type=rabc" and "epsilon" in stats


def test_apply_rejects_mismatched_frame_table(tmp_path):
    (tmp_path / "pkg").mkdir()
    LAB.to_parquet(tmp_path / "pkg/labels.parquet")
    _tiny_dataset(tmp_path)  # episodes 4/5/3
    other = [EF[0], (EF[1][0], EF[1][1], EF[1][2][:4]), (EF[2][0], EF[2][1], EF[2][2] + [20.3])]  # 4/4/4
    for mode in ("rabc", "recap"):
        with pytest.raises(SystemExit, match="doesn't match"):
            labels.apply(mode, tmp_path / "pkg", other, dataset_root=tmp_path, out_dir=tmp_path, chunk=2)


def test_apply_without_labels_parquet(tmp_path):
    (tmp_path / "pkg").mkdir()
    with pytest.raises(SystemExit, match="no labels.parquet"):
        labels.apply("rabc", tmp_path / "pkg", EF, dataset_root=tmp_path, out_dir=tmp_path, chunk=2)


def test_epsilon_needs_policy_frames():
    with pytest.raises(SystemExit, match="no policy frames"):
        labels.epsilon(labels.frame_table(EF[:1]))
