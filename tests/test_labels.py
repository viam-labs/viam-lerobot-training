import logging

import pandas as pd
import pytest

from model.labels import Row, join, load_package, warn_tags, wordings

TICKS = [100.0 + i / 10 for i in range(31)]  # 100.0 .. 103.0
COLUMNS = ["episode", "kind", "text", "start_time", "end_time", "camera", "source"]


def spans(*rows):
    df = pd.DataFrame([(e, k, t, a, b, None, "script") for e, k, t, a, b in rows], columns=COLUMNS)
    for col in ("start_time", "end_time"):
        df[col] = pd.to_datetime(df[col], unit="s", utc=True).dt.as_unit("us")
    return df


def episode(name="a", ticks=TICKS, seq="seq-1"):
    return (seq, ["cmd:t", f"episode:{name}"], ticks)


def sub(start, end, text="pick", name="a"):
    return (f"episode:{name}", "subtask", text, start, end)


def motion(start, end, text="move left"):
    return ("episode:a", "motion", text, start, end)


def test_span_starts_at_first_frame_at_or_after():
    out = join(spans(sub(100.0, 100.25, "pick"), sub(100.25, 103.0, "put")), [episode()])
    assert out == {0: [Row("subtask", 0, "pick"), Row("subtask", 3, "put")]}


def test_span_starting_on_a_frame_takes_that_frame():
    t0 = 1_798_100_000.0  # real epoch size, where float seconds are inexact
    ticks = [t0 + i / 10 for i in range(31)]
    out = join(spans(sub(t0, t0 + 0.7), sub(t0 + 0.7, t0 + 3.0, "put")), [episode(ticks=ticks)])
    assert out[0][1].frame == 7


def test_span_before_first_frame_starts_at_zero():
    assert join(spans(sub(99.0, 103.0)), [episode()]) == {0: [Row("subtask", 0, "pick")]}


def test_late_first_subtask_moves_to_frame_zero():
    assert join(spans(sub(100.4, 103.0)), [episode()])[0] == [Row("subtask", 0, "pick")]


def test_late_first_motion_keeps_its_frame():
    out = join(spans(sub(100.0, 103.0), motion(100.4, 103.0)), [episode()])
    assert out[0][1] == Row("motion", 4, "move left")


def test_first_subtask_over_half_a_second_late_fails():
    with pytest.raises(SystemExit, match="episode:a"):
        join(spans(sub(100.7, 103.0)), [episode()])


def test_short_gap_between_subtasks_is_accepted():
    out = join(spans(sub(100.0, 101.0), sub(101.6, 103.0, "put")), [episode()])
    assert [r.frame for r in out[0]] == [0, 16]


def test_long_gap_between_subtasks_fails():
    with pytest.raises(SystemExit, match="episode:a"):
        join(spans(sub(100.0, 100.8), sub(102.2, 103.0, "put")), [episode()])


def test_span_starting_after_the_last_frame_fails():
    with pytest.raises(SystemExit, match="episode:a"):
        join(spans(sub(100.0, 103.0), sub(103.05, 104.0, "put")), [episode()])


def test_frames_after_last_span_over_limit_fail():
    with pytest.raises(SystemExit, match="episode:a"):
        join(spans(sub(100.0, 102.3)), [episode()])


def test_capture_dropout_inside_a_span_is_accepted():
    ticks = [100.0, 100.1, 102.1, 102.2]
    out = join(spans(sub(100.0, 102.2)), [episode(ticks=ticks)])
    assert out == {0: [Row("subtask", 0, "pick")]}


def test_motion_is_optional_but_checked_when_present():
    assert [r.kind for r in join(spans(sub(100.0, 103.0)), [episode()])[0]] == ["subtask"]
    with pytest.raises(SystemExit, match="episode:a.*motion"):
        join(spans(sub(100.0, 103.0), motion(100.0, 100.8), motion(102.2, 103.0, "move up")), [episode()])


def test_motion_alone_does_not_stand_in_for_subtasks():
    with pytest.raises(SystemExit, match="episode:a.*subtask"):
        join(spans(motion(100.0, 103.0)), [episode()])


def test_overlapping_spans_fail():
    with pytest.raises(SystemExit, match="episode:a.*overlap"):
        join(spans(sub(100.0, 101.502), sub(101.5, 103.0, "put")), [episode()])
    join(spans(sub(100.0, 101.5005), sub(101.5, 103.0, "put")), [episode()])  # within 1 ms
    join(spans(sub(100.0, 103.0), motion(100.5, 103.0)), [episode()])  # across kinds


def test_two_spans_on_one_frame_fail():
    with pytest.raises(SystemExit, match="episode:a.*frame"):
        join(spans(sub(100.0, 101.01), sub(101.01, 101.05, "lift"), sub(101.05, 103.0, "put")), [episode()])


@pytest.mark.parametrize("episodes, message", [
    ([("seq-1", ["cmd:t"], TICKS)], "seq-1"),
    ([("seq-1", ["episode:a", "episode:b"], TICKS)], "seq-1"),
    ([episode(), episode(seq="seq-2")], "episode:a"),
    ([episode(), episode("b", seq="seq-2")], "episode:b"),
])
def test_missing_and_duplicate_episode_tags_fail(episodes, message):
    with pytest.raises(SystemExit, match=message):
        join(spans(sub(100.0, 103.0)), episodes)


@pytest.mark.parametrize("column, value", [
    ("kind", "plan"), ("text", "  "), ("text", None), ("camera", "cam"),
    ("start_time", pd.NaT), ("end_time", pd.NaT), ("end_time", pd.Timestamp(100.0, unit="s", tz="UTC")),
])
def test_bad_values_fail(column, value):
    df = spans(sub(100.0, 103.0))
    df.loc[0, column] = value
    with pytest.raises(SystemExit, match="episode:a"):
        join(df, [episode()])


def test_labels_for_other_episodes_are_ignored(caplog):
    df = spans(sub(100.0, 103.0), sub(100.0, 103.0, "other", name="z"))
    with caplog.at_level(logging.INFO, logger="lerobot-training"):
        assert join(df, [episode()]) == {0: [Row("subtask", 0, "pick")]}
    assert "1 episode(s)" in caplog.text


def test_episodes_are_keyed_in_order():
    df = spans(sub(100.0, 103.0, "one"), sub(100.0, 103.0, "two", name="b"))
    out = join(df, [episode("b", seq="seq-2"), episode("a")])
    assert [out[0][0].text, out[1][0].text] == ["two", "one"]


def test_span_that_ended_long_before_the_first_frame_fails():
    with pytest.raises(SystemExit, match="episode:a.*'stale'.*ended"):
        join(spans(sub(50.0, 51.0, "stale"), sub(100.3, 103.0, "put")), [episode()])


def test_span_lost_in_a_capture_dropout_fails():
    ticks = [100.0, 100.1, 102.1, 102.2, 102.3, 102.4, 102.5]
    df = spans(sub(100.0, 100.4), sub(100.5, 101.0, "lost"), sub(102.2, 102.5, "put"))
    with pytest.raises(SystemExit, match="episode:a.*'lost'.*ended"):
        join(df, [episode(ticks=ticks)])


def test_long_ended_motion_span_fails():
    with pytest.raises(SystemExit, match="episode:a.*motion.*ended"):
        join(spans(sub(100.0, 103.0), motion(50.0, 51.0), motion(100.3, 103.0)), [episode()])


def write_package(root, paraphrases=None):
    folder = root / "nested"
    folder.mkdir()
    spans(sub(100.0, 103.0)).to_parquet(folder / "sequence_annotations.parquet")
    if paraphrases is not None:
        pd.DataFrame(paraphrases, columns=["task", "text"]).to_parquet(folder / "task_paraphrases.parquet")


def test_load_package_finds_nested_files(tmp_path):
    write_package(tmp_path, [("t", "a"), ("u", "c"), ("t", "b")])
    df, paraphrases = load_package(tmp_path)
    assert paraphrases == {"t": ["a", "b"], "u": ["c"]}
    assert join(df, [episode()]) == {0: [Row("subtask", 0, "pick")]}


def test_load_package_without_paraphrases(tmp_path):
    write_package(tmp_path)
    assert load_package(tmp_path)[1] is None


def test_load_package_refuses_bad_files(tmp_path):
    with pytest.raises(SystemExit, match="sequence_annotations.parquet"):
        load_package(tmp_path)
    write_package(tmp_path, [("t", " ")])
    with pytest.raises(SystemExit, match="'t'"):
        load_package(tmp_path)
    path = tmp_path / "nested" / "sequence_annotations.parquet"
    naive = spans(sub(100.0, 103.0))
    naive["start_time"] = naive["start_time"].dt.tz_localize(None)
    naive.to_parquet(path)
    with pytest.raises(SystemExit, match="start_time"):
        load_package(tmp_path)
    spans(sub(100.0, 103.0)).drop(columns="camera").to_parquet(path)
    with pytest.raises(SystemExit, match="camera"):
        load_package(tmp_path)
    (tmp_path / "sequence_annotations.parquet").write_bytes(path.read_bytes())
    with pytest.raises(SystemExit, match="more than one"):
        load_package(tmp_path)


def test_load_package_refuses_rows_without_an_episode(tmp_path):
    df = spans(sub(100.0, 103.0), sub(100.0, 103.0), sub(100.0, 103.0))
    df.loc[[1, 2], "episode"] = None
    df.to_parquet(tmp_path / "sequence_annotations.parquet")
    with pytest.raises(SystemExit, match="2 row.*no episode"):
        load_package(tmp_path)


def test_wordings_put_the_canonical_task_first():
    assert wordings({"t": ["a", "t"]}, ["t"]) == {"t": ["t", "a"]}


def test_wordings_reject_a_near_miss():
    with pytest.raises(SystemExit) as err:
        wordings({"Pick it ": ["grab it"]}, ["Pick it"])
    assert "'Pick it'" in str(err.value) and "'Pick it '" in str(err.value)


def test_no_paraphrase_file_gives_the_task_alone():
    assert wordings(None, ["t"]) == {"t": ["t"]}


def sequences_file(tmp_path, **columns):
    path = tmp_path / "sequences.parquet"
    pd.DataFrame(columns).to_parquet(path)
    return path


def test_warn_tags_names_every_sequence_the_join_would_refuse(tmp_path, caplog):
    path = sequences_file(tmp_path, sequence_id=["ok", "none", "two", "twin-1", "twin-2", "bare"],
                          tags=[["cmd:t", "episode:a"], ["cmd:t"], ["episode:b", "episode:c"], ["episode:d"],
                                ["episode:d"], ["episode:e"]])
    warn_tags(path, spans(sub(100.0, 103.0), sub(100.0, 103.0, name="d")))
    [record] = caplog.records
    assert record.levelno == logging.WARNING
    message = record.getMessage()
    for part in ("none has no episode: tag", "two has several episode: tags", "episode:d is on twin-1, twin-2",
                 "no labels for episode:e (bare)"):
        assert part in message
    assert "ok" not in message.split()


def test_warn_tags_is_quiet_when_every_sequence_is_covered(tmp_path, caplog):
    warn_tags(sequences_file(tmp_path, sequence_id=["s"], tags=[["episode:a"]]), spans(sub(100.0, 103.0)))
    assert not caplog.records


@pytest.mark.parametrize("columns", [None, {"sequence_id": ["s"]}, {"tags": [["x"]]}], ids=["file", "tags", "id"])
def test_warn_tags_skips_what_the_export_lacks(tmp_path, caplog, columns):
    path = tmp_path / "sequences.parquet" if columns is None else sequences_file(tmp_path, **columns)
    warn_tags(path, spans(sub(100.0, 103.0)))
    assert not caplog.records


def test_warn_tags_takes_ids_that_are_not_strings(tmp_path, caplog):
    path = sequences_file(tmp_path, sequence_id=[1, 2, 3], tags=[["episode:d"], ["episode:d"], ["episode:e"]])
    warn_tags(path, spans(sub(100.0, 103.0, name="d")))
    [record] = caplog.records
    message = record.getMessage()
    assert "episode:d is on 1, 2" in message and "no labels for episode:e (3)" in message


def test_warn_tags_only_warns_when_the_check_itself_fails(tmp_path, caplog):
    path = tmp_path / "sequences.parquet"
    path.write_bytes(b"not parquet")
    warn_tags(path, spans(sub(100.0, 103.0)))
    [record] = caplog.records
    assert record.levelno == logging.WARNING and "could not check the episode tags" in record.getMessage()
