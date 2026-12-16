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
