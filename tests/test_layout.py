import base64
import json

import pytest

from export_fixture import build_export, local_files
from model import cloud, training
from model.args import parse_args

pytestmark = pytest.mark.lerobot
FILES = ["--binary_data_file=b", "--tabular_data_file=t", "--sequences_file=s", "--model_output_directory=o"]


def field(key):
    return {"component": "mount", "method": "Readings", "path": f"readings.{key}", "names": [key]}


def encode(layout):
    return base64.urlsafe_b64encode(json.dumps(layout).encode()).decode().rstrip("=")


def test_file_and_viam_layout_use_same_converter(tmp_path, monkeypatch):
    import viam_sequence_to_lerobot.convert as conv

    layout = {"cameras": {"front": "camera-1"}, "state": [field("pan"), field("tilt"), field("range")],
              "action": [field("pan"), field("tilt")]}
    path = tmp_path / "layout.json"
    path.write_text(json.dumps(layout))
    seen = []
    monkeypatch.setattr(conv, "convert", seen.append)
    for option in [f"--layout={path}", f"--layout_b64='{encode(layout)}'"]:
        args = parse_args([*FILES, option, "--image_pad=true", "--tolerance_s=.15"])
        training.convert(args, tmp_path, tmp_path / "ds")
    assert seen[0].layout == seen[1].layout
    assert seen[0].layout.names("observation.state") == ["pan", "tilt", "range"]
    assert seen[0].layout.names("action") == ["pan", "tilt"]
    assert seen[0].tolerance_s == .15 and seen[0].image_size == 224 and seen[0].image_pad


def test_preflight_uses_camera_components_and_all_tabular_streams(tmp_path):
    export = build_export(tmp_path, ["camera-1"])
    files = [f"--{k}={v}" for k, v in local_files(export).items()]
    joints = {"component": "follower-arm", "method": "JointPositions", "path": "positions.values",
              "names": [f"j{i}" for i in range(6)]}
    layout = {"cameras": {"front": "camera-1"}, "state": [joints]}

    def check():
        cloud.check_components(parse_args([*files, "--model_output_directory=o", f"--layout_b64={encode(layout)}"]))

    check()
    layout["extra"] = {"reference": [field("distance")]}
    with pytest.raises(SystemExit, match="export: mount"):
        check()
    layout["cameras"]["front"] = "missing-camera"
    with pytest.raises(SystemExit, match="missing-camera"):
        check()


def test_relative_pose_needs_matching_origin_and_trailing_channels():
    layout = {"cameras": {"front": "camera"}, "state": [field("pan")],
              "action": [field(k) for k in ("pan", "tilt", "base.dx", "base.dy", "base.dyaw")]}

    def parse():
        return parse_args([*FILES, "--policy=pi05", "--base_target=relative_pose", f"--layout_b64={encode(layout)}"])

    with pytest.raises(SystemExit):
        parse()
    layout["extra"] = {"base_origin": [field(k) for k in ("x", "y", "yaw")]}
    assert parse().base_target == "relative_pose"
    layout["action"].reverse()
    with pytest.raises(SystemExit):
        parse()


@pytest.mark.parametrize("option", ["--layout_b64=!", "--layout_b64=e30", "--layout=nonexistent.json"])
def test_invalid_layout_exits_at_argument_parsing(option, capsys):
    with pytest.raises(SystemExit) as e:
        parse_args([*FILES, option])
    assert e.value.code == 2 and "cannot load layout" in capsys.readouterr().err
