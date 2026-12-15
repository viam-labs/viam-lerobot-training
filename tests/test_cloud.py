import os
from argparse import Namespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import model.cloud as cloud
from export_fixture import build_export, cloud_files, local_files

CAM = "cam"


def args_for(files, **kw):
    return Namespace(**{**dict(cameras=[CAM], arms=["follower-arm"], grippers=[], action_source="next_state",
                                action_space="joints", sensor=None), **files, **kw})


def args_for_ee(files):
    args = args_for(files)
    args.action_space = "ee"
    return args


def test_misspelled_camera_lists_present_components(tmp_path):
    files = local_files(build_export(tmp_path, [CAM], leader=True))
    args = args_for(files)
    args.cameras = ["typo"]
    with pytest.raises(SystemExit) as exc:
        cloud.check_components(args)
    message = str(exc.value.code)
    assert "typo" in message
    assert "cam (GetImages)" in message and "leader-arm (JointPositions)" in message


def test_missing_action_source_component_exits(tmp_path):
    args = args_for(local_files(build_export(tmp_path, [CAM])))
    args.action_source = "missing-arm"
    with pytest.raises(SystemExit, match="missing-arm"):
        cloud.check_components(args)


def test_ee_requires_end_position_on_the_arm(tmp_path):
    files = local_files(build_export(tmp_path, [CAM]))  # captures JointPositions only
    with pytest.raises(SystemExit, match="follower-arm"):
        cloud.check_components(args_for_ee(files))
    table = pq.read_table(files["tabular_data_file"]).to_pylist()
    rows = [{**r, "method_name": "EndPosition"} if r["component_name"] == "follower-arm" else r for r in table]
    pq.write_table(pa.Table.from_pylist(rows), files["tabular_data_file"])
    cloud.check_components(args_for_ee(files))


def test_every_arm_is_checked(tmp_path):
    args = args_for(local_files(build_export(tmp_path, [CAM])))  # the export has follower-arm JointPositions
    args.arms = ["follower-arm", "right-arm"]
    with pytest.raises(SystemExit, match=r"export: right-arm\. Present"):  # only right-arm is missing
        cloud.check_components(args)


def test_check_components_runs_before_staging(tmp_path):
    """Pre-flight: it reads only the Parquet files named by the args, not a staged export dir."""
    files = cloud_files(build_export(tmp_path, [CAM]))  # separate dirs, so no export dir exists
    cloud.check_components(args_for(files))


def test_staging_with_relative_image_paths_exits(tmp_path):
    args = args_for(cloud_files(build_export(tmp_path, [CAM], absolute=False)))
    with pytest.raises(SystemExit, match="next to binary_data/"):
        cloud.resolve_export_dir(args, tmp_path / "work")


@pytest.mark.parametrize("together", [False, True])
def test_gcs_images_are_staged_with_local_paths(tmp_path, monkeypatch, together):
    export = build_export(tmp_path, [CAM], absolute=True)
    table = pq.read_table(export / "binary_data.parquet")
    gcs = [p.replace(str(export), "/gcs/bucket") for p in table.column("path").to_pylist()]
    pq.write_table(table.set_column(table.schema.get_field_index("path"), "path", [gcs]),
                   export / "binary_data.parquet")
    seen = []
    monkeypatch.setattr(cloud, "download_images", lambda paths, dest: seen.extend(paths) or
                        [str(dest / f"{i}.jpeg") for i in range(len(paths))])
    # A Viam cloud job hands over the three files together under the converter's names.
    files = local_files(export) if together else cloud_files(export)
    args = args_for(files)
    (tmp_path / "work").mkdir()
    stage = cloud.resolve_export_dir(args, tmp_path / "work")
    assert seen == gcs
    staged = pq.read_table(stage / "binary_data.parquet").column("path").to_pylist()
    assert staged[0] == str(tmp_path / "work" / "images" / "0.jpeg") and len(staged) == len(gcs)


@pytest.mark.lerobot
def test_auto_vcodec_picks_a_codec_that_encodes():
    assert cloud.choose_vcodec("libsvtav1") == "libsvtav1"
    # No GPU in the test container, so NVENC fails to open and software H.264 wins.
    assert cloud.choose_vcodec("auto") in cloud.VCODEC_CANDIDATES[1:]


def test_small_shm_forces_main_process_loading(monkeypatch, tmp_path):
    monkeypatch.setattr(cloud, "SHM", tmp_path)  # exists on every OS
    monkeypatch.setattr(cloud.shutil, "disk_usage", lambda p: type("U", (), {"total": 64 << 20})())
    monkeypatch.setenv("NCCL_SHM_DISABLE", "x")
    monkeypatch.delenv("NCCL_SHM_DISABLE")  # registered, so teardown restores the pre-test state
    assert cloud.shm_workers() == ["--num_workers=0", "--persistent_workers=false"]
    assert os.environ["NCCL_SHM_DISABLE"] == "1"


def test_large_shm_adds_nothing(monkeypatch, tmp_path):
    monkeypatch.setattr(cloud, "SHM", tmp_path)
    monkeypatch.setattr(cloud.shutil, "disk_usage", lambda p: type("U", (), {"total": 2 << 30})())
    assert cloud.shm_workers() == []


def test_a_sensor_must_carry_every_state_and_action_key(tmp_path):
    files = local_files(build_export(tmp_path, [CAM], sensor="push-state"))
    args = args_for(files, arms=[], sensor="push-state", state_keys=["pusher", "goal"], action_key="decision")
    cloud.check_components(args)
    args.state_keys = ["pusher", "velocity"]
    with pytest.raises(SystemExit, match=r"export: push-state\.velocity\. Present"):
        cloud.check_components(args)
    args.sensor = "other-sensor"
    with pytest.raises(SystemExit, match="other-sensor"):
        cloud.check_components(args)


def test_sensor_key_check_skips_bad_payloads_and_lists_the_keys_present(tmp_path):
    import json

    import pyarrow as pa
    import pyarrow.parquet as pq

    files = local_files(build_export(tmp_path, [CAM], sensor="push-state"))
    path = files["tabular_data_file"]
    table = pq.read_table(path).to_pydict()
    for payload in ("not json", json.dumps([1, 2]), json.dumps({"readings": 5})):  # not a dict, or no readings dict
        for k, v in table.items():
            v.append(payload if k == "payload" else v[0])
        table["component_name"][-1], table["method_name"][-1] = "push-state", "Readings"
    pq.write_table(pa.table(table), path)
    args = args_for(files, arms=[], sensor="push-state", state_keys=["pusher", "velocity"], action_key="decision")
    with pytest.raises(SystemExit, match=r"push-state\.velocity\. Present: .*push-state keys: .*decision.*goal.*pusher"):
        cloud.check_components(args)
