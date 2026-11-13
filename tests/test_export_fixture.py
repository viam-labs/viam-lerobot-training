import json

import pyarrow.parquet as pq
import pytest

from export_fixture import build_export


def test_build_export_writes_the_three_parquets(tmp_path):
    export = build_export(tmp_path, ["cam"], n_sequences=5, gripper="g")
    assert {p.name for p in export.glob("*.parquet")} == {
        "sequences.parquet", "tabular_data.parquet", "binary_data.parquet"}
    assert pq.read_table(export / "sequences.parquet").num_rows == 5
    methods = set(pq.read_table(export / "tabular_data.parquet", columns=["method_name"]).column(0).to_pylist())
    assert methods == {"JointPositions", "DoCommand"}


def test_default_export_has_no_leader_or_gripper(tmp_path):
    export = build_export(tmp_path, ["cam"])
    comps = set(pq.read_table(export / "tabular_data.parquet", columns=["component_name"]).column(0).to_pylist())
    assert comps == {"follower-arm"}


@pytest.mark.lerobot
def test_real_converter_reads_the_fixture(tmp_path):
    from viam_sequence_to_lerobot.convert import ConversionConfig, convert

    export = build_export(tmp_path, ["cam"], n_sequences=5, gripper="g")
    summary = None
    for vcodec in ("libsvtav1", "h264"):  # svtav1 may be missing from the macOS av build
        try:
            summary = convert(ConversionConfig(
                export_dir=export, output_root=tmp_path / f"ds-{vcodec}", repo_id="viam/dataset",
                task="t", camera_components=("cam",), arm_components=("follower-arm",),
                grippers=("g",), fps=10, image_size=64, workers=1, vcodec=vcodec))
            break
        except Exception:
            if vcodec == "h264":
                raise
    assert summary.episodes_written == 5
    info = json.loads((tmp_path / f"ds-{vcodec}" / "meta" / "info.json").read_text())
    assert info["features"]["observation.state"]["names"][-1] == "g.position"
