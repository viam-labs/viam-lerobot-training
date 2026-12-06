import io
import json
import tarfile
import urllib.request

import pytest

from model import viam_package as vp


def make_pkg(path, files):
    with tarfile.open(path, "w:gz") as tf:
        for name, text in files.items():
            data = text.encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    return path.as_uri()


def test_parse_ref():
    assert vp.parse_ref("viam:org-1/diff-ik-pick-smolvla@4") == ("org-1", "diff-ik-pick-smolvla", "4")
    for bad in ("viam:org-1/name", "viam:name@4", "viam:/name@4", "viam:org/@4", "viam:org/name@"):
        with pytest.raises(SystemExit):
            vp.parse_ref(bad)


def test_parse_ref_requires_prefix():
    with pytest.raises(SystemExit, match="viam:"):
        vp.parse_ref("org-1/name@4")


def test_non_viam_values_pass_through(tmp_path):
    assert vp.resolve_pretrained(None, tmp_path) is None
    assert vp.resolve_pretrained("lerobot/smolvla_base", tmp_path) == "lerobot/smolvla_base"


def test_resolves_shallowest_config(tmp_path):
    url = make_pkg(tmp_path / "p.tar.gz", {"config.json": json.dumps({"type": "smolvla"}),
                                           "tokenizer/config.json": "{}", "model.safetensors": "x"})
    seen = []
    path = vp.resolve_pretrained("viam:org/name@4", tmp_path / "dl",
                                 url_for=lambda o, n, v: seen.append((o, n, v)) or (url, {}))
    assert seen == [("org", "name", "4")]
    assert json.loads((tmp_path / "dl" / "pkg" / "config.json").read_text())["type"] == "smolvla"
    assert path == str(tmp_path / "dl" / "pkg")
    assert not (tmp_path / "dl" / "package.tar.gz").exists()


def test_empty_url(tmp_path):
    with pytest.raises(SystemExit, match="no download URL"):
        vp.resolve_pretrained("viam:org/name@4", tmp_path, url_for=lambda *_: ("", {}))


def test_corrupt_archive(tmp_path):
    bad = tmp_path / "bad.tar.gz"
    bad.write_bytes(b"not a gzip")
    with pytest.raises(SystemExit, match="cannot download or unpack"):
        vp.resolve_pretrained("viam:org/name@4", tmp_path / "dl", url_for=lambda *_: (bad.as_uri(), {}))


def test_sdk_private_attrs():
    client = pytest.importorskip("viam.app.viam_client").ViamClient
    assert {"_channel", "_metadata"} <= set(client.__annotations__)


def test_package_without_config(tmp_path):
    url = make_pkg(tmp_path / "p.tar.gz", {"model.safetensors": "x"})
    with pytest.raises(SystemExit, match="config.json"):
        vp.resolve_pretrained("viam:org/name@4", tmp_path / "dl", url_for=lambda *_: (url, {}))


def test_needs_job_credentials(monkeypatch):
    monkeypatch.delenv("API_KEY", raising=False)
    monkeypatch.delenv("API_KEY_ID", raising=False)
    with pytest.raises(SystemExit, match="API_KEY"):
        vp.package_url("org", "name", "4")


def test_main_resolves_before_check_checkpoint(monkeypatch, tmp_path):
    from model import training
    order = []
    monkeypatch.setattr(training.tempfile, "mkdtemp", lambda prefix: str(tmp_path / "base"))
    monkeypatch.setattr(training, "resolve_pretrained", lambda v, d: order.append("resolve") or "/tmp/base")
    monkeypatch.setattr(training, "check_checkpoint", lambda a: order.append(("check", a.pretrained)) or 1 / 0)
    monkeypatch.setattr(training.cloud, "check_components", lambda a: None)
    monkeypatch.setattr(training.cloud, "gpu_count_and_diagnostics", lambda: 0)
    monkeypatch.setattr(training.cloud, "choose_vcodec", lambda v: "h264")
    monkeypatch.setattr(training, "versions", lambda: {})
    argv = ["--binary_data_file=b", "--tabular_data_file=t", "--sequences_file=s", f"--model_output_directory={tmp_path / 'o'}",
            "--arm=arm", "--cameras=cam", "--policy=smolvla", "--pretrained=viam:org/name@4"]
    with pytest.raises(ZeroDivisionError):
        training.main(argv)
    assert order == ["resolve", ("check", "/tmp/base")]


def test_download_sends_the_auth_header(tmp_path, monkeypatch):
    # Package URLs on app.viam.com return 403 without the bearer token.
    url = make_pkg(tmp_path / "p.tar.gz", {"config.json": "{}"})
    real, sent = urllib.request.urlopen, []

    def spy(req, timeout=None):
        sent.append(dict(req.header_items()))
        return real(req.full_url, timeout=timeout)

    monkeypatch.setattr(urllib.request, "urlopen", spy)
    vp.resolve_pretrained("viam:org/name@4", tmp_path / "dl",
                          url_for=lambda *_: (url, {"Authorization": "Bearer t"}))
    assert sent == [{"Authorization": "Bearer t"}]


def test_download_package_returns_the_unpacked_folder(tmp_path):
    url = make_pkg(tmp_path / "p.tar.gz", {"labels.parquet": "x"})
    root = vp.download_package("viam:org/labels@1", tmp_path / "d", url_for=lambda *_: (url, {}))
    assert (root / "labels.parquet").exists()
