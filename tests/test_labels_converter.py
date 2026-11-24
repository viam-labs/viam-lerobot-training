import pytest

from model import training

OLD = {"viam-sequence-to-lerobot": "0.1.0+3215dc0ff91e"}
NEW = {"viam-sequence-to-lerobot": "0.1.0+" + training.LABELS_CONVERTER_COMMIT[:12]}


def test_force_reinstalls_then_verifies(monkeypatch):
    calls, seen = [], iter([OLD, NEW])
    monkeypatch.setattr(training.subprocess, "run", lambda cmd, check: calls.append(cmd))
    monkeypatch.setattr(training, "versions", lambda: next(seen))
    training.ensure_labels_converter()
    assert len(calls) == 1 and {"--no-deps", "--force-reinstall"} <= set(calls[0])
    assert calls[0][-1].endswith(training.LABELS_CONVERTER_COMMIT)


def test_skips_when_already_pinned(monkeypatch):
    monkeypatch.setattr(training.subprocess, "run", lambda cmd, check: pytest.fail("installed"))
    monkeypatch.setattr(training, "versions", lambda: NEW)
    training.ensure_labels_converter()


def test_fails_if_install_did_not_take(monkeypatch):
    monkeypatch.setattr(training.subprocess, "run", lambda cmd, check: None)
    monkeypatch.setattr(training, "versions", lambda: OLD)
    with pytest.raises(SystemExit, match="after install"):
        training.ensure_labels_converter()
